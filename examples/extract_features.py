import logging
import os
import sys
import traceback
import warnings
from collections import defaultdict
from functools import partial
from glob import glob
from math import ceil

import pandas as pd
import torch
import torch.multiprocessing as mp
from datasets import get_dataset_config_names, load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from dair.cacheio import CachePath
from dair.constants import DEFAULT_DATASET, EXCLUDED_SUBSETS
from dair.extract_grads import get_features_and_gradients
from dair.qwen3vl.format_msg import get_sft_inputs

assert torch.cuda.is_available()


logger = logging.getLogger(__name__)


def extract_primitives(
    model_path: str,
    dataset_path: str,
    subset: str,
    split: str = "train",
    batch_size: int = 1,
    overwrite: bool = False,
):
    if (
        glob(
            CachePath.prepare_save_to(
                model_path, dataset_path, subset, "*", prepare_dir=False
            )
        )
        and not overwrite
    ):
        raise RuntimeError("Output already exist. Re-compute by passing --overwrite.")

    dataset = load_dataset(dataset_path, subset, split=split)
    logger.info(
        f"Loaded dataset {dataset_path}~{subset}@{split} with {len(dataset)} samples."
    )
    logger.info(dataset)

    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        # we have enforced it during model.forward() in get_features_and_gradients().
        # output_hidden_states=True,
    )
    model.train()
    # model.gradient_checkpointing_enable()
    model.to("cuda:0")  # ty:ignore[invalid-argument-type]

    # a dict[layer_name, list[torch.Tensor | None]] to store primitives like h_states/logits
    stats: dict[str, list[torch.Tensor | None]] = defaultdict(list)

    loader = DataLoader(
        dataset,  # ty:ignore[invalid-argument-type]
        batch_size=batch_size,
        shuffle=False,
        num_workers=28,
        collate_fn=partial(get_sft_inputs, processor=processor),
    )

    for batch in tqdm(loader, total=ceil(len(dataset) / batch_size)):
        batch_features = get_features_and_gradients(batch, model)

        for k, v in batch_features.items():
            stats[k].append(v)

    for stat_name, stat_list in stats.items():
        if len(stat_list) == 0 or all(e is None for e in stat_list):
            warnings.warn(f"{stat_name}: values are empty or all None. Skip saving.")
            continue

        file_path = CachePath.prepare_save_to(
            model_path, dataset_path, subset, stat_name
        )
        if any(e is None for e in stat_list):
            # should not happen: some are good, some are None.
            warnings.warn(f"{stat_name}: some values are None.")
        else:
            # try to concat into single tensor for better IO
            # fallback to list[tensor] if OOM or shape mismatch
            try:
                torch.save(torch.cat(stat_list, dim=0), file_path)  # ty:ignore[no-matching-overload]
                continue
            except Exception as e:
                warnings.warn(
                    f"{stat_name}: Failed to concat as single tensor."
                    f" Saving list[tensor] instead. Error: {e}"
                )

        torch.save(stat_list, file_path)


def get_breadcrumbs(filepaths: list[str]):
    for i in filepaths:
        model_name, model_id, dataset_name, subset, _ = CachePath.parse_save_path(i)
        # a tuple of (model, dataset)
        yield f"{model_name}/{model_id}", f"{dataset_name}@{subset}"


def print_progress():
    pd.set_option("display.width", None)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.float_format", lambda x: f"{x:.0f}")

    filepaths = CachePath.find_by_search(model_name="hf*")
    df = pd.DataFrame(data=get_breadcrumbs(filepaths), columns=["model", "dataset"])
    pivot = df.assign(count=1).pivot_table(
        index="model",
        columns="dataset",
        values="count",
        aggfunc="sum",
    )
    if pivot.empty:
        return

    print(pivot, end="\n\n")


def worker(
    work_queue: mp.Queue,
    result_queue: mp.Queue,
    model_path: str,
    dataset_path: str,
    split: str,
    batch_size: int,
    overwrite: bool,
) -> None:
    while True:
        try:
            subset, device_id = work_queue.get_nowait()
        except Exception:  # Queue empty
            break

        device_str = f"cuda:{device_id}"
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
            extract_primitives(
                model_path=model_path,
                dataset_path=dataset_path,
                subset=subset,
                split=split,
                batch_size=batch_size,
                overwrite=overwrite,
            )
            result_queue.put({"subset": subset, "device": device_str, "ok": True})
        except Exception as exc:
            tb = traceback.format_exc()
            result_queue.put(
                {
                    "subset": subset,
                    "device": device_str,
                    "ok": False,
                    "error": str(exc),
                    "traceback": tb,
                }
            )


def extract_for_all_subsets(
    model_path: str,
    dataset_path: str = DEFAULT_DATASET,
    split: str = "train",
    batch_size: int = 1,
    overwrite: bool = False,
):
    subsets = [
        s for s in get_dataset_config_names(dataset_path) if s not in EXCLUDED_SUBSETS
    ]
    n_devices = torch.cuda.device_count()

    ctx = mp.get_context("spawn")
    work_q = ctx.Queue()
    result_q = ctx.Queue()

    for subset in enumerate(subsets):
        work_q.put(subset)

    n_workers = min(n_devices, len(subsets))
    workers = [
        ctx.Process(
            target=worker,
            args=(
                work_q,
                result_q,
                model_path,
                dataset_path,
                split,
                batch_size,
                overwrite,
            ),
            daemon=True,  # ensures they die if the main process crashes
        )
        for _ in range(n_workers)
    ]

    for w in workers:
        w.start()

    with tqdm(
        total=len(subsets),
        unit="subset",
        desc=f"Extract features w. {n_workers} workers (devices={n_devices}, jobs={len(subsets)})",
    ) as pbar:
        completed = 0
        while completed < len(subsets):
            msg = result_q.get()  # blocks until a worker reports
            completed += 1
            pbar.update(1)

            if not msg.get("ok", False):
                print(
                    f"❌ {msg['subset']} FAILED on {msg['device']}\n"
                    f"   error: {msg['error']}\n"
                    f"   traceback:\n{msg['traceback']}"
                )

    for w in workers:
        w.join()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print_progress()
        exit(0)

    import typer

    typer.run(extract_for_all_subsets)
