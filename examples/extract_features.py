import sys
import warnings
from collections import defaultdict
from functools import partial
from glob import glob
from math import ceil

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from dair.cacheio import CachePath
from dair.dataio import load_dataset_with_caution
from dair.extract_grads import get_features_and_gradients
from dair.qwen3vl.format_msg import get_sft_inputs

assert torch.cuda.is_available()


def extract_primitives(
    model_path: str,
    dataset_path: str,
    subset: str,
    split: str = "train",
    max_dataset_samples: int | None = None,
    max_dataset_threshold: int | None = 60_000,
    batch_size: int = 1,
    overwrite: bool = False,
):
    if (
        glob(
            CachePath.prepare_save_to(
                model_path, dataset_path, subset, split, "*", prepare_dir=False
            )
        )
        and not overwrite
    ):
        raise RuntimeError("Output already exist. Re-compute by passing --overwrite.")

    dataset = load_dataset_with_caution(
        dataset_path,
        subset,
        split=split,
        max_dataset_samples=max_dataset_samples,
        max_dataset_threshold=max_dataset_threshold,
    )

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
            model_path, dataset_path, subset, split, stat_name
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
        _, model_name, model_id, dataset_name, subset, _ = CachePath.parse_save_path(i)
        # a tuple of (model, dataset)
        yield f"{model_name}/{model_id}", f"{dataset_name}@{subset}"


def print_progress():
    pd.set_option("display.width", None)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.float_format", lambda x: f"{x:.0f}")

    for split in ["train", "test"]:
        filepaths = CachePath.find_by_search(split=split)
        df = pd.DataFrame(data=get_breadcrumbs(filepaths), columns=["model", split])
        pivot = df.assign(count=1).pivot_table(
            index="model",
            columns=split,
            values="count",
            aggfunc="sum",
        )
        if pivot.empty:
            continue

        print(pivot, end="\n\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print_progress()
        exit(0)

    import typer

    typer.run(extract_primitives)
