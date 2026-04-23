import warnings
from collections import defaultdict
from functools import partial
from glob import glob
from math import ceil

import torch
from liger_kernel.transformers import apply_liger_kernel_to_qwen3_vl
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from dair.constants import get_save_path
from dair.dataio import load_dataset_with_caution
from dair.extract_grads import get_features_and_gradients
from dair.qwen3vl.format_msg import get_sft_inputs

assert torch.cuda.is_available()

apply_liger_kernel_to_qwen3_vl()


def extract_primitives(
    model_path: str,
    dataset_path: str,
    subset: str,
    split: str = "train",
    max_dataset_samples: int | None = None,
    max_dataset_threshold: int | None = 60_000,
    batch_size: int = 1,
):
    if glob(get_save_path(model_path, dataset_path, subset, split, "*")):
        exit(0)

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
        output_hidden_states=True,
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
            warnings.warn(
                f"{stat_name}: first-order primitives are empty or all None."
                " Skip saving."
            )
            continue

        file_path = get_save_path(
            model_path, dataset_path, subset, split, f"{stat_name}.pt"
        )
        if all(e is not None for e in stat_list):
            # stack list[tensor(batch_size, ...)] -> tensor(num_samples, ...)
            stat_list: torch.Tensor = torch.cat(stat_list, dim=0)  # ty:ignore[no-matching-overload]
            # save it to torch file
        else:
            # should not happen: some are good, some are None.
            warnings.warn(
                f"{stat_name}: some first-order primitives are None."
                " Saving as 'list[torch.Tensor | None]'."
            )

        torch.save(stat_list, file_path)


if __name__ == "__main__":
    import typer

    typer.run(extract_primitives)
