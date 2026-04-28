import os
import os.path as osp
from glob import glob

import torch

from .constants import CACHE_DIR, sanitize_splitname


def get_save_path(
    model_path: str,
    dataset_path: str,
    subset: str,
    split: str,
    filename: str,
) -> str:
    model_id = model_path.rstrip("/").split("/")[-2:]

    # .cache/train/Qwen/Qwen3-VL-4B-Instruct/dataset/subset/feat_layer_mid.pkl
    save_dir = osp.join(
        CACHE_DIR,
        sanitize_splitname(split),
        *model_id,
        osp.basename(dataset_path),
        subset,
    )
    os.makedirs(save_dir, exist_ok=True)
    return osp.join(save_dir, filename)


def parse_save_path(save_path: str) -> tuple[str, str, str, str, str]:
    parts = save_path.split("/")
    if len(parts) < 7:
        raise ValueError(f"Invalid save path: {save_path!r}")

    split, model_name, _, dataset_name, subset, filename = parts[-6:]
    return split, model_name, dataset_name, subset, filename


def load_single_dir(s: str) -> dict[str, torch.Tensor]:
    files = glob(f"{s}/*.pt")

    return {
        osp.basename(pt_file).rstrip(".pt"): torch.cat(torch.load(pt_file))
        for pt_file in files
    }


def load_embeddings_or_scores(
    data_dirs: list[str],
) -> dict[str, dict[str, torch.Tensor]]:
    return {s: load_single_dir(s) for s in data_dirs}
