import logging
import os
import os.path as osp
import re
import warnings
from collections import Counter, defaultdict
from enum import StrEnum, auto
from glob import glob
from itertools import chain

import torch
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

from .constants import CACHE_DIR, VERBOSE, sanitize_splitname
from .dataio import load_dataset_by_partialID

logger = logging.getLogger(__name__)


class EmbeddingTypes(StrEnum):
    """All supported embedding‑type identifiers."""

    feat_tokenlast_layer_0 = auto()
    feat_tokenlast_layer_mid = auto()
    feat_tokenlast_layer_n = auto()
    feat_tokenmean_layer_0 = auto()
    feat_tokenmean_layer_mid = auto()
    feat_tokenmean_layer_n = auto()
    grad_tokenmean_layer_0 = auto()
    grad_tokenmean_layer_mid = auto()
    grad_tokenmean_layer_n = auto()
    embedding = auto()


class ScoreTypes(StrEnum):
    """All supported score‑type identifiers."""

    el2n = auto()
    entropy_on_labels = auto()
    entropy = auto()
    loss = auto()
    perplexity = auto()


class ProbTypes(StrEnum):
    """All supported probability‑type identifiers."""

    feat_tokenlast_layer_0 = auto()
    feat_tokenlast_layer_mid = auto()
    feat_tokenlast_layer_n = auto()
    feat_tokenmean_layer_0 = auto()
    feat_tokenmean_layer_mid = auto()
    feat_tokenmean_layer_n = auto()
    grad_tokenmean_layer_0 = auto()
    grad_tokenmean_layer_mid = auto()
    grad_tokenmean_layer_n = auto()
    embedding = auto()

    el2n = auto()
    entropy_on_labels = auto()
    entropy = auto()
    perplexity = auto()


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
    """Parse save path into breadcrumbs.

    Args:
        save_path (str): path to parse. E.g., .cache/train/Qwen/Qwen3-VL-4B-Instruct/dataset/subset/feat_layer_mid.pt

    Raises:
        ValueError: if path does not match expected format.

    Returns:
        tuple[str, str, str, str, str]: split, model_name, dataset_name, subset, filename
    """
    parts = save_path.split("/")
    if len(parts) < 6:
        raise ValueError(f"Invalid save path: {save_path!r}")

    split, model_name, model_id, dataset_name, subset, filename = parts[-6:]
    return split, model_name, dataset_name, subset, filename.rstrip(".pt")


def load_single_file(save_path: str) -> torch.Tensor:
    val = torch.load(save_path)
    if not isinstance(val, torch.Tensor):
        warnings.warn(f"Expected torch.Tensor but got {type(val)}. {save_path!r}")

    return val


def find_files(dir_or_file: str) -> list[str]:
    if osp.isfile(dir_or_file):
        return [dir_or_file]
    if osp.isdir(dir_or_file):
        return glob(f"{dir_or_file}/**/*.pt", recursive=True)

    raise ValueError(f"Expected dir or file, got {dir_or_file!r}.")


def file_incl_excl(
    cache_dirs_or_files: list[str] | None = None,
    path_incl_regex: list[str] | None = None,
    path_excl_regex: list[str] | None = None,
) -> list[str]:
    cache_files = (
        chain.from_iterable(find_files(d) for d in cache_dirs_or_files)
        if cache_dirs_or_files
        else find_files(f"{CACHE_DIR}/train")
    )
    if path_incl_regex:
        cache_files = filter(
            lambda p: any(re.search(r, p) for r in path_incl_regex), cache_files
        )
    if path_excl_regex:
        cache_files = filter(
            lambda p: not any(re.search(r, p) for r in path_excl_regex),
            cache_files,
        )
    return list(cache_files)


def load_embedding_from_dataset(
    dataset_id: str,
    split="train",
    embedding_key: str = "embedding",
):
    dataset_id = dataset_id.split("/")[-1]
    cache_path = (
        f"{CACHE_DIR}/precomputed_embedding/{dataset_id}/{split}/{embedding_key}.pt"
    )
    if osp.exists(cache_path):
        if VERBOSE:
            logger.info(f"Loading pre-computed embedding from cache: {cache_path!r}")

        return torch.load(cache_path)

    ds = load_dataset_by_partialID(dataset_id, split=split)
    if embedding_key not in ds.column_names:
        raise ValueError(
            f"Embedding key {embedding_key!r} not found in dataset columns: {ds.column_names}"
        )

    out = torch.tensor(ds[embedding_key])
    os.makedirs(osp.dirname(cache_path), exist_ok=True)
    torch.save(out, cache_path)
    return out


def load_embeddings_or_scores(
    cache_dirs_or_files: list[str] | None = None,
    path_incl_regex: list[str] | None = None,
    path_excl_regex: list[str] | None = None,
    max_workers: int = 8,
) -> dict[tuple[str, str], dict[EmbeddingTypes | ScoreTypes | ProbTypes, torch.Tensor]]:
    cache_files = file_incl_excl(cache_dirs_or_files, path_incl_regex, path_excl_regex)

    if max_workers == 0:
        results = list(map(load_single_file, tqdm(cache_files)))
    else:
        results = process_map(
            load_single_file,
            cache_files,
            chunksize=len(cache_files) // 20 + 1,
            max_workers=max_workers,
            desc="Loading embeddings/scores from *.pt",
        )
    out: dict[tuple[str, str], dict[str, torch.Tensor]] = defaultdict(dict)
    for filepath, val in zip(cache_files, results):
        _, model_name, dataset_name, subset, filename = parse_save_path(filepath)
        out[(model_name, f"{dataset_name}@{subset}")][filename] = val

    # post init for embedding values, and perplexity based on loss
    for (_, dataset_id), v in out.items():
        if "embedding" not in v:
            v["embedding"] = load_embedding_from_dataset(dataset_id)
        if "loss" in v and "perplexity" not in v:
            v["perplexity"] = torch.exp(v["loss"])

    if VERBOSE:
        first_val = next(iter(out.values()))
        logger.info(f"Loaded {len(cache_files)} files into {len(out)} real clusters:")
        for real_cluster_name, real_cluster_values in out.items():
            logger.info(
                f"- {real_cluster_name} ({len(real_cluster_values['embedding'])})"
            )

        logger.info("Loaded first cluster has values:")
        for score_k, score_val in first_val.items():
            logger.info(
                f"- {score_k}: {score_val.shape if isinstance(score_val, torch.Tensor) else len(score_val)}"
            )

        logger.info(f"Model Count: {Counter(k[0] for k in out.keys())}")
        logger.info(f"Dataset Count: {Counter(k[1] for k in out.keys())}")

    return dict(out)  # ty:ignore[invalid-return-type]
