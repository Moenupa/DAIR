import logging
import os
import os.path as osp
import re
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable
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


def prepare_save_dir(save_to: str) -> None:
    if save_dir := osp.dirname(save_to):
        os.makedirs(save_dir, exist_ok=True)


class CachePath:
    @staticmethod
    def _find_by_glob(dir_or_file: str) -> list[str]:
        if osp.isfile(dir_or_file):
            return [dir_or_file]
        if osp.isdir(dir_or_file):
            return glob(f"{dir_or_file}/**/*.pt", recursive=True)
        if globbed_files := glob(dir_or_file, recursive=True):
            return globbed_files

        raise ValueError(f"Expected dir or file or valid glob, got {dir_or_file!r}.")

    @staticmethod
    def find_by_glob(
        dir_or_file: str | list[str] | None,
        incl_regex: list[str] | None = None,
        excl_regex: list[str] | None = None,
    ) -> list[str]:
        if dir_or_file is None:
            dir_or_file = [f"{CACHE_DIR}/train"]
        if isinstance(dir_or_file, str):
            dir_or_file = [dir_or_file]
        globbed_files = chain.from_iterable(
            CachePath._find_by_glob(d) for d in dir_or_file
        )
        return CachePath._incl_excl(globbed_files, incl_regex, excl_regex)

    @staticmethod
    def find_by_search(
        model_name: str | None = None,
        model_id: str | None = None,
        dataset_name: str | None = None,
        subset: str | None = None,
        filename: str | None = None,
        split: str = "train",
        exactly_one: bool = False,
    ) -> list[str]:
        if all(
            i is None for i in [model_name, model_id, dataset_name, subset, filename]
        ):
            warnings.warn("Searching without constraints. May output a huge list.")

        glob_pattern = CachePath.prepare_save_to(
            model_path=f"{model_name or '*'}/{model_id or '*'}",
            dataset_path=dataset_name or "*",
            subset=subset or "*",
            split=split,
            filename=(filename or "*"),
            prepare_dir=False,
        )
        out = glob(glob_pattern)
        if VERBOSE and not exactly_one:
            logger.info(
                f"Searching model_name={model_name!r}, model_id={model_id!r}, dataset_name={dataset_name!r}, subset={subset!r}, filename={filename!r}, split={split!r} found {len(out)} files."
            )
            for o in out:
                logger.debug(f"- {o}")

        # post-search checks
        if len(out) == 0:
            warnings.warn(f"Searching with pattern {glob_pattern!r} found no files.")
        if exactly_one and len(out) > 1:
            warnings.warn(
                f"Searching with pattern {glob_pattern!r} expected exactly one file but found {len(out)}: {out}"
            )

        return out

    @staticmethod
    def find_path_before_and_after_training(filepath: str) -> tuple[str, str | None]:
        """Get filepaths, but adjust model to before/after training of the dataset in question.

        There are three models (or checkpoints) for a particular dataset:
        - model just before training on the dataset (`before`)
        - model just after training on the dataset (`after`)
        - current model (`now`), and sometimes `now==after`

        Args:
            filepath (str): Reference cache path (i.e. `now`).

        Returns:
            tuple[str, str | None]: before/after filepaths. after_filepath is None if `now==after`.
        """
        split, model_name, model_id, dataset_name, subset, filename = (
            CachePath.parse_save_path(filepath)
        )
        if split != "train":
            warnings.warn(f"Expected 'train', got {split!r}.")

        def is_trained(x: str) -> bool:
            return dataset_name.lower() in x.lower() or subset.lower() in x.lower()

        assert is_trained(model_name), (
            f"Model {model_name} should be trained on dataset {dataset_name}@{subset}"
        )
        continual_trained_on = model_name.split(":")
        firstseen = [i for i, b in enumerate(continual_trained_on) if is_trained(b)][0]

        before_model_name = ":".join(continual_trained_on[:firstseen])
        before_filepath = CachePath.find_by_search(
            model_name=before_model_name,
            model_id=model_id,
            dataset_name=dataset_name,
            subset=subset,
            filename=filename,
            split=split,
            exactly_one=True,
        )[0]

        if VERBOSE:
            logger.info(
                f"Finding model before training: {filepath!r} -> {before_filepath!r}."
            )

        if firstseen == len(continual_trained_on) - 1:
            return before_filepath, None

        after_model_name = ":".join(continual_trained_on[: firstseen + 1])
        after_filepath = CachePath.find_by_search(
            model_name=after_model_name,
            model_id=model_id,
            dataset_name=dataset_name,
            subset=subset,
            filename=filename,
            split=split,
            exactly_one=True,
        )[0]
        if VERBOSE:
            logger.info(
                f"Finding model after training: {filepath!r} -> {after_filepath!r}."
            )

        return before_filepath, after_filepath

    @staticmethod
    def _incl_excl(
        paths: Iterable[str],
        incl_regex: list[str] | None = None,
        excl_regex: list[str] | None = None,
    ) -> list[str]:
        if incl_regex:
            paths = filter(lambda p: any(re.search(r, p) for r in incl_regex), paths)
        if excl_regex:
            paths = filter(
                lambda p: not any(re.search(r, p) for r in excl_regex),
                paths,
            )
        return list(paths)

    @staticmethod
    def parse_save_path(save_path: str) -> tuple[str, str, str, str, str, str]:
        """Parse save path into breadcrumbs.

        Args:
            save_path (str): path to parse. E.g., .cache/train/Qwen/Qwen3-VL-4B-Instruct/dataset/subset/feat_layer_mid.pt

        Raises:
            ValueError: if path does not match expected format.

        Returns:
            tuple[str, str, str, str, str, str]: split, model_name, model_id, dataset_name, subset, filename_wo_ext
        """
        parts = save_path.split("/")

        if len(parts) < 6:
            raise ValueError(f"Invalid save path: {save_path!r}")

        split, model_name, model_id, dataset_name, subset, filename = parts[-6:]
        return split, model_name, model_id, dataset_name, subset, filename.rstrip(".pt")

    @staticmethod
    def prepare_save_to(
        model_path: str,
        dataset_path: str,
        subset: str,
        split: str,
        filename: str,
        prepare_dir: bool = True,
    ) -> str:
        model_id = model_path.rstrip("/").split("/")[-2:]

        save_to = osp.join(
            CACHE_DIR,
            sanitize_splitname(split),
            *model_id,
            osp.basename(dataset_path),
            subset,
            filename + ".pt",
        )
        if prepare_dir:
            prepare_save_dir(save_to)
        return save_to


def load_single_file(save_path: str) -> torch.Tensor:
    val = torch.load(save_path)
    if not isinstance(val, torch.Tensor):
        warnings.warn(f"Expected torch.Tensor but got {type(val)}. {save_path!r}")

    return val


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
    cache_files = CachePath.find_by_glob(
        cache_dirs_or_files, path_incl_regex, path_excl_regex
    )

    desc = f"Loading embeddings/scores from {cache_dirs_or_files}"
    if max_workers == 0:
        results = list(map(load_single_file, tqdm(cache_files, desc=desc)))
    else:
        results = process_map(
            load_single_file,
            cache_files,
            chunksize=len(cache_files) // 20 + 1,
            max_workers=max_workers,
            desc=desc,
        )

    out: dict[tuple[str, str], dict[str, torch.Tensor]] = defaultdict(dict)
    for filepath, val in zip(cache_files, results):
        _, model_name, model_id, dataset_name, subset, filename = (
            CachePath.parse_save_path(filepath)
        )
        out[(model_name, f"{dataset_name}@{subset}")][filename] = val

        # if the model has been trained, and load before/after grads
        if ":" in model_name and "grad" in filename:
            before_path, after_path = CachePath.find_path_before_and_after_training(
                filepath
            )
            out[(model_name, f"{dataset_name}@{subset}")][f"prev_{filename}"] = (
                load_single_file(before_path)
            )
            out[(model_name, f"{dataset_name}@{subset}")][f"next_{filename}"] = (
                val if after_path is None else (load_single_file(after_path))
            )

    # post init for embedding values, and perplexity based on loss
    for (_, dataset_id), v in out.items():
        if "embedding" not in v:
            v["embedding"] = load_embedding_from_dataset(dataset_id)
        if "loss" in v and "perplexity" not in v:
            v["perplexity"] = torch.exp(v["loss"])

    # logging all loaded keys and one value as example
    if VERBOSE:
        logger.info(f"Loaded {len(cache_files)} files from {len(out)} real clusters:")
        for real_cluster_name, real_cluster_values in out.items():
            logger.info(
                f"- {real_cluster_name} ({len(real_cluster_values['embedding'])})"
            )

        logger.info("First cluster has <entry>: <shape>:")
        first_val = next(iter(out.values()))
        for score_k, score_val in first_val.items():
            logger.info(
                f"- {score_k}: {score_val.shape if isinstance(score_val, torch.Tensor) else len(score_val)}"
            )

        logger.info(f"Model Count: {Counter(k[0] for k in out.keys())}")
        logger.info(f"Dataset Count: {Counter(k[1] for k in out.keys())}")

    return dict(out)  # ty:ignore[invalid-return-type]
