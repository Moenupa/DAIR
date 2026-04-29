import logging

import numpy as np
from datasets import Dataset, load_dataset

from .constants import VERBOSE

logger = logging.getLogger(__name__)


def load_dataset_with_caution(
    dataset_path: str,
    subset: str,
    split: str,
    max_dataset_samples: int | None = None,
    max_dataset_threshold: int | None = 60_000,
) -> Dataset:
    dataset = load_dataset(dataset_path, subset, split=split)
    if (
        max_dataset_samples is not None
        and max_dataset_threshold is not None
        and len(dataset) > max_dataset_threshold
    ):
        # a safety check to prevent accidentally processing a very large dataset
        raise ValueError(
            f"{dataset_path}~{subset}@{split} has {len(dataset)} samples, exceeds threshold {max_dataset_threshold}."
            " Please set 'max_dataset_samples!=None' or a higher 'max_dataset_threshold' to proceed."
        )

    if max_dataset_samples is not None and max_dataset_samples < len(dataset):
        rng = np.random.default_rng(seed=42)
        dataset = dataset.select(
            rng.choice(len(dataset), size=max_dataset_samples, replace=False)
        )
    if VERBOSE:
        logger.info(
            f"Loaded dataset {dataset_path}~{subset}@{split} with {len(dataset)} samples."
        )
        logger.info(dataset)

    return dataset
