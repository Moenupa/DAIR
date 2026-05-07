import logging
import os
import warnings

from datasets import Dataset, load_dataset

logger = logging.getLogger(__name__)


def load_dataset_by_partialID(
    dataset_id: str = "DAIR@PathVQA",
    split: str = "train",
) -> "Dataset":
    partial_id, subset = dataset_id.split("/")[-1].split("@")
    hf_path = os.getenv(partial_id, default=None)
    if hf_path is None:
        warnings.warn(
            f"Partial dataset ID {partial_id!r} unknown when loading {dataset_id!r}."
            f" To solve errors during load_dataset(), `export {partial_id}=path/to/dataset.`"
        )
        # fallback to partial_id, hope we can find it via local path
        hf_path = partial_id

    logger.info(f"Loading dataset: {hf_path!r}, subset: {subset!r}, split: {split!r}")

    return load_dataset(hf_path, subset, split=split)
