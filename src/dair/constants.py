import os
import os.path as osp

CACHE_DIR = os.getenv("CACHE_DIR", ".cache")


def sanitize_splitname(
    split: str, valid_names: list[str] = ["train", "test", "val"]
) -> str:
    for name in valid_names:
        if name in split:
            return name

    raise ValueError(f"Unknown split: {split!r}. Expected one of {valid_names}.")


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


def is_env_enabled(env_var: str) -> bool:
    """Check if an environment variable is set to a truthy value."""
    return os.getenv(env_var, "").lower() in ("1", "true", "yes")


VERBOSE = is_env_enabled("VERBOSE")
