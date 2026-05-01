import logging
import os

logging.basicConfig(
    format="[%(levelname)s|%(asctime)s] %(filename)s:%(lineno)s >> %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)

CACHE_DIR = os.getenv("CACHE_DIR", ".cache")
SEED = int(os.getenv("SEED", "42"))


def sanitize_splitname(
    split: str, valid_names: list[str] = ["train", "test", "val"]
) -> str:
    for name in valid_names:
        if name in split:
            return name

    raise ValueError(f"Unknown split: {split!r}. Expected one of {valid_names}.")


def is_env_enabled(env_var: str, default: str = "") -> bool:
    """Check if an environment variable is set to a truthy value."""
    return os.getenv(env_var, default).lower() in ("1", "true", "yes")


VERBOSE = is_env_enabled("VERBOSE")
