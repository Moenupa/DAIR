import logging
import os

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


VERBOSE = logging.INFO if is_env_enabled("VERBOSE") else logging.WARN
LOGGING_LV = None
if _lv_from_env_var := os.getenv("LOGGING_LV"):
    LOGGING_LV = int(_lv_from_env_var)

logging.basicConfig(
    format="[%(levelname)s|%(asctime)s] %(filename)s:%(lineno)s >> %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=LOGGING_LV or VERBOSE,
)
logging.getLogger("httpx").setLevel(logging.WARN)
