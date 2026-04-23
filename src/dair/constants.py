import os


def is_env_enabled(env_var: str) -> bool:
    """Check if an environment variable is set to a truthy value."""
    return os.getenv(env_var, "").lower() in ("1", "true", "yes")

VERBOSE = is_env_enabled("VERBOSE")
