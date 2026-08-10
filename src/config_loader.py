"""
Loads .env + config.yaml and expands ${ENV_VAR} placeholders anywhere
inside the YAML (strings, nested dicts/lists).
"""
import os
import re
import yaml
from dotenv import load_dotenv

_ENV_VAR_RE = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand(value):
    if isinstance(value, str):
        def repl(m):
            var = m.group(1)
            return os.environ.get(var, m.group(0))
        return _ENV_VAR_RE.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_config(config_path: str = "config.yaml", env_path: str = ".env") -> dict:
    """Load .env (for secrets) then config.yaml, expanding ${VARS} against
    the now-loaded environment."""
    load_dotenv(env_path, override=False)

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Could not find {config_path}. Copy config.yaml (provided) "
            f"and edit it to match your app's API."
        )

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return _expand(raw)


def require_env(*names: str) -> dict:
    """Fail fast with a clear message if required env vars are missing."""
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            f"Set them in your .env file (see .env.example)."
        )
    return {n: os.environ[n] for n in names}
