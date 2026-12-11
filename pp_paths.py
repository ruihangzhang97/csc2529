"""Resolve submission paths consistently for launchers, YAML configs and downloads.

Only known repository prefixes are relocated; unrelated strings (e.g. prompts)
are left unchanged. User-supplied absolute paths always take precedence.
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULTS = {
    "PP_MODELS": str(ROOT / "models"),
    "PP_TRAIN_DATA": str(ROOT / "data"),
    "PP_OUT": str(ROOT / "outputs"),
    "PP_BENCH": str(ROOT / "data/benchmark"),
}


def get(name):
    """Resolve a PP_* setting from the environment (or its default) to an absolute path; relative values are taken relative to the repository root."""
    value = os.environ.get(name) or DEFAULTS[name]
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else ROOT / path)


MODELS, TRAIN_DATA, OUT, BENCH = (get(k) for k in DEFAULTS)


def expand(value):
    """Expand ${PP_*}, known path prefixes, nested values and JSON model lists."""
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if not isinstance(value, str):
        return value
    if value.lstrip().startswith("["):
        try:
            return json.dumps(expand(json.loads(value)))
        except (ValueError, TypeError):
            pass
    value = re.sub(r"\$\{(\w+)\}",
                   lambda m: get(m[1]) if m[1] in DEFAULTS else os.environ.get(m[1], m[0]), value)
    for prefix, name in (("data/benchmark", "PP_BENCH"), ("models", "PP_MODELS"),
                         ("data", "PP_TRAIN_DATA"), ("outputs", "PP_OUT")):
        if value == prefix or value.startswith(prefix + "/"):
            return str(Path(get(name)) / value[len(prefix):].lstrip("/"))
    return os.path.expanduser(value)
