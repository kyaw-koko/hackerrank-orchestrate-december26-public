"""HackerRank Orchestrate December 2026 marketing campaign agent package.

Re-exports stdlib ``code`` symbols so tools run from the repo root (such as
``python -m pytest`` importing ``pdb``) do not break when ``code/`` is on
``sys.path[0]``.
"""

from __future__ import annotations

import importlib.util
import sysconfig
from pathlib import Path

_stdlib_code_path = Path(sysconfig.get_path("stdlib")) / "code.py"
if _stdlib_code_path.is_file():
    _spec = importlib.util.spec_from_file_location("_stdlib_code", _stdlib_code_path)
    if _spec is not None and _spec.loader is not None:
        _stdlib_code = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_stdlib_code)
        for _attr in dir(_stdlib_code):
            if not _attr.startswith("__"):
                globals()[_attr] = getattr(_stdlib_code, _attr)
