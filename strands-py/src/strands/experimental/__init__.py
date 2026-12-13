"""Experimental features.

This module implements experimental features that are subject to change in future revisions without notice.
"""

import importlib
from typing import Any

from . import checkpoint, steering, tools
from .agent_config import config_to_agent

# `bidi` and `context_manager` are deprecated aliases for stable packages and are left out: importing
# them here would warn on every `strands.experimental` import.
__all__ = ["adhocracy", "checkpoint", "config_to_agent", "tools", "steering"]

_LAZY_SUBMODULES = ("adhocracy",)
_DEPRECATED_SUBMODULES = ("bidi", "context_manager")


def __getattr__(name: str) -> Any:
    """Import lazy and deprecated alias submodules on first attribute access.

    ``adhocracy`` stays lazy to avoid importing the multi-agent stack while the core event loop
    imports experimental checkpoint types. Deprecated aliases also warn from their own modules.

    Args:
        name: Attribute being read.

    Returns:
        The requested submodule. Deprecated aliases warn as they are imported.

    Raises:
        AttributeError: For any name that is not a supported lazy submodule.
    """
    if name in _LAZY_SUBMODULES or name in _DEPRECATED_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
