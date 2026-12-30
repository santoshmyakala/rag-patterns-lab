"""RAG patterns. Each sub-package is one pattern with its own pipeline, README and architecture diagram.

Patterns are discovered automatically: adding a folder with a Pattern subclass is all it takes.
"""
from importlib import import_module
from pkgutil import iter_modules

from rag_core.pattern import Pattern


def all_patterns() -> dict:
    """name -> Pattern class, simplest first (by each class's `order`)."""
    found = []
    for mod in iter_modules(__path__):
        if not mod.ispkg:
            continue
        pkg = import_module(f"{__name__}.{mod.name}")
        for attr in getattr(pkg, "__all__", []):
            obj = getattr(pkg, attr)
            if isinstance(obj, type) and issubclass(obj, Pattern):
                found.append(obj)
    return {p.name: p for p in sorted(found, key=lambda p: p.order)}
