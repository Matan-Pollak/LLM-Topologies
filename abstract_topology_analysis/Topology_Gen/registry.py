"""Topology class registry.

Topology files self-register on import:

    @register("fat_tree")
    class FatTree(Topology): ...

Consumers look them up by name without importing the concrete class.
"""

from __future__ import annotations

from typing import Type

from .constructs import Topology

_REGISTRY: dict[str, Type[Topology]] = {}


def register(name: str):
    def deco(cls: Type[Topology]) -> Type[Topology]:
        if name in _REGISTRY:
            raise ValueError(f"topology {name!r} already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def get(name: str) -> Type[Topology]:
    _ensure_loaded()
    if name not in _REGISTRY:
        raise KeyError(f"unknown topology {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available() -> list[str]:
    _ensure_loaded()
    return sorted(_REGISTRY)


def _ensure_loaded() -> None:
    # Import known topology modules so their @register decorators fire.
    # New families: add an import here.
    from . import fat_tree_direct, fat_tree_v1, dragonfly_plus, hyperx  # noqa: F401
