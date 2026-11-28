"""Importing the tool modules registers their tools in REGISTRY."""
from . import files, gmail, remember, system, web  # noqa: F401
from .registry import REGISTRY, Tool, tool

__all__ = ["REGISTRY", "Tool", "tool"]
