from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NodeExecutionContext:
    """Input supplied to a workflow node."""

    text: str
    data: Any = None
    has_data: bool = False


@dataclass(frozen=True)
class NodeExecutionOutput:
    """Text and optional structured output produced by a node."""

    text: str
    data: Any = None
    has_data: bool = False