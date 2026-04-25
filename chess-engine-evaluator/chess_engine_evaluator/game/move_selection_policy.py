from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class MoveSelectionPolicy:
    kind: str
    epsilon: float = 0.0

    @classmethod
    def greedy(cls, epsilon: float = 0.0) -> MoveSelectionPolicy:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"Expected epsilon in [0, 1], got {epsilon}.")
        return cls(kind="greedy", epsilon=epsilon)

    @classmethod
    def weighted(cls) -> MoveSelectionPolicy:
        return cls(kind="weighted")
