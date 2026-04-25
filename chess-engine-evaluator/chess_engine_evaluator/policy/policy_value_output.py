from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class PolicyValueOutput:
    policy: dict[str, float]
    value: float
