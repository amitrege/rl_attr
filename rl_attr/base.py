"""Core protocols and containers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Hashable, Mapping, Protocol

Interaction = Hashable
History = tuple[Interaction, ...]
Kernel = Mapping[Interaction, float]
Theta = Any


class Learner(Protocol):
    """Replay learner that updates its internal state from one interaction."""

    def update(
        self,
        theta: Theta,
        interaction: Interaction,
        weight: float,
        step: int,
    ) -> Theta:
        """Return the next learner state."""


class AdaptiveEnv(Protocol):
    """Finite-horizon environment kernel."""

    def kernel(self, theta: Theta, history: History, step: int) -> Kernel:
        """Return the next-interaction law."""


class TargetFunctional(Protocol):
    """Terminal target applied to the final replayed state."""

    def __call__(self, theta: Theta) -> float:
        """Evaluate the target."""


@dataclass(frozen=True)
class AdaptiveProcess:
    """Finite-horizon adaptive learning process."""

    horizon: int
    initial_theta: Theta
    learner: Learner
    env: AdaptiveEnv
    target: TargetFunctional


@dataclass(frozen=True)
class BenchmarkCase:
    """Named theorem or experiment configuration."""

    name: str
    process: AdaptiveProcess
    prefix: History
    description: str = ""
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class FunctionalTarget:
    """Small adapter that makes lambda targets easier to pass around."""

    fn: Callable[[Theta], float]

    def __call__(self, theta: Theta) -> float:
        return float(self.fn(theta))
