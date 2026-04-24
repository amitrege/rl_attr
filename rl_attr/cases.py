"""Named theorem-faithful benchmark cases."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rl_attr.base import AdaptiveProcess, BenchmarkCase, FunctionalTarget
from rl_attr.environments import ActionOnlyContextualBanditEnv, FunctionalEnvironment, TwoArmBernoulliBanditEnv
from rl_attr.learners import FunctionalLearner, MirrorDescentBanditLearner
from rl_attr.targets import AverageRewardTarget, IdentityTarget
from rl_attr.utils import sigmoid


def make_exogenous_reduction_case() -> BenchmarkCase:
    """Future kernels are exogenous after the perturbed step."""

    def update(theta: Any, interaction: int, weight: float, step: int) -> float:
        return float(theta) + 0.4 * weight * (1.0 if interaction == 1 else -1.0)

    def kernel(theta: Any, history: tuple[Any, ...], step: int) -> dict[Any, float]:
        if step == 1:
            return {1: 1.0}
        if step == 2:
            return {0: 0.25, 1: 0.75}
        return {0: 0.65, 1: 0.35}

    process = AdaptiveProcess(
        horizon=3,
        initial_theta=0.0,
        learner=FunctionalLearner(update),
        env=FunctionalEnvironment(kernel),
        target=IdentityTarget(),
    )
    return BenchmarkCase(
        name="exogenous-reduction",
        process=process,
        prefix=(1,),
        description="Replay and recollection coincide once the future data law is exogenous.",
    )


def make_replay_oracle_case(gamma: float) -> BenchmarkCase:
    """Appendix replay-oracle insufficiency construction."""

    def update(theta: Any, interaction: Any, weight: float, step: int) -> float:
        if step == 1:
            return weight - 1.0
        return float(interaction)

    def kernel(theta: Any, history: tuple[Any, ...], step: int) -> dict[Any, float]:
        if step == 1:
            return {"z1*": 1.0}
        probability = float(sigmoid(gamma * float(theta)))
        return {0: 1.0 - probability, 1: probability}

    process = AdaptiveProcess(
        horizon=2,
        initial_theta=0.0,
        learner=FunctionalLearner(update),
        env=FunctionalEnvironment(kernel),
        target=IdentityTarget(),
    )
    return BenchmarkCase(
        name=f"replay-oracle-gamma-{gamma:.2f}",
        process=process,
        prefix=("z1*",),
        description="Same replay oracle, different interventional target.",
        metadata={"gamma": gamma},
    )


def make_reward_state_dependence_case(gamma: float) -> BenchmarkCase:
    """Negative frontier with reward-state dependence."""
    case = make_replay_oracle_case(gamma)
    return BenchmarkCase(
        name=f"reward-state-gamma-{gamma:.2f}",
        process=case.process,
        prefix=case.prefix,
        description="Baseline law is matched while reward generation depends on learner state.",
        metadata=case.metadata,
    )


def make_context_state_dependence_case(gamma: float) -> BenchmarkCase:
    """Negative frontier with context-state dependence."""

    def update(theta: Any, interaction: Any, weight: float, step: int) -> float:
        if step == 1:
            return weight - 1.0
        return float(interaction)

    def kernel(theta: Any, history: tuple[Any, ...], step: int) -> dict[Any, float]:
        if step == 1:
            return {"z1*": 1.0}
        probability = float(sigmoid(gamma * float(theta)))
        return {0: 1.0 - probability, 1: probability}

    process = AdaptiveProcess(
        horizon=2,
        initial_theta=0.0,
        learner=FunctionalLearner(update),
        env=FunctionalEnvironment(kernel),
        target=IdentityTarget(),
    )
    return BenchmarkCase(
        name=f"context-state-gamma-{gamma:.2f}",
        process=process,
        prefix=("z1*",),
        description="Baseline law is matched while context generation depends on learner state.",
        metadata={"gamma": gamma},
    )


def make_action_only_contextual_case() -> BenchmarkCase:
    """Positive identification frontier under action-only dependence."""
    reward_probs = {
        (1, 0, 0): 0.25,
        (1, 0, 1): 0.85,
        (1, 1, 0): 0.75,
        (1, 1, 1): 0.35,
        (2, 0, 0): 0.2,
        (2, 0, 1): 0.8,
        (2, 1, 0): 0.7,
        (2, 1, 1): 0.3,
        (3, 0, 0): 0.2,
        (3, 0, 1): 0.8,
        (3, 1, 0): 0.7,
        (3, 1, 1): 0.3,
    }
    env = ActionOnlyContextualBanditEnv(
        context_distributions=(
            {0: 0.6, 1: 0.4},
            {0: 0.55, 1: 0.45},
            {0: 0.5, 1: 0.5},
        ),
        reward_probabilities=reward_probs,
    )
    learner = MirrorDescentBanditLearner(learning_rates=(0.35, 0.2, 0.2), contextual=True)
    target = AverageRewardTarget(
        context_weights={0: 0.5, 1: 0.5},
        reward_probabilities={
            (0, 0): 0.2,
            (0, 1): 0.8,
            (1, 0): 0.7,
            (1, 1): 0.3,
        },
    )
    process = AdaptiveProcess(
        horizon=3,
        initial_theta=np.array([0.45, 0.55], dtype=float),
        learner=learner,
        env=env,
        target=target,
    )
    return BenchmarkCase(
        name="action-only-contextual",
        process=process,
        prefix=((0, 1, 1),),
        description="Action-only contextual bandit where change of measure is exact.",
    )


def make_two_step_bandit_case(
    mu0: float,
    mu1: float,
    q: float,
    eta1: float,
    eta2: float,
) -> BenchmarkCase:
    """Two-step Bernoulli bandit from the strong-separation section."""
    process = AdaptiveProcess(
        horizon=2,
        initial_theta=float(q),
        learner=MirrorDescentBanditLearner(learning_rates=(eta1, eta2)),
        env=TwoArmBernoulliBanditEnv(mu0=mu0, mu1=mu1),
        target=IdentityTarget(),
    )
    return BenchmarkCase(
        name="two-step-bandit",
        process=process,
        prefix=((1, 1),),
        description="Horizon-2 Bernoulli bandit conditioned on z_1^* = (1,1).",
        metadata={"mu0": mu0, "mu1": mu1, "q": q, "eta1": eta1, "eta2": eta2},
    )


def make_multistep_bandit_case(
    mu0: float,
    mu1: float,
    q: float,
    etas: tuple[float, ...],
    name: str = "multistep-bandit",
) -> BenchmarkCase:
    """Longer-horizon bandit used in gap and truncation experiments."""
    process = AdaptiveProcess(
        horizon=len(etas),
        initial_theta=float(q),
        learner=MirrorDescentBanditLearner(learning_rates=etas),
        env=TwoArmBernoulliBanditEnv(mu0=mu0, mu1=mu1),
        target=IdentityTarget(),
    )
    return BenchmarkCase(
        name=name,
        process=process,
        prefix=((1, 1),),
        description="Longer-horizon Bernoulli bandit for exact gap studies.",
        metadata={"mu0": mu0, "mu1": mu1, "q": q, "etas": etas},
    )


def make_structural_gap_case() -> BenchmarkCase:
    """Small adaptive case with a nonzero future-law correction."""
    return make_multistep_bandit_case(
        mu0=0.2,
        mu1=0.85,
        q=0.45,
        etas=(0.28, 0.22, 0.18, 0.14),
        name="structural-gap-bandit",
    )


def make_depth_l_case() -> BenchmarkCase:
    """Moderate horizon case for recollection-depth experiments."""
    return make_multistep_bandit_case(
        mu0=0.25,
        mu1=0.8,
        q=0.5,
        etas=(0.18, 0.15, 0.12, 0.1, 0.08, 0.06),
        name="depth-l-bandit",
    )
