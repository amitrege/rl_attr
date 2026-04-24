"""Finite-horizon adaptive attribution utilities for RL-style settings."""

from rl_attr.base import AdaptiveProcess, BenchmarkCase
from rl_attr.cases import (
    make_action_only_contextual_case,
    make_context_state_dependence_case,
    make_depth_l_case,
    make_exogenous_reduction_case,
    make_multistep_bandit_case,
    make_replay_oracle_case,
    make_reward_state_dependence_case,
    make_structural_gap_case,
    make_two_step_bandit_case,
)
from rl_attr.comparison import (
    change_of_measure_influence,
    pairwise_errors_against_full,
    replay_observable_signature,
    target_family_values,
)
from rl_attr.exact import ExactAttributionComputer

__all__ = [
    "AdaptiveProcess",
    "BenchmarkCase",
    "ExactAttributionComputer",
    "change_of_measure_influence",
    "make_action_only_contextual_case",
    "make_context_state_dependence_case",
    "make_depth_l_case",
    "make_exogenous_reduction_case",
    "make_multistep_bandit_case",
    "make_replay_oracle_case",
    "make_reward_state_dependence_case",
    "make_structural_gap_case",
    "make_two_step_bandit_case",
    "pairwise_errors_against_full",
    "replay_observable_signature",
    "target_family_values",
]
