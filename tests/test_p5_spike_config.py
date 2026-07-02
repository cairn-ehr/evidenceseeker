# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import inspect

import pytest
from bmlib.agents import BaseAgent

from evidenceseeker.config import P5SpikeConfig


def test_defaults_have_distinct_reference_and_judges() -> None:
    cfg = P5SpikeConfig()
    assert cfg.reference_model not in cfg.judge_models


def test_reference_model_overlapping_a_judge_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not also appear in judge_models"):
        P5SpikeConfig(judge_models=["ollama:x"], reference_model="ollama:x")


def test_generator_runs_hotter_than_judges_by_default() -> None:
    cfg = P5SpikeConfig()
    assert cfg.temperature == 0.0
    assert cfg.generator_temperature > cfg.temperature


def test_config_has_goldset_knobs() -> None:
    cfg = P5SpikeConfig()
    assert cfg.cases_per_mode >= 1
    assert 0.0 < cfg.eval_frac < 1.0


def test_generator_max_tokens_exceeds_bmlib_default() -> None:
    # The bmlib BaseAgent default truncates a multi-case JSON blob. Read the
    # default off the signature so a bmlib bump keeps this assertion honest.
    bmlib_default = inspect.signature(BaseAgent.__init__).parameters["max_tokens"].default
    assert isinstance(bmlib_default, int)
    cfg = P5SpikeConfig()
    assert cfg.generator_max_tokens > bmlib_default


def test_generator_max_tokens_rejects_anthropic_nonstreaming_overflow() -> None:
    # bmlib's Anthropic provider is non-streaming; the anthropic SDK raises
    # "Streaming is required ..." above ~21,333 output tokens.
    with pytest.raises(ValueError, match="anthropic non-streaming ceiling"):
        P5SpikeConfig(generator_max_tokens=30_000)


def test_non_anthropic_generator_not_bound_by_anthropic_ceiling() -> None:
    # The ceiling is an anthropic SDK constraint; other providers may go
    # higher, so big batches stay expressible for e.g. local ollama models.
    cfg = P5SpikeConfig(
        generator_model="ollama:qwen3.6:35b-a3b-q8_0",
        generator_max_tokens=30_000,
        cases_per_mode=30,
    )
    assert cfg.generator_max_tokens == 30_000


def test_generator_budget_must_cover_largest_batch() -> None:
    # Scaling a batch knob without raising the token budget must fail loudly
    # at config time, not truncate mid-object at generation time.
    with pytest.raises(ValueError, match="cannot hold the largest"):
        P5SpikeConfig(cases_per_mode=30)


def test_generator_budget_accepts_matched_scaling() -> None:
    # Construction succeeding is the assertion: the validator must accept a
    # budget that was raised in step with the batch size.
    cfg = P5SpikeConfig(cases_per_mode=25, generator_max_tokens=21_000)
    assert cfg.cases_per_mode == 25
