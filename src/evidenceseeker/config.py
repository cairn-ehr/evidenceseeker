# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tunables for the acceptance harness. No magic numbers in harness code —
every threshold lives here so a gate change is a config change, not an edit."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Observed frontier output is ~650 tokens per generated case (PICO + claim +
# passage + notes); padded so the budget check errs toward demanding more
# headroom rather than permitting mid-object truncation. Keep in sync with the
# case JSON schema in spikes/p5_viability/generate_cases.py.
GENERATOR_TOKENS_PER_CASE_ESTIMATE = 800

# bmlib's Anthropic provider is non-streaming, and the anthropic SDK refuses
# non-streaming requests expected to exceed 10 minutes: max_tokens > ~21,333
# raises "Streaming is required ..." (opus-4.0/4.1 snapshots cap lower still,
# at 8,192). Only anthropic: models are subject to this ceiling.
ANTHROPIC_NONSTREAMING_MAX_TOKENS = 21_333


class EvalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Fraction of gold reports that must clear every applicable rubric item.
    # Structural completeness is binary and cheap, so the default gate is total:
    # every report must be shaped like a trustworthy report. Semantic
    # correctness (does the bottom line match the reference answer?) is a
    # separate human / LLM-judge pass, deliberately out of this harness.
    min_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)

    # A claim must cite at least this many supporting passages to count as
    # grounded (P5). Counter-claims are exempt.
    min_supporting_citations_per_claim: int = Field(default=1, ge=0)


class P5SpikeConfig(BaseModel):
    """Tunables for the P5 small-model viability spike."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    judge_models: list[str] = Field(
        default_factory=lambda: [
            "ollama:medgemma1.5:4b-it-q8_0",
            "ollama:medgemma:27b-it-q8_0",
            "ollama:gemma4:12b-it-qat",
            "ollama:gemma4:31b-it-qat",
            "ollama:qwen3.6:35b-a3b-q8_0",
        ]
    )
    reference_model: str = "anthropic:claude-sonnet-4-6"
    generator_model: str = "anthropic:claude-sonnet-4-6"
    cases_per_class: int = Field(default=5, ge=1)
    # Per-failure-mode case count for the gold-set pool (significance / applicability).
    cases_per_mode: int = Field(default=8, ge=1)
    # Fraction of each stratum routed to the human-verified eval partition.
    eval_frac: float = Field(default=0.3, gt=0.0, lt=1.0)
    # Judges run greedy (0.0) for reproducibility; case authoring wants some
    # variety, hence a separate, higher generator temperature.
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    generator_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # Case authoring emits several full cases as one JSON blob; the bmlib
    # BaseAgent default (4096) truncates it mid-object -> unparseable. Give the
    # generator ample output headroom. Judges stay on the small default.
    # Anthropic generator models are additionally capped by
    # ANTHROPIC_NONSTREAMING_MAX_TOKENS (enforced in a validator below).
    generator_max_tokens: int = Field(default=16384, ge=1)
    # Informational verdict threshold — NOT a hard gate.
    max_false_support_rate: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _reference_not_a_judge(self) -> "P5SpikeConfig":
        if self.reference_model in self.judge_models:
            raise ValueError(
                f"reference_model {self.reference_model!r} must not also appear in judge_models"
            )
        return self

    @model_validator(mode="after")
    def _generator_budget_covers_largest_batch(self) -> "P5SpikeConfig":
        # The token budget must scale with the batch knobs, or raising a case
        # count silently reinstates the truncate-then-unparseable failure.
        largest_batch = max(self.cases_per_class, self.cases_per_mode)
        needed = largest_batch * GENERATOR_TOKENS_PER_CASE_ESTIMATE
        if self.generator_max_tokens < needed:
            raise ValueError(
                f"generator_max_tokens={self.generator_max_tokens} cannot hold the largest "
                f"generation batch ({largest_batch} cases x ~{GENERATOR_TOKENS_PER_CASE_ESTIMATE} "
                f"tokens/case = {needed}); raise generator_max_tokens or lower the batch size "
                f"(anthropic models cap at {ANTHROPIC_NONSTREAMING_MAX_TOKENS}, i.e. batches of "
                f"~{ANTHROPIC_NONSTREAMING_MAX_TOKENS // GENERATOR_TOKENS_PER_CASE_ESTIMATE} — "
                "beyond that, split the generation into smaller batches)"
            )
        return self

    @model_validator(mode="after")
    def _generator_max_tokens_within_anthropic_ceiling(self) -> "P5SpikeConfig":
        if (
            self.generator_model.startswith("anthropic:")
            and self.generator_max_tokens > ANTHROPIC_NONSTREAMING_MAX_TOKENS
        ):
            raise ValueError(
                f"generator_max_tokens={self.generator_max_tokens} exceeds the anthropic "
                f"non-streaming ceiling ({ANTHROPIC_NONSTREAMING_MAX_TOKENS}); lower it or "
                "split the generation into smaller batches"
            )
        return self
