# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from evidenceseeker.contracts import SupportJudgment
from spikes.p5_viability import generate_cases
from spikes.p5_viability.cases import load_cases
from spikes.p5_viability.generate_cases import build_generation_prompt, parse_generated


def test_build_generation_prompt_names_target_and_count() -> None:
    prompt = build_generation_prompt(SupportJudgment.PARTIAL, 3)
    assert "partial" in prompt
    assert "3" in prompt


def test_parse_generated_attaches_id_and_intended_class() -> None:
    data = {
        "cases": [
            {
                "pico": {
                    "population": {"age_band": "65-74", "sex": "any", "settings": ["outpatient"]},
                    "intervention": {"label": "DrugA", "dose": "10mg"},
                    "comparator": {"label": "DrugB"},
                    "outcomes": [{"label": "mortality", "type": "efficacy"}],
                    "archetype": "non_inferiority",
                    "question_text": "Is DrugA non-inferior to DrugB?",
                    "applicability": "outpatients 65-74",
                },
                "claim": "DrugA is non-inferior to DrugB.",
                "passage": "A pediatric trial found DrugA non-inferior to DrugB.",
                "notes": "population mismatch (pediatric vs elderly)",
            }
        ]
    }
    cases = parse_generated(data, SupportJudgment.DOES_NOT)
    assert len(cases) == 1
    assert cases[0].id == "does_not-0"
    assert cases[0].intended_class is SupportJudgment.DOES_NOT
    assert cases[0].pico.intervention.label == "DrugA"
    assert cases[0].notes is not None


def test_parse_generated_coerces_freetext_comorbidities() -> None:
    # The frontier model emits comorbidities as bare strings, not CodedTerms.
    data = {
        "cases": [
            {
                "pico": {
                    "population": {
                        "age_band": "65-74",
                        "sex": "any",
                        "settings": ["outpatient"],
                        "comorbidities": ["type 2 diabetes", "hypertension"],
                    },
                    "intervention": {"label": "DrugA", "dose": "10mg"},
                    "comparator": {"label": "DrugB"},
                    "outcomes": [{"label": "mortality", "type": "efficacy"}],
                    "archetype": "non_inferiority",
                    "question_text": "Is DrugA non-inferior to DrugB?",
                    "applicability": "outpatients 65-74",
                },
                "claim": "c",
                "passage": "p",
            }
        ]
    }
    cases = parse_generated(data, SupportJudgment.PARTIAL)
    displays = [c.display for c in cases[0].pico.population.comorbidities]
    assert displays == ["type 2 diabetes", "hypertension"]


def test_build_failure_mode_prompt_names_mode_count_and_partial() -> None:
    from spikes.p5_viability.generate_cases import build_failure_mode_prompt

    prompt = build_failure_mode_prompt("significance_overstatement", 4)
    assert "significance_overstatement" in prompt
    assert "4" in prompt
    assert "partial" in prompt


def test_parse_generated_tags_failure_mode() -> None:
    from spikes.p5_viability.generate_cases import parse_generated

    data = {
        "cases": [
            {
                "pico": {
                    "population": {"age_band": "65-74", "sex": "any", "settings": ["outpatient"]},
                    "intervention": {"label": "DrugA", "dose": "10mg"},
                    "comparator": {"label": "DrugB"},
                    "outcomes": [{"label": "mortality", "type": "efficacy"}],
                    "archetype": "non_inferiority",
                    "question_text": "Is DrugA non-inferior to DrugB?",
                    "applicability": "outpatients 65-74",
                },
                "claim": "c",
                "passage": "p",
            }
        ]
    }
    cases = parse_generated(data, SupportJudgment.PARTIAL, failure_mode="applicability_mismatch")
    assert cases[0].failure_mode == "applicability_mismatch"
    assert cases[0].intended_class is SupportJudgment.PARTIAL
    assert cases[0].id == "applicability_mismatch-0"


def test_cli_overrides_the_generator_model_and_token_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    class FakeAgent:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

        def chat_json(self, messages: list[Any]) -> dict[str, Any]:
            return {"cases": []}

    monkeypatch.setattr(generate_cases, "BaseAgent", FakeAgent)
    monkeypatch.setattr(generate_cases, "LLMClient", lambda: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    argv = ["--out", str(tmp_path / "pool.json")]
    argv += ["--model", "deepseek:deepseek-flash", "--max-tokens", "64000"]
    assert generate_cases.main(argv) == 0
    assert seen["model"] == "deepseek:deepseek-flash"
    assert seen["max_tokens"] == 64000


def test_prompts_keep_the_answer_out_of_the_applicability_field() -> None:
    # The judge is shown ``applicability``, so trial details there give it away.
    baseline = generate_cases.build_generation_prompt(SupportJudgment.PARTIAL, 1)
    mode = generate_cases.build_failure_mode_prompt("applicability_mismatch", 1)
    for prompt in (baseline, mode):
        assert "must NOT mention the passage" in prompt


def test_batches_keep_their_own_class_and_a_stable_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Batches run concurrently; each reply must still land under its own label.
    pico = {
        "population": {},
        "intervention": {"label": "A"},
        "comparator": {"label": "B"},
        "outcomes": [{"label": "o", "type": "efficacy"}],
        "archetype": "non_inferiority",
        "question_text": "q",
    }

    class EchoAgent:
        def __init__(self, **kwargs: Any) -> None: ...

        def chat_json(self, messages: list[Any]) -> dict[str, Any]:
            return {"cases": [{"pico": pico, "claim": messages[0].content, "passage": "p"}]}

    monkeypatch.setattr(generate_cases, "BaseAgent", EchoAgent)
    monkeypatch.setattr(generate_cases, "LLMClient", lambda: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    out = tmp_path / "pool.json"
    assert generate_cases.main(["--out", str(out)]) == 0
    cases = load_cases(out)
    labels = [c.failure_mode or c.intended_class.value for c in cases]
    assert labels == [t.value for t in SupportJudgment] + list(generate_cases.FAILURE_MODES)
    assert all(f"'{label}'" in c.claim for label, c in zip(labels, cases, strict=True))
