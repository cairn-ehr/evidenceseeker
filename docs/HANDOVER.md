# HANDOVER — evidenceseeker

Current state and the next step. The longer view is in [ROADMAP.md](ROADMAP.md). Keep this short and prune it every
session.

_Last updated: 2026-12-23, true of `main` at `f8decac` (PR #9) plus branch `fix/p5-errored-frontier-labels`._

## Next

**Build the P5 gold set** with the tooling merged in PR #7 (commands: `spikes/p5_viability/README.md`, "Gold set
(Stage 2)"; design: [spec](superpowers/specs/2026-06-19-p5-goldset-design.md)):

1. Done 2026-12-23: `cases/pool.json` holds 36 cases (they split into 12 eval and 24 train). Written by
   `deepseek:deepseek-flash`, because the Anthropic account had no credit. The file is untracked, on this machine only.
2. **Human, next:** proofread the pool. Decide first where `partial` ends and `does_not` begins: the generator used both
   for the same kind of mismatch (dose: `partial-1` and `does_not-1`; population: `partial-4` and `does_not-4`), and the
   judge prompt allows either. Also check the `contradicts` cases whose trial differs from the PICO (0 to 4).
3. Split into eval and train, then emit the eval worksheet. Needs Anthropic credit: labels default to Sonnet 5.6.
4. **Human:** set the `gold:` lines in the worksheet. Then ingest it.
5. Frontier-label the train partition. Exit code 1 means some calls failed and those cases have no label: rerun.

## State

- **Built:** typed contracts, the non-inferiority harness (with a stub advisor), the P5 citation-support agent
  (`src/evidenceseeker/primitives/`) and the P5 viability spike with its gold-set tooling.
- **Decided 2026-06-19:** the P5 fine-tuning base is phi-4 14B (`ollama:phi4:14b-q8_0`): accuracy 0.85, false support
  0.07 on the 20-case screen, at about 133 s. The reference was Sonnet 4.6; only one case has a human label.
- **Not built:** every other primitive, a real `Advisor`, the service transport, CI.

## Watch out

- `spikes/p5_viability/cases/`, `out4/` and `out5/` are untracked and not ignored. They hold the original 20 cases and
  the model comparison results. Whether to commit or ignore them is undecided; do not delete them.
- `bmlib` is an editable path dependency on `../../bmlib`, so the repo does not build from a worktree or on a hosted
  CI runner without extra set-up.
- `uv.lock` is behind the local `bmlib` (`uv lock --check` fails). Use `uv run --no-sync` until it is refreshed on
  purpose.
- `reference_model` and `generator_model` moved from Sonnet 4.6 to Sonnet 5.6 on 2026-12-23. The saved
  `out*/` judgments are keyed to 4.6, so `compare_model.py` exits with an error until `run_viability.py` is rerun
  (paid). Accuracy figures from before that date are against 4.6 and are not comparable with new ones.
- The local `bmlib` no longer sends a temperature to Anthropic models, so `generator_temperature` and the greedy judge
  setting in `P5SpikeConfig` have no effect on Sonnet. Frontier labels may differ between runs.
- All five `supports` claims in the pool quote the trial's confidence intervals; no other class does. A model could
  learn that cue instead of the evidence. Fix it in the generator prompt before scaling the train set up.
- The DeepSeek provider needs the `openai` package: `uv run --no-sync --with openai python ...`.
