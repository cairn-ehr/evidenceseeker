---
name: finalcheck
description: Use when a PR on evidenceseeker is ready for its final pre-merge pass, or when asked to get the current PR ready to merge
allowed-tools: Bash(git *), Bash(gh pr *), Bash(gh run *), Bash(gh issue *), Bash(uv run *), Bash(ruff check *)
---
Run these steps in order on the PR for the current branch. Find it with
`gh pr view --json number,url,headRefOid,isDraft`. If there is none, stop and tell me.

1. **Review.** Invoke the `pr-review-toolkit:review-pr` skill via the Skill tool and let it finish.

2. **Fix.** Address the review's findings one by one. Fix what is manageable in this session, test-first where it is a
   code bug, and file a GitHub issue for the rest. Merge `origin/main` first if the branch is behind. Update
   `docs/HANDOVER.md` / `docs/ROADMAP.md` only where the fixes change them. Then review the resulting diff once more.

3. **Run the local gates** on the final tree. Re-run all of them after the last edit: a gate is evidence only for the
   tree it ran against.

   | Gate | Command | Passes when |
   |---|---|---|
   | Tests | `uv run --no-sync pytest -q` | exit 0 |
   | Types | `uv run --no-sync mypy` | exit 0 |
   | Lint | `ruff check .` | exit 0 |
   | Acceptance harness | `PYTHONPATH=src uv run --no-sync python tests/acceptance/run_noninferiority_eval.py --gold tests/acceptance/gold/noninferiority.example.json --dry-run` | `reports passing: 1/2`, **exit 1** |

   - The harness exits 1 by design while the advisor is a stub: `ni-001` fails and the out-of-scope `ni-decoy-001`
     passes. A traceback, or any other result, is a failure.
   - Judge the other gates by **exit code**, never by filtered output: `cmd | tail` reports `tail`'s status.
   - `--no-sync` stops uv rewriting `uv.lock` when the local `bmlib` has moved on.
   - `ruff format` is not a gate: about half the files predate it. Do not reformat files the PR does not touch.
   - Never get a gate to pass by skipping or deleting tests, adding `type: ignore` / `noqa`, or lowering an
     `EvalConfig` threshold, without my explicit permission. If the same failure survives three fix attempts, stop
     and report what you tried.

4. **Push.** Commit the files that belong to the PR, by name (`spikes/p5_viability/` holds untracked model output),
   and push. Never force-push without asking me. Confirm it landed: after `git fetch origin`, `git status -sb` shows
   no `ahead`, and the PR's `headRefOid` equals `git rev-parse HEAD`.

5. **CI.** Run `gh pr checks <n>`.
   - **"no checks reported"** and no `.github/workflows/` directory: this repo has no CI, so step 3 is the only
     evidence. Say so in the report; do not call CI green.
   - **Checks exist:** wait until none is pending. For a failure, read the cause with
     `gh run list --branch "$(git branch --show-current)" --limit 5` and `gh run view <run-id> --log-failed`,
     reproduce it locally, fix the root cause, and repeat from step 3. If the code is not the cause (runner outage,
     network flake), rerun once with `gh run rerun <run-id> --failed`; if it fails the same way again, stop and
     report. Never weaken CI config to pass.

6. **Report** the PR URL, each gate's result, the CI status, the issues filed, and anything still owed by a human
   (proofreading generated cases, gold labels, real model runs). Never mark human-owed work as done. Do not merge:
   that is my call.
