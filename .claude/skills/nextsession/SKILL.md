---
name: nextsession
description: Use when starting or resuming a work session on evidenceseeker, or when asked to pick up the next piece of work
allowed-tools: Bash(git *), Bash(gh pr *), Bash(gh issue *), Bash(uv run *), Bash(ruff check *)
---
Read `docs/HANDOVER.md` and follow the instructions. Ask me if you have any questions.

## Before starting the work

1. Check that the work HANDOVER's "Next" section names has not already been done somewhere that is not `main`:
   `gh pr list --state all --limit 20`, then `git fetch`, `git branch -a` and
   `git log --all --oneline --since=<last session date>`. HANDOVER can only ever be true of `main`.
2. Make sure `docs/HANDOVER.md` and `docs/ROADMAP.md` represent the current state of progress. If not, update them
   first.
3. Read the design spec in `docs/superpowers/specs/` for any code you are about to touch.
4. Work on a feature branch in the main checkout. A worktree under `.claude/worktrees/` cannot build: `bmlib` is
   the relative path dependency `../../bmlib`.

## General coding rules

1. Prefer pure functions in reusable modules over complex code.
2. Test-driven development.
3. Inline documentation understandable even for junior contributors is mandatory.
4. Keep code files under 500 lines wherever feasible; consider refactoring when files get too large.
5. Avoid technical debt: if you find an error, fix it when possible, else lodge it as an issue on GitHub.
6. No magic numbers: tunables and thresholds live in `src/evidenceseeker/config.py`.
7. All gates must pass before committing, unless I give explicit permission:
   `uv run --no-sync pytest -q`, `uv run --no-sync mypy`, `ruff check .`
   Without `--no-sync`, uv rewrites `uv.lock` whenever the local `bmlib` has moved on. Commit a lockfile change only
   when a dependency change is the point of the work.
8. The spike scripts call paid frontier models and slow local ones. Use `--dry-run` where the script has it, and ask
   me before a real run.

## Ending the session

1. Update `docs/HANDOVER.md` and `docs/ROADMAP.md` to reflect the current state. Prune both: under 500 lines, focused
   on what still needs to be done, very brief on what has been done.
2. Commit the files that belong to the task, by name, and push. Never `git add -A`: `spikes/p5_viability/` holds
   untracked model output and generated cases, and this repo is public.
3. Open a PR to `main` with a clear description and any context reviewers need. Link the relevant GitHub issue if
   there is one.
4. EVERY session ends in at least a DRAFT PR, not only a completed one. If the work is unfinished, blocked or
   mid-review, push the branch and open a **draft** PR whose body says what is done, what is not, and what blocks it.
   The PR list is the first thing I check before the next session, so a session without one has hidden its own work.
   If you truly cannot open one, say so in your final message AND in HANDOVER, naming the branch.
