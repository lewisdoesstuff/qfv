# Rules for agents working on VIctory (this private build)

These apply to every agent working on this tree: subagents, delegated tasks and scheduled checks.
The parent agent keeps `D:\src\victory-notes\PLAN.md`, which describes the work. This file covers how to work.

## Private
- Never push, fork, or open issues or PRs. Never comment on GitHub, and never post logs or code anywhere.
  The only network use allowed is reading upstream: `git fetch`, `gh pr view`, `gh pr diff`.
- Audit any third-party code before using it: build scripts, dependencies, process and network APIs, file-system APIs.
- Don't decrypt `gameos.xvd`, extract console keys, or use leaked SDKs.

## The shader census
- **Never run the full shader census.** That means any `victory translate D:\Games\Title\shaders.rpf` without `--only`,
  at any `--jobs` value. It runs over ~26k programs, takes 20+ min on every core, and skews the game runs being measured.
- Use `--only FILE` (lines are containers or `#hash`), `VICTORY_TRANSLATE_ONLY`, or
  `D:\src\victory-notes\tools\census-targeted.py` (previous failures plus a fixed regression sample).
- If you need a whole-pack comparison, ask the parent. It runs the full census when the machine is idle.

## The game
- **Never launch the game directly.** Every game run goes through the run queue:
  `bash D:/src/victory-notes/tools/runq/runq.sh submit label=<x> exe=<your diag exe> [env="VICTORY_X=1 ..."] frames=30 build="..." notes="..."`.
  Check it with `runq.sh status`, and read the results in `D:\src\victory-notes\runs\<NN>-<label>\` (RESULT.md, victory.log, frames).
- The queue runs one game at a time and warms the pipeline library with your exe first. Each run starts from a fixed
  past-intro save. Jobs may wait an hour. Don't resubmit, and don't move or edit files in `runq/` (queue, hold, running, done).
- Compare runs with `runs/INDEX.md` (see its current baseline), not with numbers from memory.

## Shared machine
- A game is usually running. Build with `cargo build -j 4`, and keep other CPU work light while a `*-diag` process runs.
- Don't touch `D:\victory-data\cache` (the shared pipeline library and shader cache) or `D:\victory-data\saves-baseline`.
  For experiments, use a scratch folder (`--out`, or `VICTORY_CACHE_DIR` pointed at a copy).
- **GPU tests can hang the driver.** A force-killed test stuck in the driver froze this PC. Run GPU tests one at a time
  with a timeout: `timeout 180 cargo test ... -- --test-threads=1`. If one hangs, report it. Don't kill it again and again.
- Don't edit `D:\src\victory-notes\tools\*` or `D:\src\victory-notes\run-game.sh`. Those belong to the parent.
- Stop the processes you start. Leftover timing or translate processes have spoiled other agents' measurements.

## Code
- Base branch: `local/base`, which is the fxceless fork run through rustfmt plus our merged work. Make your own worktree under
  `D:\src\victory-wt\<name>` on a branch `local/<name>`, and copy `D:\src\victory-wt\base\victory.toml` into it.
- Run `cargo fmt --all` before every commit. Never mix mass reformatting into a feature commit. To pick up a newer base,
  commit `cargo fmt --all` alone first, then merge `local/base`.
- Every commit ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Don't skip hooks.
- Diag builds: `cargo build --profile diag -p victory --features diagnostics`, copied to `D:\src\victory-wt\bin\<name>-diag.exe`.
  Don't overwrite an exe that a queued or running job uses.
