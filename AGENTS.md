# Rules for agents working on QFV

## Safety, asset policy, and licensing

- **Asset policy ([docs/asset-policy.md](docs/asset-policy.md)):** Never commit proprietary game assets, decrypted files, executable bytes or strings, screenshots, or unscrubbed run logs. Install the repo hook (`cargo xtask install-hooks`) and never bypass it (`--no-verify`).
- **512 KiB file size limit:** `cargo xtask policy` rejects files over 512 KiB. `crates/victory-shader/src/emit/lower.rs` is close to the limit; put new code in submodules rather than growing it further. In `crates/victory-gpu`, no file is over about 100 KiB: keep it so.
- **Licensing ([LICENSE](LICENSE)):** This repository is licensed under **GPL-3.0-or-later**. Audit third-party code before porting (build scripts, dependencies, process, network, and file-system APIs), never port auto-updaters or background fetchers, only use GPL-3.0-compatible sources (GPL-3.0, GPL-2.0-or-later, LGPL, MIT, BSD, Apache-2.0; never GPL-2.0-only or unlicensed), and cite the source repository and commit hash in both the commit message and [CREDITS.md](CREDITS.md).
- **Scrub shared logs:** Before sharing a run log outside your machine, strip usernames, machine names, local paths, and title-specific identifiers.

## Workspace layout

- **Two Cargo workspaces:** The root workspace (`rust-toolchain.toml`) builds the Vulkan runtime (`apps/victory`) and all crates under `crates/`. The GUI launcher (`apps/victory-launcher`) is a standalone workspace with its own `rust-toolchain.toml` and `Cargo.lock` (excluded from the root workspace), so run `cargo check`, `cargo clippy`, and `cargo test` inside `apps/victory-launcher` when changing launcher code.
- **Vulkan only:** The Direct3D 12 host backend has been removed. All graphics, memory, descriptor, texture, ray-tracing, and presentation paths target Vulkan 1.4 (`crates/victory-vk` and `crates/victory-gpu`).
- **Diagnostics builds:** Release builds omit debug/trace logs and diagnostic switches. Build `cargo build --profile diag -p victory --features diagnostics` when you need trace logging, captures, Vulkan validation layers (`VICTORY_VK_VVL=1`), or shader-translator DLL hot reloading (see [docs/building-and-cli.md](docs/building-and-cli.md)).

## Builds, formatting, and testing

- **Formatting:** Run `cargo fmt --all` before committing. Keep formatting cleanups separate from feature changes when updating older code.
- **Clippy:** Both CI clippy commands must pass with zero warnings:
  ```powershell
  cargo clippy --workspace --all-targets --locked -- -D warnings
  cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
  ```
- **Test naming and GPU isolation:**
  - `gpu_*` / `vk_gpu_*`: require a physical Vulkan 1.4 GPU. In `victory-gpu`, card tests require `VICTORY_GPU_LOCK=1` (`gate.rs`) and should run single-threaded (`--test-threads=1`). Name any new test that touches a real GPU with `gpu_` or `vk_gpu_`.
  - `warp_*`: software-adapter tests; run single-threaded.
  - `serial_*`: CPU-only tests that share process-global state or time real threads; guard shared globals with a mutex so parallel `cargo test` passes reliably.
  - All other tests must be pure CPU tests that pass in parallel with no GPU and no external files.
- **CI test command:**
  ```powershell
  cargo test --workspace --locked -- --skip ::gpu_ --skip ::vk_gpu_ --skip ::warp_
  ```
  This includes `xtask`'s `repository_passes_policy` check.

## Engineering discipline and known pitfalls

- **Finish before landing:** Develop and A/B-test risky changes behind a switch on a branch, verify both correctness (frame output) and performance on a real GPU, and land completed work default-ON (with `=0` off if an escape hatch is useful) or discard it. Avoid accumulating dead default-OFF flags on `main`.
- **Visual fidelity by default:** Do not silently downgrade textures, LODs, render scale, shader precision, or swap console shaders for simplified substitutes by default.
- **Verify picture with performance:** A timing win only counts if rendered output matches a clean reference without regressions.
- **Known switch traps:**
  - Keep `VICTORY_MERGE_GAP` at `0` (never default-on): a non-zero gap copies unchanged bytes across the gap and can silently overwrite GPU shader writes that landed inside it.
  - Keep `VICTORY_HEAP_RECHECK_KEEP` off (regressed frame time in profiling).
  - Do not overwrite `crates/victory-formats/src/bcpack.rs` with BC7 rotation changes without verifying decoded textures.
- **Targeted shader work:** Avoid translating an entire shader archive at once when iterating on the translator; filter to specific shaders with `--only` or `VICTORY_TRANSLATE_ONLY`.

## Windows shell and file-editing tips

- Prefer direct file edits over `sed` or inline shell/Python replacements; quoting and CRLF handling differ across PowerShell 5.1 and MSYS Git Bash.
- Keep repository text files using LF (`\n`) line endings (use `newline=''` when writing files from Python on Windows).
- In MSYS / Git Bash, prefix commands that pass `/flag`-style arguments to Windows executables with `MSYS_NO_PATHCONV=1` so Bash does not rewrite them into paths.
- Avoid nesting PowerShell inside Bash with complex quoting; write multi-line scripts to a file and run them directly.
