# Rules for agents working on QFV

- **Asset policy (`docs/asset-policy.md`):** Never commit proprietary game assets, decrypted files, executable bytes/strings, screenshots, or unscrubbed run logs to this repository. Keep git hooks enabled (`cargo xtask install-hooks`) and never bypass `cargo xtask policy`.
- **Console keys & system images:** Never decrypt `gameos.xvd` or extract console keys.
- **Licensing (`LICENSE`):** This repository is licensed under **GPL-3.0-or-later**. Audit third-party code before porting, verify license compatibility, and cite source repository and commit in the commit message and `CREDITS.md`.
- **Builds & formatting:** Run `cargo fmt --all` before committing and keep `cargo test --workspace` passing without external game data.
