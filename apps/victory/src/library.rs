//! `victory library`: the host pipeline library on disk
//! (`victory_gpu::pipeline`'s library: 16 shards, and the old single file
//! of earlier builds).

use anyhow::{Context, Result, bail};

use crate::LibraryCommand;
use crate::warm;

pub fn run(what: LibraryCommand) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let configured = cfg.cache_subdir("pipelines")?;
    match what {
        LibraryCommand::Info { out } => {
            let dir = out.unwrap_or(configured);
            println!("pipelines    {}", dir.display());
            for line in victory_gpu::pipeline::library_describe(&dir) {
                println!("  {line}");
            }
            Ok(())
        }
        LibraryCommand::Split {
            out,
            rpf,
            no_rpf,
            jobs,
            retire,
            force,
        } => {
            let dir = out.clone().unwrap_or_else(|| configured.clone());
            warm::run(warm::Options {
                out,
                rpf,
                no_rpf,
                jobs,
                limit: None,
                compute_only: false,
                dry_run: false,
                save_minutes: 5,
                force,
                promote_only: true,
            })?;
            if retire {
                // Checked again: the old file must be open nowhere.
                if !warm::running_games().is_empty() && warm::same_dir(&dir, &configured) {
                    bail!("a game seems to be running: the old library file is left in place");
                }
                let moved = victory_gpu::pipeline::library_retire_legacy(&dir)
                    .context("retiring the old library file (is a game using it?)")?;
                for path in moved {
                    println!("retired      {}", path.display());
                }
            }
            Ok(())
        }
        LibraryCommand::Bench { out } => {
            if warm::same_dir(&out, &configured) {
                bail!(
                    "bench writes files beside the library: give it a copy of the pipeline folder"
                );
            }
            victory_gpu::pipeline::use_pipeline_cache(out.clone());
            println!("pipelines    {}", out.display());
            for line in victory_gpu::pipeline::library_bench(&out)? {
                println!("  {line}");
            }
            Ok(())
        }
    }
}
