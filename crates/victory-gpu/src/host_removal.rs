//! What is said when the host device is removed: the context of the moment (`log_removal_context`) and the
//! device-removed data (`Host::removal_data`), out of `host.rs` for its size.

use super::*;

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(
            text,
            "\n  {:.1} ms before, thread {thread}: {what}",
            ms(*at)
        );
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    // Said once, and whoever comes second waits for it to be said: the
    // thread that ends the run (`fail`) must not exit while another is
    // still writing it (run 377: a recording thread found the removal and
    // took the report, the submitting thread failed and exited 1 ms later,
    // and nothing of it reached the log). Said also with device-removed
    // data off when the hang ring or marks are on (the Aftermath runs).
    static SAID: std::sync::Once = std::sync::Once::new();
    if !(trail_on() || dred_any() || crate::hang_ring::on() || crate::hang_marks::on()) {
        return;
    }
    SAID.call_once(say_removal_context);
}

/// [`log_removal_context`]'s text, said once.
fn say_removal_context() {
    if trail_on() {
        tracing::error!("when the host device went: {}", removal_context());
    }
    // The memory at this moment: the memory line is up to five seconds
    // old, and a card or a PC out of memory would not be in it.
    tracing::error!("memory when the host device went: {}", removal_memory());
    // What was made and let go lately (`VICTORY_HANG_RING`): a use after
    // free names a range let go here.
    if crate::hang_ring::on() {
        tracing::error!(
            "host memory made and let go lately (VICTORY_HANG_RING): {}",
            crate::hang_ring::report(64)
        );
    }
    // Which lists the card was in (`VICTORY_HANG_MARKS`).
    if crate::hang_marks::on() {
        tracing::error!(
            "the card's marks of the lists it ran (VICTORY_HANG_MARKS): {}",
            crate::hang_marks::report()
        );
    }
    // What the clamp preludes asked for (diagnostics): a prelude runs
    // before its list draws, so a list the card stopped in has its words.
    #[cfg(feature = "diagnostics")]
    tracing::error!(
        "the clamp preludes' last notes, by their list's hang mark: {}",
        crate::indirect_hoist::report()
    );
    // `VICTORY_RECORD_BUFFERS_VERIFY`: the counts so far (827 and 831 hung
    // before the world, where the frame line starts), as one "frame".
    if victory_shader::emit::record_buffers_verify_on() {
        tracing::error!(
            "VICTORY_RECORD_BUFFERS_VERIFY counts since the last line follow (totals: 'per frame' is over 1)"
        );
        crate::record_windows::verify::line(1.0);
    }
    if let Some(host) = host() {
        match host.video_memory_groups() {
            Some(_) => host.log_video_memory("where the removal was found"),
            None => tracing::error!(
                "video memory where the removal was found: the system gives no numbers (the adapter does not answer)"
            ),
        }
    }
    // With device-removed data on (any form of `VICTORY_D3D12_DRED`): the
    // runtime's data too, unless a submission's own report is in the log
    // already. Such a report came only from the three places that wait for
    // a submission; a removal found anywhere else (a view being made, a
    // tile mapped) printed none of it, and one still being made when the
    // run ended never reached the log (run 827). Without the lookups in our
    // own tables: whoever calls may hold their locks.
    // (Not when this thread's own report follows, in `fail`'s text.)
    if dred_any()
        && !DATA_DONE.load(Ordering::Relaxed)
        && !DATA_OWED.with(std::cell::Cell::get)
        && let Some(host) = host()
    {
        tracing::error!(
            "device-removed data, asked where the removal was found{}",
            host.removal_data_of(&[], false)
        );
        if DATA_OWED.with(|o| o.replace(false)) {
            DATA_DONE.store(true, Ordering::Relaxed);
            DATA_MAKING.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Host {
    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    pub(super) fn removal_data(&self, runs: &[&HostList]) -> String {
        self.removal_data_of(runs, true)
    }

    /// [`Host::removal_data`]; `tables`: whether a faulting address is also
    /// looked up in our own tables (title memory copies, view heaps), which
    /// takes their locks.
    ///
    /// With the data on in any form ([`Dred`]) the report says each of its
    /// three parts whatever the runtime answered: why the device went, the
    /// page fault (an address, none reported, or the call failed) and the
    /// breadcrumbs (how many lists the runtime returned, none, or the call
    /// failed). Run 277's report had neither a fault nor a breadcrumb, and
    /// nothing in it said whether the runtime had been asked in vain.
    pub(super) fn removal_data_of(&self, runs: &[&HostList], tables: bool) -> String {
        if !DATA_OWED.with(|o| o.replace(true)) {
            DATA_MAKING.fetch_add(1, Ordering::Relaxed);
        }
        let said = dred_any();
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return if said {
                "; device-removed data: this device has no interface for it".to_owned()
            } else {
                String::new()
            };
        };
        let mut text = String::new();
        let mut fault_va = None;
        if said {
            // SAFETY: a plain query.
            let reason = match unsafe { self.device.GetDeviceRemovedReason() } {
                Ok(_) => "none, the device is not removed".to_owned(),
                Err(e) => format!("{:#010X}", e.code().0),
            };
            text.push_str(&format!(
                "; device-removed data ({}): removal reason {reason}; {} host objects named, {} of them made while frames are drawn",
                dred_mode().text(),
                NAMED[0].load(Ordering::Relaxed),
                NAMED[1].load(Ordering::Relaxed)
            ));
        }
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            let fault = dred.GetPageFaultAllocationOutput1();
            // Said either way: no address, or no answer at all.
            match &fault {
                Ok(_) if said && dred_mode() == Dred::Crumbs => {
                    text.push_str("; page fault: not tracked in this form")
                }
                Ok(f) if said && f.PageFaultVA == 0 => {
                    text.push_str("; page fault: no fault address reported")
                }
                Err(e) if said => text.push_str(&format!("; page fault: the call failed ({e})")),
                _ => {}
            }
            if let Ok(fault) = fault
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                let mut found = 0;
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        found += names.len();
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                if found == 0 {
                    text.push_str(
                        "; inside no allocation the runtime lists, alive or freed lately",
                    );
                }
                if tables {
                    text.push_str(&crate::shadow::near(va));
                    text.push_str(&crate::descriptor::host::near_heaps(va));
                }
            }
            // `faults` keeps no breadcrumbs: none are asked for.
            if dred_mode() == Dred::Faults {
                text.push_str("; breadcrumbs: not kept in this form");
                return text;
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let mut crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    if said {
                        text.push_str(&format!("; breadcrumbs: the call failed ({e})"));
                    } else {
                        text.push_str(&format!("; no breadcrumbs ({e})"));
                    }
                    return text;
                }
            };
            // An empty list within a millisecond of the removal (run 277):
            // asked again for half a second before it is believed.
            let mut asked = 0u32;
            while said && crumbs.pHeadAutoBreadcrumbNode.is_null() && asked < 10 {
                std::thread::sleep(std::time::Duration::from_millis(50));
                asked += 1;
                if let Ok(again) = dred.GetAutoBreadcrumbsOutput() {
                    crumbs = again;
                }
            }
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            if said {
                let again = if asked > 0 {
                    format!(", asked {asked} more times over {} ms", asked * 50)
                } else {
                    String::new()
                };
                if progress.is_empty() {
                    text.push_str(&format!(
                        "; breadcrumbs: the runtime returned none (nodes 0{again})"
                    ));
                } else {
                    text.push_str(&format!(
                        "; breadcrumbs: data returned (nodes {}{again})",
                        progress.len()
                    ));
                }
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // Not among `runs` (a flight still in the air): the
                    // notes every marked list leaves (`note_list`).
                    #[cfg(feature = "diagnostics")]
                    let elsewhere = match run {
                        Some(r) => Some((r.notes.clone(), r.pipelines.clone())),
                        None => list.and_then(|l| list_notes(l as usize)),
                    };
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> =
                        elsewhere.as_ref().map_or_else(Vec::new, |(notes, _)| {
                            let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                            history
                                .iter()
                                .enumerate()
                                .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                                .zip(notes.iter())
                                .map(|((at, _), (note, range))| {
                                    let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                    (at as u32, format!("{note}{}", place.unwrap_or_default()))
                                })
                                .collect()
                        });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    // A list that never started; and in `light`, where no
                    // marker says what a command runs, every stopped list.
                    if (done == 0 || matches!(dred_mode(), Dred::Light | Dred::Crumbs))
                        && let Some(r) = run
                    {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                    // A stopped list found only by its notes: its pipelines
                    // too (a marker may be missing for its command).
                    #[cfg(feature = "diagnostics")]
                    if done > 0
                        && run.is_none()
                        && let Some((_, pipelines)) = &elsewhere
                    {
                        let pipelines = pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(
                            " (a list in no submission at hand, found by its notes), its pipelines {pipelines:?}"
                        ));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }
}
