//! The title's statements of final memory, from victory-loader's detours
//! (`streamed_wcheap_hooks`) to the memory engine (`victory_mem::finals`):
//! the streaming pager's placements and releases of physical chunks
//! (`VICTORY_VK_STREAMED_FINALS`, default on) and the write-combined heap's
//! write windows (`VICTORY_VK_WCHEAP_FINALS`, default on), for
//! game_scarlett_master.exe 1.0.2.1 only. Ported from LARP (GPL-3.0,
//! `apps/larp/src/hooks.rs` `streamed_final`/`wcheap_final`).
//!
//! Each event runs on the title thread of the call, inside the title's
//! function. Before the vk backend's engine is attached (or with the D3D12
//! backend) an event does nothing: no guard exists yet to spare.
//!
//! The streaming thread, below the job threads, makes most of these calls, and
//! the recording threads want the same maps: hence the locks' ceiling.

use victory_loader::streamed_wcheap_hooks as hooks;
use victory_mem::ceiling;
use victory_mem::finals::{Buffer, Lock, Windows};

use super::engine::attached_engine;

fn windows(w: hooks::Windows) -> Windows {
    Windows {
        cpu: w.cpu as u64,
        size: w.size as u64,
        gpu: w.gpu as u64,
    }
}

fn buffer(r: hooks::Resource) -> Buffer {
    Buffer {
        memory: r.memory as u64,
        len: r.len as u64,
        mem_flags: r.mem_flags,
        bind: r.bind,
    }
}

fn lock(l: hooks::Lock) -> Lock {
    Lock {
        ptr: l.ptr as u64,
        size: l.size as u64,
        mode: l.mode,
        resource: l.resource.map(buffer),
    }
}

fn placed(w: hooks::Windows, chunks: &[(usize, usize)]) {
    let Some(e) = attached_engine() else {
        return;
    };
    let chunks: Vec<(u64, u64)> = chunks.iter().map(|&(a, s)| (a as u64, s as u64)).collect();
    super::hybrid_geom::on_final_placed(&chunks);
    let _up = ceiling::raise();
    e.streamed_placed(windows(w), &chunks);
}

fn released(w: hooks::Windows, at: usize, size: usize, in_map: bool) {
    super::hybrid_geom::on_final_released(at as u64, size as u64);
    if let Some(e) = attached_engine() {
        let _up = ceiling::raise();
        e.streamed_released(windows(w), at as u64, size as u64, in_map);
    }
}

fn created(r: hooks::Resource, allocates: bool, initial_data: bool) {
    if let Some(e) = attached_engine() {
        let _up = ceiling::raise();
        e.wcheap_created(buffer(r), allocates, initial_data);
    }
}

fn locked(l: hooks::Lock) {
    if let Some(e) = attached_engine() {
        let _up = ceiling::raise();
        e.wcheap_locked(lock(l));
    }
}

fn unlocking(l: hooks::Lock) {
    if let Some(e) = attached_engine() {
        let _up = ceiling::raise();
        e.wcheap_unlocking(lock(l));
    }
}

fn parts_released(memory: usize, cpu_kind: u8) {
    if let Some(e) = attached_engine() {
        let _up = ceiling::raise();
        e.wcheap_released(memory as u64, cpu_kind);
    }
}

/// Places the title hooks the switches ask for in the image of `size` bytes
/// at `base` (`hash`: the original's BLAKE3, hexadecimal), and says what
/// became of each. Call before the title runs.
pub fn install(base: usize, size: usize, hash: &str) {
    let streamed = victory_mem::finals::streamed_on();
    let wcheap = victory_mem::finals::wcheap_on();
    if !streamed && !wcheap {
        tracing::info!(
            "finals: VICTORY_VK_STREAMED_FINALS=0 and VICTORY_VK_WCHEAP_FINALS=0: no title hooks"
        );
        return;
    }
    let events = hooks::Events {
        placed,
        released,
        created,
        locked,
        unlocking,
        parts_released,
    };
    // SAFETY: the caller's promise (the image is mapped and none of it has
    // run); every entry is compared before it is written.
    let report = unsafe { hooks::install(base, size, hash, events, streamed, wcheap) };
    let mut any = false;
    for (name, r) in &report {
        match r {
            Ok(()) => {
                any = true;
                tracing::info!(function = name, "finals: title hook placed");
            }
            Err(e) => tracing::warn!(
                function = name,
                "finals: title hook not placed: {e} (the generic guards stay)"
            ),
        }
    }
    if any {
        victory_mem::finals::set_hooked();
    }
    tracing::info!(
        streamed,
        wcheap,
        placed = report.iter().filter(|(_, r)| r.is_ok()).count(),
        of = report.len(),
        "finals: the title's statements of final memory (VICTORY_VK_STREAMED_FINALS, VICTORY_VK_WCHEAP_FINALS; check with VICTORY_VK_FINAL_CHECK=1)"
    );
}
