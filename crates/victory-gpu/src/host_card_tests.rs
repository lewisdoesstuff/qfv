//! `host.rs`'s end-to-end tests of copies in the card's memory (`queue2_tests`)
//! and of title copies behind dispatches (`copy_order`).

#[allow(unused_imports)]
use super::*;

/// The host's own paths for a copy in the card's memory, end to end, on
/// the software adapter only: the title's bytes go up, a shader reads them
/// and writes, and what it wrote comes back into title memory. Run it with
/// the switches under test in the environment (they are read once per
/// process); it does nothing unless the host device is the software
/// adapter (`VICTORY_D3D12_WARP=1` in a diagnostics build) and the copy is
/// in the card's memory (`VICTORY_CARD_BUFFERS_MIN_MB=1`):
///
/// `VICTORY_D3D12_WARP=1 VICTORY_CARD_BUFFERS_MIN_MB=1 [VICTORY_QUEUE2=n]
///  [VICTORY_RELAY=2 | VICTORY_LATE_WAIT=3] cargo test -p victory-gpu
///  --features diagnostics queue2_tests`
///
/// The same title memory must come out whatever the switches: through the
/// direct queue alone, and through the copy queues.
mod queue2_tests {
    use super::*;

    /// Whether the host device is the software adapter.
    fn software() -> bool {
        host()
            .and_then(|h| h.adapter.as_ref())
            // SAFETY: a plain query.
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0)
    }

    /// A test of this module that its own process cannot run (`why`): the
    /// module's `gpu_` tests run once in a child with the software adapter,
    /// the copy in the card's memory and the relay (`crate::test_child`;
    /// one child for all of them: a device each cost the GPU lock ~15 s).
    fn queue2_child(why: &str) {
        crate::test_child::run_in_child(
            "queue2_tests",
            &["queue2_tests::gpu_"],
            &[
                ("VICTORY_D3D12_WARP", "1"),
                ("VICTORY_CARD_BUFFERS_MIN_MB", "1"),
                ("VICTORY_RELAY", "2"),
            ],
            why,
        );
    }

    /// `memory[to] = memory[from] + add`, after `spin` steps.
    const ADD: &str = r#"
    #define RS "RootConstants(num32BitConstants=4, b0), UAV(u0)"
    cbuffer What : register(b0) { uint to; uint from; uint add; uint spin; };
    RWByteAddressBuffer memory : register(u0);
    [RootSignature(RS)]
    [numthreads(1, 1, 1)]
    void main() {
    uint h = 0u;
    [loop]
    for (uint i = 0u; i < spin; i++) {
        h = (h ^ memory.Load(from)) * 0x01000193u;
    }
    memory.Store(to, memory.Load(from) + add + (h & 0u));
}
"#;

    #[test]
    #[cfg_attr(
        not(feature = "diagnostics"),
        ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
    )]
    fn gpu_title_bytes_go_up_and_shader_writes_come_back_whatever_the_queues() {
        round_trip(0);
    }

    /// `VICTORY_SUBMIT_PIPE` (`host_pipe`): the same round trip with the
    /// lists sent by `victory-send` while the next submission is prepared;
    /// title memory must come out byte for byte as without it.
    #[test]
    #[cfg_attr(
        not(feature = "diagnostics"),
        ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
    )]
    fn gpu_the_round_trip_with_submissions_in_two_stages() {
        with_pipe(|| round_trip(0));
    }

    /// The pipe, the legal rewrite (inplace's review): each round the title
    /// waits for the last submission's fence and then rewrites the same
    /// dword for the next; each round's shader reads its own round's value.
    #[test]
    #[cfg_attr(
        not(feature = "diagnostics"),
        ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
    )]
    fn gpu_a_rewrite_after_the_fence_is_what_the_next_submission_reads() {
        with_pipe(|| round_trip_as(0, true));
    }

    /// The pipe, out of order: `victory-send` held while the submitting
    /// thread prepares the rounds. Every round refreshes memory the round
    /// before declared its shaders write, so the second waits for the first
    /// to land, which cannot happen before B sends it: the rounds stand,
    /// B holds a job, and once B is let go every round completes with title
    /// memory right (no deadlock, A's order kept).
    #[test]
    #[cfg_attr(
        not(feature = "diagnostics"),
        ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
    )]
    fn gpu_rounds_wait_for_a_held_send_and_complete_once_it_goes() {
        with_pipe(|| {
            // (The software adapter asked here too: the rounds run on a
            // thread of their own, which cannot ask for a child.)
            if !late() || !relay() || !software() {
                queue2_child(
                    "not sent ahead through the relay (VICTORY_RELAY=2), or not the software adapter",
                );
                return;
            }
            pipe::hold(true);
            let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let rounds = {
                let done = done.clone();
                std::thread::spawn(move || {
                    round_trip(0);
                    done.store(true, Ordering::SeqCst);
                })
            };
            std::thread::sleep(std::time::Duration::from_millis(500));
            let standing = pipe::queued();
            let finished = done.load(Ordering::SeqCst);
            pipe::hold(false);
            rounds.join().expect("the rounds");
            if standing == 0 && finished {
                // (Skipped inside: not the software adapter, or no card copy.)
                return;
            }
            assert!(!finished, "the rounds finished with B held");
            assert!(standing >= 1, "B held no job while the rounds stood");
            assert!(done.load(Ordering::SeqCst));
        });
    }

    /// The pipe and texture staging (inplace's review): the one buffer
    /// shared across submissions with no flight guard (`Staging::refresh`,
    /// in A). Each round the title rewrites the whole texture, its list
    /// uploads it as the staging buffer says and copies it back, and the
    /// title waits for the round's fence before the next rewrite (the legal
    /// rewrite; an unsynchronised one is the console's own race and has no
    /// equality test). With the pipe every round reads back byte for byte
    /// what it reads without it, and never a later round's texels.
    ///
    /// Also the regression test of `VICTORY_TEX_BY_WRITE`'s count and skip
    /// (12-01: with them on, every round read round 0's texels, a writer
    /// never learned; both off by default again): whoever turns them on
    /// again makes this pass with them.
    #[test]
    #[cfg_attr(
        not(feature = "diagnostics"),
        ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
    )]
    fn gpu_a_texture_rewritten_after_the_fence_reads_the_same_in_two_stages() {
        let Some(off) = texture_rounds() else {
            return;
        };
        let mut on = None;
        with_pipe(|| on = texture_rounds());
        let on = on.expect("the rounds with the pipe");
        eprintln!(
            "queue2_tests: late {} relay {}: texture rounds read {off:x?}",
            late(),
            relay()
        );
        assert_eq!(on, off, "the rounds read other texels with the pipe");
        assert_eq!(off[0], texels(0), "the first upload");
        for (k, &v) in off.iter().enumerate() {
            assert!(
                (0..=k).any(|j| v == texels(j)),
                "round {k} read {v:#x}, no round's up to it"
            );
        }
        assert!(
            off.iter()
                .enumerate()
                .any(|(k, &v)| k > 0 && v == texels(k)),
            "no later round read its own texels"
        );
    }

    /// Every texel of round `k`'s texture.
    fn texels(k: usize) -> u32 {
        0x1122_3300 + k as u32
    }

    /// [`gpu_a_texture_rewritten_after_the_fence_reads_the_same_in_two_stages`]'s
    /// rounds on a fresh title texture (kept: its address is not handed
    /// out again to the next pass): what each round read back (`None`: not
    /// the software adapter).
    fn texture_rounds() -> Option<Vec<u32>> {
        const SIDE: usize = 64;
        const ROUNDS: usize = 8;
        let host = host()?;
        // Never on a real card.
        // SAFETY: a plain query.
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        if !software {
            queue2_child("the host device is not the software adapter");
            return None;
        }
        let texture = crate::resource::test_texture(SIDE as u64, SIDE as u32);
        let (memory, desc) = crate::resource::texture_memory(texture).expect("title memory");
        let size = crate::resource::texture_layout(&desc)
            .expect("a console layout")
            .planes[0]
            .layout
            .size as usize;
        let sampled = crate::resource::host_resource(texture)
            .expect("a host texture")
            .clone();
        let mut read = Vec::new();
        for k in 0..ROUNDS {
            let words = memory.cast_mut().cast::<u32>();
            for i in 0..size / 4 {
                // SAFETY: inside the texture's memory.
                unsafe { words.add(i).write_volatile(texels(k)) };
            }
            let list = host.new_list().expect("a host list");
            crate::texture::upload(&list, texture, &sampled);
            crate::list::ensure_state(&list, texture, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
            let (back, rows) =
                crate::capture::read_back(&host.device, &list.list, &sampled).expect("a read-back");
            list.close();
            if late() {
                host.execute_own(&list);
            } else {
                host.execute(&[&list]);
            }
            // The title waits for the round's fence before it rewrites.
            settle_now(WHY_SYNC);
            let mut got = Vec::with_capacity(SIDE * SIDE);
            let mut mapped = std::ptr::null_mut();
            // SAFETY: the copy has completed; SIDE rows of SIDE texels at
            // the footprint's pitch.
            unsafe {
                back.Map(0, None, Some(&mut mapped)).expect("mapped");
                let at = mapped.cast::<u8>().add(rows.Offset as usize);
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        got.push(
                            at.add(y * rows.Footprint.RowPitch as usize + x * 4)
                                .cast::<u32>()
                                .read_unaligned(),
                        );
                    }
                }
                back.Unmap(0, None);
            }
            assert!(
                got.iter().all(|&t| t == got[0]),
                "round {k}: the texture read back is not one value"
            );
            read.push(got[0]);
            drop(list);
        }
        Some(read)
    }

    /// Runs `f` with the pipe on, B let go and drained after.
    fn with_pipe(f: impl FnOnce()) {
        pipe::FORCE.store(true, Ordering::Relaxed);
        f();
        pipe::hold(false);
        pipe::drain();
        settle_now(WHY_SYNC);
        pipe::FORCE.store(false, Ordering::Relaxed);
    }

    /// The same with the title buffer off a 64 KiB line and its copy made
    /// from the line below (`Shadow::bias`, `VICTORY_C4_UNALIGNED`): every
    /// offset of the card paths (sends, hashes, compares, fetches, merges)
    /// goes through the bias, and title memory comes out the same.
    #[test]
    #[cfg_attr(
        not(feature = "diagnostics"),
        ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
    )]
    fn gpu_a_copy_with_a_bias_takes_the_same_round_trip() {
        crate::shadow::UNALIGNED_FORCE.with(|f| f.set(true));
        round_trip(0x3100);
        crate::shadow::UNALIGNED_FORCE.with(|f| f.set(false));
    }

    /// The round trip of title memory from `bias` bytes past a 64 KiB line.
    fn round_trip(bias: usize) {
        round_trip_as(bias, false);
    }

    /// [`round_trip`]; with `rewrite`, every round reads the same dword,
    /// which the title rewrites after waiting for the last round's fence.
    fn round_trip_as(bias: usize, rewrite: bool) {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(host) = host() else {
            return;
        };
        // Never on a real card.
        // SAFETY: a plain query.
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        if !software {
            queue2_child("the host device is not the software adapter");
            return;
        }
        const PIECE: usize = 64 << 10;
        const LEN: usize = 4 << 20;
        const ROUNDS: usize = 12;
        // "Title memory": write-watched, as the title's is; the buffer
        // `bias` bytes in.
        // SAFETY: a plain allocation of our own.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN + PIECE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!base.is_null());
        // SAFETY: inside the allocation.
        let title = unsafe { base.add(bias) };
        let dword = |at: usize| unsafe { title.add(at).cast::<u32>() };
        for i in 0..LEN / 4 {
            // SAFETY: inside the allocation.
            unsafe { dword(i * 4).write_volatile(0x5A00_0000 | i as u32) };
        }
        crate::shadow::register(0x51_5151 + bias, title as u64, LEN as u64);
        let shadow = crate::shadow::find(title as u64, LEN as u64).expect("a host copy");
        assert_eq!(
            shadow.res(0),
            if shadow.carded() { bias as u64 } else { 0 },
            "the copy's bias"
        );
        if !shadow.carded() {
            queue2_child("the copy is not in the card's memory");
            return;
        }
        let code = compile(ADD, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("the test's shader");
        // SAFETY: the shader's own root signature; plain creation.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = host
                .device
                .CreateRootSignature(0, &code)
                .expect("a root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        };
        // Round k: the title writes a dword in piece 1+k; a submission's
        // shader adds k to it and stores the sum in piece 30+k, a range
        // declared as shader-written. Nothing is waited for between the
        // rounds where submissions are sent ahead.
        let from = |k: usize| {
            if rewrite {
                PIECE + 64
            } else {
                (1 + k) * PIECE + 4 * k + 64
            }
        };
        let to = |k: usize| (30 + k) * PIECE + 8 * k + 128;
        let titles = |k: usize| 0x0100_0000 + 0x1000 * k as u32 + 7;
        let mut lists = Vec::new();
        for k in 0..ROUNDS {
            // SAFETY: inside the allocation.
            unsafe { dword(from(k)).write_volatile(titles(k)) };
            let list = host.new_list().expect("a host list");
            shadow.refresh(&list, title as u64, LEN as u64);
            shadow.gpu_writes(
                &list,
                (title as usize + (30 + k) * PIECE) as u64,
                PIECE as u64,
            );
            // SAFETY: an open list; the copy's buffer, with unordered
            // access; the shader's own root signature.
            unsafe {
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                let constants = [to(k) as u32, from(k) as u32, k as u32, 30_000];
                list.list
                    .SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                list.list
                    .SetComputeRootUnorderedAccessView(1, shadow.gpu(title as u64));
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            if late() {
                host.execute_own(&list);
            } else {
                host.execute(&[&list]);
            }
            lists.push(list);
            if rewrite {
                // The title waits for this round's fence before it writes
                // the dword again.
                settle_now(WHY_SYNC);
            }
        }
        settle_now(WHY_SYNC);
        for k in 0..ROUNDS {
            // SAFETY: inside the allocation.
            let (sum, kept) =
                unsafe { (dword(to(k)).read_volatile(), dword(from(k)).read_volatile()) };
            let last = if rewrite { ROUNDS - 1 } else { k };
            assert_eq!(
                kept,
                titles(last),
                "round {k}: the title's own dword changed"
            );
            assert_eq!(
                sum,
                titles(k) + k as u32,
                "round {k}: the shader read {:#x} where the title had written {:#x}, or its write did not come back",
                sum.wrapping_sub(k as u32),
                titles(k)
            );
        }
        // Nothing else moved.
        let touched: std::collections::HashSet<usize> =
            (0..ROUNDS).flat_map(|k| [from(k), to(k)]).collect();
        let _ = rewrite;
        for i in (0..LEN / 4).filter(|i| !touched.contains(&(i * 4))) {
            // SAFETY: inside the allocation.
            let got = unsafe { dword(i * 4).read_volatile() };
            assert_eq!(
                got,
                0x5A00_0000 | i as u32,
                "dword {i} of title memory changed"
            );
        }
        // The queues the switches name did the work.
        if let Some(second) = crate::queue2::second() {
            let (down, up) = (
                second.down.stats.jobs.load(Ordering::Relaxed),
                second.up.stats.jobs.load(Ordering::Relaxed),
            );
            // (Sends that found no landing buffer went the old way.)
            let no_room = second.landing[1].load(Ordering::Relaxed);
            eprintln!(
                "queue2_tests: VICTORY_QUEUE2={} late {} relay {}: {down} fetches and {up} sends through the copy queues ({no_room} more found no landing buffer), the direct queue told to wait {} times",
                crate::queue2::bits(),
                late(),
                relay(),
                second.held[0].load(Ordering::Relaxed)
            );
            assert_eq!(down > 0, second.fetches(), "fetches through the copy queue");
            assert_eq!(
                up + no_room > 0,
                second.uploads(),
                "sends through the copy queue"
            );
            assert_eq!(
                up,
                second.held[0].load(Ordering::Relaxed),
                "the direct queue waits for every send"
            );
        } else {
            eprintln!(
                "queue2_tests: the direct queue alone (late {}, relay {})",
                late(),
                relay()
            );
        }
        drop(lists);
    }

    /// `memory[to] = first` at once; then `spin` steps, each a store to
    /// `memory[to + 4]`; then `memory[to + 4] = 0` and `memory[to] = last`.
    /// Whatever `spin` is, the bytes it leaves are the same.
    const TWICE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), UAV(u0)"
cbuffer What : register(b0) { uint to; uint first; uint last; uint spin; };
RWByteAddressBuffer memory : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    memory.Store(to, first);
    [loop]
    for (uint i = 0u; i < spin; i++) {
        memory.Store(to + 4u, i);
    }
    memory.Store(to + 4u, 0u);
    memory.Store(to, last);
}
"#;

    /// The hole a fetch on the copy queue had (`VICTORY_QUEUE2` bit 1 with
    /// the relay): flight A writes a piece; flight B, sent behind it,
    /// writes the same piece through a half-way value and leaves it as A
    /// left it. A is landed while B is half way: the fetch, beside B on
    /// the copy queue, brings B's half-way bytes into title memory. B's
    /// compare finds the piece as A's compare left it and flags nothing,
    /// so B's landing fetched nothing and title memory kept the half-way
    /// bytes. With the fix B's landing fetches the piece all the same
    /// (`BESIDE`).
    ///
    /// `VICTORY_D3D12_WARP=1 VICTORY_CARD_BUFFERS_MIN_MB=1 VICTORY_QUEUE2=1
    ///  VICTORY_RELAY=1 cargo test -p victory-gpu --features diagnostics
    ///  fetched_again -- --nocapture` (alone: it lands its two flights
    /// itself; `VICTORY_QUEUE2_REFETCH=0` shows the fault). Without
    /// `VICTORY_QUEUE2` the fetch goes to the relay's own copy queue
    /// (`crate::copy_queue`), which had the same hole.
    #[test]
    #[cfg_attr(
        not(feature = "diagnostics"),
        ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
    )]
    fn gpu_a_piece_fetched_while_a_later_flight_writes_it_is_fetched_again() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(host) = host() else {
            return;
        };
        // Never on a real card.
        // SAFETY: a plain query.
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        if !software {
            queue2_child("the host device is not the software adapter");
            return;
        }
        // Either copy queue: the fork's (`VICTORY_QUEUE2` bit 1) or the
        // relay's own (`crate::copy_queue`, on by default without it).
        if !relay()
            || !(crate::queue2::second().is_some_and(|s| s.fetches()) || crate::copy_queue::on())
        {
            queue2_child("fetches do not go to a copy queue beside the relay");
            return;
        }
        const PIECE: usize = 64 << 10;
        const LEN: usize = 4 << 20;
        // SAFETY: a plain allocation of our own.
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!title.is_null());
        let dword = |at: usize| unsafe { title.add(at).cast::<u32>() };
        for i in 0..LEN / 4 {
            // SAFETY: inside the allocation.
            unsafe { dword(i * 4).write_volatile(0x5A00_0000 | i as u32) };
        }
        crate::shadow::register(0x52_5252, title as u64, LEN as u64);
        let shadow = crate::shadow::find(title as u64, LEN as u64).expect("a host copy");
        if !shadow.carded() {
            queue2_child("the copy is not in the card's memory");
            return;
        }
        let code = compile(
            TWICE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("the test's shader");
        // SAFETY: the shader's own root signature; plain creation.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = host
                .device
                .CreateRootSignature(0, &code)
                .expect("a root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        };
        // A list whose shader writes the dword at 256 of `piece`, declared.
        let record = |piece: usize, first: u32, last: u32, spin: u32| {
            let list = host.new_list().expect("a host list");
            shadow.refresh(&list, title as u64, LEN as u64);
            shadow.gpu_writes(&list, (title as usize + piece * PIECE) as u64, PIECE as u64);
            // SAFETY: an open list; the copy's buffer, with unordered
            // access; the shader's own root signature.
            unsafe {
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                let constants = [(piece * PIECE + 256) as u32, first, last, spin];
                list.list
                    .SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                list.list
                    .SetComputeRootUnorderedAccessView(1, shadow.buffer.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            list
        };
        // SAFETY: a plain query.
        let completed = || unsafe { host.fence.GetCompletedValue() };
        let wait_for = |value: u64| {
            while completed() < value {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        // How many steps keep the card busy for some seconds: timed on
        // another piece, waited for.
        const TRIAL: u32 = 1 << 20;
        let trial = record(40, 1, 2, TRIAL);
        let timing = std::time::Instant::now();
        host.execute(&[&trial]);
        let took = timing.elapsed().as_secs_f64().max(1e-4);
        let spin = (f64::from(TRIAL) * 3.0 / took).clamp(f64::from(TRIAL), 2.0e9) as u32;
        // SAFETY: inside the allocation.
        assert_eq!(
            unsafe { dword(40 * PIECE + 256).read_volatile() },
            2,
            "the trial's write did not come back"
        );
        const AT: usize = 20 * PIECE + 256;
        const HALF_WAY: u32 = 0xDEAD_0001;
        const LEFT: u32 = 0x600D_0002;
        // Flight A, and the card has run it.
        let a = record(20, HALF_WAY, LEFT, 16);
        let (submitted, mut sent_a) = host.submit(&[&a], true).expect("flight A sent ahead");
        let fence_a = *submitted;
        drop(submitted);
        wait_for(fence_a);
        // Flight B: the same piece, through the half-way value, for seconds.
        let b = record(20, HALF_WAY, LEFT, spin);
        let (submitted, mut sent_b) = host.submit(&[&b], true).expect("flight B sent ahead");
        let fence_b = *submitted;
        drop(submitted);
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(
            completed() < fence_b,
            "flight B had run after 0.3 s ({spin} steps; the trial's {TRIAL} took {took:.3} s): nothing to show"
        );
        // A lands, as `Host::relay_land` lands it, while B is half way.
        let mut fetch = None;
        {
            let plan = sent_a
                .card
                .as_ref()
                .expect("flight A has a plan for the card's copies");
            host.relay_card_back(
                &[(sent_a.number, plan)],
                &mut fetch,
                fence_a,
                sent_a.number,
                sent_a.queue_order,
            );
        }
        for (copy, ranges) in &sent_a.back {
            copy.copy_back_done(ranges);
        }
        // SAFETY: inside the allocation.
        let seen = unsafe { dword(AT).read_volatile() };
        let b_ran = completed() >= fence_b;
        eprintln!(
            "queue2_tests: after A's landing title memory holds {seen:#x} (half way {HALF_WAY:#x}, left {LEFT:#x}); B had run: {b_ran}; {spin} steps"
        );
        assert_eq!(
            seen, HALF_WAY,
            "the fetch for A did not come down beside B (it waited for B, or B had not begun): this machine cannot show the fault"
        );
        // B has run; it left the piece as A left it, so its compare flags
        // nothing. Its landing must bring the piece down all the same.
        wait_for(fence_b);
        {
            let plan = sent_b
                .card
                .as_ref()
                .expect("flight B has a plan for the card's copies");
            host.relay_card_back(
                &[(sent_b.number, plan)],
                &mut fetch,
                fence_b,
                sent_b.number,
                sent_b.queue_order,
            );
        }
        for (copy, ranges) in &sent_b.back {
            copy.copy_back_done(ranges);
        }
        // SAFETY: inside the allocation.
        let (left, beside) = unsafe { (dword(AT).read_volatile(), dword(AT + 4).read_volatile()) };
        assert_eq!(
            left, LEFT,
            "title memory kept flight B's half-way bytes: B's compare found the piece as A left it and B's landing fetched nothing"
        );
        assert_eq!(beside, 0, "the dword beside it holds a half-way count");
        for sent in [&mut sent_a, &mut sent_b] {
            if let Some(plan) = sent.card.take() {
                host.card_done(plan);
            }
        }
        drop((a, b, trial));
    }
}

/// Title buffer copies recorded behind a dispatch in the same submission
/// (upstream #2810), end to end on the software adapter only
/// (`VICTORY_D3D12_WARP=1` in a diagnostics build), with the switches under
/// test in the environment.
mod copy_order {
    use super::*;

    /// `memory[to] = memory[from] + add`.
    const ADD: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), UAV(u0)"
cbuffer What : register(b0) { uint to; uint from; uint add; };
RWByteAddressBuffer memory : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    memory.Store(to, memory.Load(from) + add);
}
"#;

    /// The case the hold leaves (pinned, with what the console would see):
    /// a dispatch, a title copy of what it wrote, and a second dispatch in
    /// the same submission that reads the copy. On the console the second
    /// reads the copy's bytes (V + 5, so it writes V + 6). Here the copy
    /// lands after the copy-back, but the second dispatch's refresh was
    /// taken at submission, before it: with the hold it reads what was
    /// there before the copy, without it the copy of the first's old bytes.
    /// Only a submission cut after the copy would give the console's.
    #[test]
    #[cfg_attr(
        not(feature = "diagnostics"),
        ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
    )]
    fn gpu_a_dispatch_behind_a_held_copy_reads_what_was_there_before() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(host) = host() else {
            return;
        };
        // SAFETY: a plain query.
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        if !software {
            crate::test_child::run_in_child(
                "copy_order",
                &["copy_order::gpu_"],
                &[("VICTORY_D3D12_WARP", "1")],
                "the host device is not the software adapter",
            );
            return;
        }
        const PIECE: usize = 64 << 10;
        const LEN: usize = 16 * PIECE;
        // SAFETY: a plain allocation of our own.
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!title.is_null());
        let at = |o: usize| title as usize + o;
        // SAFETY: inside the allocation.
        let dword = |o: usize| unsafe { title.add(o).cast::<u32>() };
        let (from, to, mid, out) = (PIECE + 64, 4 * PIECE + 128, 8 * PIECE + 32, 12 * PIECE + 16);
        const V: u32 = 0x0100_0007;
        const OLD_TO: u32 = 0x5A5A_5A5A;
        const OLD_MID: u32 = 0x3C3C_3C3C;
        // SAFETY: inside the allocation.
        unsafe {
            dword(from).write_volatile(V);
            dword(to).write_volatile(OLD_TO);
            dword(mid).write_volatile(OLD_MID);
        }
        crate::shadow::register(0xC0_0C0D, title as u64, LEN as u64);
        let shadow = crate::shadow::find(title as u64, LEN as u64).expect("a host copy");
        let code = compile(ADD, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("the test's shader");
        // SAFETY: the shader's own root signature; plain creation.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = host
                .device
                .CreateRootSignature(0, &code)
                .expect("a root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        };
        let list = host.new_list().expect("a host list");
        let dispatch = |to: usize, from: usize, add: u32| {
            // SAFETY: an open list; the copy's buffer, with unordered
            // access; the shader's own root signature.
            unsafe {
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                let constants = [to as u32, from as u32, add];
                list.list
                    .SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
                list.list
                    .SetComputeRootUnorderedAccessView(1, shadow.buffer.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
            }
        };
        shadow.refresh(&list, title as u64, LEN as u64);
        shadow.gpu_writes(&list, at(4 * PIECE) as u64, PIECE as u64);
        dispatch(to, from, 5);
        list.defer_copy(at(mid) as *mut u8, at(to) as *const u8, 4);
        // The second dispatch reads `mid` and writes `out`.
        shadow.refresh(&list, at(8 * PIECE) as u64, PIECE as u64);
        shadow.gpu_writes(&list, at(12 * PIECE) as u64, PIECE as u64);
        dispatch(out, mid, 1);
        list.close();
        if late() {
            host.execute_own(&list);
        } else {
            host.execute(&[&list]);
        }
        settle_now(WHY_SYNC);
        // SAFETY: inside the allocation.
        let got = |o: usize| unsafe { dword(o).read_volatile() };
        let hold = copy_hold();
        eprintln!(
            "copy_order: hold {hold}: mid {:#x}, out {:#x} (the console's: mid {:#x}, out {:#x})",
            got(mid),
            got(out),
            V + 5,
            V + 6
        );
        if hold == 0 {
            assert_eq!(
                got(mid),
                OLD_TO,
                "the copy took the first dispatch's old bytes"
            );
            assert_eq!(got(out), OLD_TO + 1);
        } else {
            assert_eq!(got(mid), V + 5, "the held copy took what the shader wrote");
            assert_eq!(
                got(out),
                OLD_MID + 1,
                "the second dispatch read mid from before the copy"
            );
        }
        drop(list);
        crate::shadow::unregister(0xC0_0C0D, title as u64);
        drop(shadow);
        // SAFETY: ours, released once.
        unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) };
    }

    /// What a submission holds: title copies touching what its shaders
    /// write so far, and copies behind a held one that touch it (their
    /// order kept); nothing before the first write, nothing apart. Fills
    /// only with `VICTORY_COPY_HOLD=2` (their upload memory is read by the
    /// submission itself: run 217).
    #[test]
    fn copies_touching_shader_writes_are_held_in_order() {
        let fills = match copy_hold() {
            0 => {
                eprintln!("copy_order: nothing held with VICTORY_COPY_HOLD=0; skipped");
                return;
            }
            mode => mode == 2,
        };
        let mut batch = Batch::default();
        // Before any shader write: done at once.
        assert!(!batch.hold(0x9000, 0x1000, 16, true));
        batch.gpu_write(0x1000, 0x100);
        batch.gpu_write(0x1080, 0x100);
        assert_eq!(batch.gpu_writes, [(0x1000, 0x1180)]);
        // Reads a write; writes over one; a fill reading one.
        assert!(batch.hold(0x9000, 0x1170, 16, true));
        assert!(batch.hold(0x10f0, 0x5000, 4, true));
        assert_eq!(batch.hold(0xA000, 0x1000, 8, false), fills);
        // Apart: at once. A fill's destination is not title memory.
        assert!(!batch.hold(0x6000, 0x5100, 4, true));
        assert!(!batch.hold(0x1000, 0x7000, 4, false));
        // Behind a held copy: reads its destination, writes its source.
        assert!(batch.hold(0xB000, 0x9008, 4, true));
        assert!(batch.hold(0x5000, 0x6000, 4, true));
        let mut held = vec![(0x9000, 0x1170, 16, true), (0x10f0, 0x5000, 4, true)];
        if fills {
            held.push((0xA000, 0x1000, 8, false));
        }
        held.extend([(0xB000, 0x9008, 4, true), (0x5000, 0x6000, 4, true)]);
        assert_eq!(batch.held, held);
    }

    /// A copy recorded after a dispatch reads what the dispatch wrote, and
    /// one over what it wrote lands after it: both run once the shaders'
    /// writes are back in title memory. A copy touching nothing the
    /// shaders write is done at once.
    #[test]
    #[cfg_attr(
        not(feature = "diagnostics"),
        ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
    )]
    fn gpu_a_copy_past_a_gpu_write_sees_what_it_wrote() {
        if copy_hold() == 0 {
            eprintln!("copy_order: nothing held with VICTORY_COPY_HOLD=0; skipped");
            return;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(host) = host() else {
            return;
        };
        // SAFETY: a plain query.
        let software = host
            .adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        if !software {
            crate::test_child::run_in_child(
                "copy_order",
                &["copy_order::gpu_"],
                &[("VICTORY_D3D12_WARP", "1")],
                "the host device is not the software adapter",
            );
            return;
        }
        const PIECE: usize = 64 << 10;
        const LEN: usize = 16 * PIECE;
        // SAFETY: a plain allocation of our own.
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!title.is_null());
        let at = |o: usize| title as usize + o;
        // SAFETY: inside the allocation.
        let dword = |o: usize| unsafe { title.add(o).cast::<u32>() };
        // The shader reads `from` and writes `to` (in a piece declared as
        // written); `other` is the title's own.
        let (from, to, other) = (PIECE + 64, 4 * PIECE + 128, 9 * PIECE + 16);
        // Where the copies go: `to` read, a plain copy.
        let (read, plain) = (8 * PIECE + 32, 10 * PIECE + 48);
        const V: u32 = 0x0100_0007;
        const W: u32 = 0x0200_0009;
        const OLD: u32 = 0x5A5A_5A5A;
        // SAFETY: inside the allocation.
        unsafe {
            dword(from).write_volatile(V);
            dword(to).write_volatile(OLD);
            dword(other).write_volatile(W);
        }
        crate::shadow::register(0xC0_0C0C, title as u64, LEN as u64);
        let shadow = crate::shadow::find(title as u64, LEN as u64).expect("a host copy");
        let code = compile(ADD, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("the test's shader");
        // SAFETY: the shader's own root signature; plain creation.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = host
                .device
                .CreateRootSignature(0, &code)
                .expect("a root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        };
        let list = host.new_list().expect("a host list");
        shadow.refresh(&list, title as u64, LEN as u64);
        shadow.gpu_writes(&list, at(4 * PIECE) as u64, PIECE as u64);
        // SAFETY: an open list; the copy's buffer, with unordered access;
        // the shader's own root signature.
        unsafe {
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            let constants = [to as u32, from as u32, 5];
            list.list
                .SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
            list.list
                .SetComputeRootUnorderedAccessView(1, shadow.buffer.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
        }
        // In this order: `to` is read, then written over; a copy apart.
        list.defer_copy(at(read) as *mut u8, at(to) as *const u8, 4);
        list.defer_copy(at(to) as *mut u8, at(other) as *const u8, 4);
        list.defer_copy(at(plain) as *mut u8, at(other) as *const u8, 4);
        list.close();
        if late() {
            host.execute_own(&list);
        } else {
            host.execute(&[&list]);
        }
        settle_now(WHY_SYNC);
        // SAFETY: inside the allocation.
        let got = |o: usize| unsafe { dword(o).read_volatile() };
        eprintln!(
            "copy_order: late {} relay {}: read {:#x}, to {:#x}, plain {:#x}",
            late(),
            relay(),
            got(read),
            got(to),
            got(plain)
        );
        assert_eq!(got(read), V + 5, "the copy reads what the shader wrote");
        assert_eq!(got(to), W, "a copy over the shader's write lands after it");
        assert_eq!(got(plain), W, "a copy apart from the writes");
        assert_eq!(got(from), V, "the shader's source");
        drop(list);
        crate::shadow::unregister(0xC0_0C0C, title as u64);
        drop(shadow);
        // SAFETY: ours, released once.
        unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) };
    }
}

/// R1 (`crate::shadow`'s `VICTORY_R1`) end to end on the software adapter:
/// a copy the title-VA table holds is refreshed by writes straight to the
/// card. Leaving R1, the card still gets what the title wrote, even where
/// the copy's old CPU side happens to equal it again. Declared shader
/// writes take the copy out of R1 for good, and they still come back.
///
/// `VICTORY_CARD_BUFFERS_MIN_MB=1 VICTORY_C4_TABLE=1 VICTORY_C4_READ=1
///  cargo test -p victory-gpu --features diagnostics r1_tests --
///  --nocapture --test-threads=1` (on the real card: behind wait-quiet).
#[cfg(feature = "diagnostics")]
mod r1_tests {
    use super::*;
    use crate::c4table::TILE;

    /// What a child running one of these tests gets (`crate::test_child`)
    /// when its own process lacks it.
    const R1_ENV: [(&str, &str); 3] = [
        ("VICTORY_CARD_BUFFERS_MIN_MB", "1"),
        ("VICTORY_C4_TABLE", "1"),
        ("VICTORY_C4_READ", "1"),
    ];

    /// `out[slot] = src[at]`.
    const READ: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer What : register(b0) { uint at; uint slot; };
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { dst.Store(slot * 4u, src.Load(at)); }
"#;

    /// `memory[to] = memory[from] + add`.
    const ADD: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), UAV(u0)"
cbuffer What : register(b0) { uint to; uint from; uint add; };
RWByteAddressBuffer memory : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { memory.Store(to, memory.Load(from) + add); }
"#;

    fn pipeline(host: &Host, source: &str) -> (ID3D12RootSignature, ID3D12PipelineState) {
        let code = compile(
            source,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("the test's shader");
        // SAFETY: the shader's own root signature; plain creation.
        unsafe {
            let root: ID3D12RootSignature = host
                .device
                .CreateRootSignature(0, &code)
                .expect("a root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        }
    }

    #[test]
    fn gpu_r1_pushes_writes_and_leaves_cleanly() {
        r1_round(0);
    }

    /// The same for a title buffer off a 64 KiB line whose copy is made
    /// from the line below (`Shadow::bias`, `VICTORY_C4_UNALIGNED`): on the
    /// real card its tiles are the title's, so it is in the table, and R1's
    /// pushes, the reads through the table and the shaders' writes coming
    /// back all go through the bias.
    #[test]
    fn gpu_r1_a_copy_with_a_bias_is_in_the_table_and_round_trips() {
        crate::shadow::UNALIGNED_FORCE.with(|f| f.set(true));
        r1_round(0x3100);
        crate::shadow::UNALIGNED_FORCE.with(|f| f.set(false));
    }

    fn r1_round(bias: usize) {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(host) = host() else {
            return;
        };
        // (The real card or the software adapter: the table needs a 2^37
        // reserved buffer, which the software adapter may turn down; then
        // the copy is not in the table and this says so.)
        const LEN: usize = 4 << 20;
        let piece = TILE as usize;
        // "Title memory", write-watched, under the table's 2^37; the
        // buffer `bias` bytes in.
        let base = (0..64u64)
            .map(|k| (1u64 << 34) + (5 << 30) + k * (1 << 30))
            .find_map(|at| {
                // SAFETY: a fresh allocation of ours where the range is free.
                let p = unsafe {
                    VirtualAlloc(
                        at as *const _,
                        LEN + piece,
                        MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                        PAGE_READWRITE,
                    )
                };
                (!p.is_null()).then_some(p as *mut u8)
            })
            .expect("title memory under 2^37");
        // SAFETY: inside the allocation.
        let title = unsafe { base.add(bias) };
        let dword = |at: usize| unsafe { title.add(at).cast::<u32>() };
        for i in 0..LEN / 4 {
            // SAFETY: inside the allocation.
            unsafe { dword(i * 4).write_volatile(0x5A00_0000 | i as u32) };
        }
        crate::shadow::register(0x52_3131 + bias, title as u64, LEN as u64);
        let shadow = crate::shadow::find(title as u64, LEN as u64).expect("a host copy");
        if !shadow.carded() {
            crate::test_child::run_self_in_child(&R1_ENV, "the copy is not in the card's memory");
            return;
        }
        assert_eq!(shadow.res(0), bias as u64, "the copy's bias");
        let read = pipeline(&host, READ);
        let add = pipeline(&host, ADD);
        let out =
            crate::card_compare_tests::Gpu::buffer_on(&host.device, D3D12_HEAP_TYPE_DEFAULT, 4096);
        let back =
            crate::card_compare_tests::Gpu::buffer_on(&host.device, D3D12_HEAP_TYPE_READBACK, 4096);
        let mut lists = Vec::new();
        // One submission: the copy refreshed whole, then `out[slot]` read
        // from the copy at title offset `at`.
        let round = |at: usize, slot: u32, lists: &mut Vec<HostList>| {
            let list = host.new_list().expect("a host list");
            shadow.refresh(&list, title as u64, LEN as u64);
            let va = shadow.gpu(title as u64 + at as u64);
            // SAFETY: an open list; the copy and the output live.
            unsafe {
                list.list.SetComputeRootSignature(&read.0);
                list.list.SetPipelineState(&read.1);
                let c = [0u32, slot];
                list.list
                    .SetComputeRoot32BitConstants(0, 2, c.as_ptr().cast(), 0);
                list.list.SetComputeRootShaderResourceView(1, va);
                list.list
                    .SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            lists.push(list);
            settle_now(WHY_SYNC);
        };
        let results = |lists: &mut Vec<HostList>| -> Vec<u32> {
            let list = host.new_list().expect("a host list");
            // SAFETY: an open list; both buffers live.
            unsafe { list.list.CopyBufferRegion(&back, 0, &out, 0, 4096) };
            list.close();
            host.execute(&[&list]);
            lists.push(list);
            settle_now(WHY_SYNC);
            let mut m = std::ptr::null_mut();
            // SAFETY: the read-back's mapping.
            unsafe {
                back.Map(0, None, Some(&mut m)).unwrap();
                let v = std::slice::from_raw_parts(m.cast::<u32>(), 16).to_vec();
                back.Unmap(0, None);
                v
            }
        };
        let at = |k: usize| (1 + k) * piece + 4 * k + 64;
        // 0. The old way first: the CPU side takes the first bytes.
        crate::shadow::R1_FORCE.store(2, Ordering::Relaxed);
        round(at(0), 0, &mut lists);
        assert_eq!(shadow.r1_state(), 0);
        let v0 = 0x5A00_0000 | (at(0) / 4) as u32;
        // 1. R1: title writes go straight to the card.
        crate::shadow::R1_FORCE.store(1, Ordering::Relaxed);
        let staged = crate::c4push::STAGED_EVER.load(Ordering::Relaxed);
        // SAFETY: inside the allocation.
        unsafe { dword(at(0)).write_volatile(0x0D1F_F001) };
        round(at(0), 1, &mut lists);
        eprintln!(
            "r1_tests: copy at {:#x}+{LEN:#x}, {}; table tiles held: {:?}",
            title as usize,
            shadow.placement(),
            crate::c4read::owned_tiles()
        );
        if crate::c4read::owned_tiles().is_empty() {
            crate::test_child::run_self_in_child(&R1_ENV, "the copy is not in the title-VA table");
            crate::shadow::R1_FORCE.store(0, Ordering::Relaxed);
            return;
        }
        assert!(
            crate::c4read::table_covers(title as u64, LEN as u64).is_some(),
            "the copy is in the table (bias {bias:#x})"
        );
        assert_eq!(
            shadow.r1_state(),
            1,
            "the copy went into R1 (is it in the table?)"
        );
        assert!(
            crate::c4push::STAGED_EVER.load(Ordering::Relaxed) > staged,
            "R1 staged bytes"
        );
        assert!(
            crate::shadow::R1_DRAIN[0].load(Ordering::Relaxed) > 0,
            "R1 refreshed by marks (slice 2)"
        );
        // SAFETY: inside the allocation.
        unsafe { dword(at(1)).write_volatile(0x0D1F_F002) };
        round(at(1), 2, &mut lists);
        // 2. Leaving R1: the title puts back what the old CPU side holds.
        crate::shadow::R1_FORCE.store(2, Ordering::Relaxed);
        // SAFETY: inside the allocation.
        unsafe { dword(at(0)).write_volatile(v0) };
        round(at(0), 3, &mut lists);
        assert_eq!(shadow.r1_state(), 0, "the copy left R1");
        // SAFETY: inside the allocation.
        unsafe { dword(at(2)).write_volatile(0x0D1F_F003) };
        round(at(2), 4, &mut lists);
        let got = results(&mut lists);
        assert_eq!(got[0], v0, "the old way read the first bytes");
        assert_eq!(got[1], 0x0D1F_F001, "R1 sent the title's write");
        assert_eq!(got[2], 0x0D1F_F002, "R1 sent the next");
        assert_eq!(
            got[3], v0,
            "after leaving R1, the card has what the title put back (the old CPU side held the same bytes)"
        );
        assert_eq!(got[4], 0x0D1F_F003, "the old way after R1");
        // 3. R1 again, then shaders declared to write: out of R1 for good,
        // and what they write comes back.
        crate::shadow::R1_FORCE.store(1, Ordering::Relaxed);
        // SAFETY: inside the allocation.
        unsafe { dword(at(3)).write_volatile(0x0D1F_F004) };
        round(at(3), 5, &mut lists);
        assert_eq!(shadow.r1_state(), 1);
        let (from, to) = (at(3), 30 * piece + 128);
        let list = host.new_list().expect("a host list");
        shadow.refresh(&list, title as u64, LEN as u64);
        shadow.gpu_writes(&list, (title as usize + 30 * piece) as u64, piece as u64);
        assert_eq!(shadow.r1_state(), 2, "declared writes: never R1");
        // SAFETY: an open list; the copy's buffer, with unordered access.
        unsafe {
            list.list.SetComputeRootSignature(&add.0);
            list.list.SetPipelineState(&add.1);
            let c = [to as u32, from as u32, 5u32];
            list.list
                .SetComputeRoot32BitConstants(0, 3, c.as_ptr().cast(), 0);
            list.list
                .SetComputeRootUnorderedAccessView(1, shadow.gpu(title as u64));
            list.list.Dispatch(1, 1, 1);
        }
        list.close();
        host.execute(&[&list]);
        lists.push(list);
        settle_now(WHY_SYNC);
        // SAFETY: inside the allocation.
        let sum = unsafe { dword(to).read_volatile() };
        assert_eq!(sum, 0x0D1F_F004 + 5, "the shader's write came back");
        // Nothing else in title memory moved.
        let touched = [at(0), at(1), at(2), at(3), to];
        for i in (0..LEN / 4).filter(|i| !touched.contains(&(i * 4))) {
            // SAFETY: inside the allocation.
            let got = unsafe { dword(i * 4).read_volatile() };
            assert_eq!(
                got,
                0x5A00_0000 | i as u32,
                "dword {i} of title memory changed"
            );
        }
        crate::shadow::R1_FORCE.store(0, Ordering::Relaxed);
        drop(lists);
        crate::shadow::unregister(0x52_3131 + bias, title as u64);
        drop(shadow);
        // SAFETY: ours, released once.
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }
}
