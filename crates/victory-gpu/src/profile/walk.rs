//! A copied stack walked by the unwind data of its functions.
//!
//! Runs on the copy only: the thread it came from may already be running
//! again.

use super::*;

impl Sampler {
    /// Suspends the thread, reads its registers into `self.context` and
    /// copies its stack from the stack pointer up into `self.copy`, and
    /// resumes it; the bytes copied, or `None` if it could not be looked
    /// at (it ended).
    ///
    /// While the thread stands still it may hold any lock of the process
    /// (the heap's, the loader's, the unwinder's tables'): nothing here
    /// between the suspension and the resumption takes one or allocates.
    /// The stack is read by the kernel (`ReadProcessMemory`), which fails
    /// where a plain read would fault (a thread that is ending).
    pub(super) fn capture(&mut self, at: usize) -> Option<(usize, u64)> {
        let thread = &self.threads[at];
        let (handle, low, high) = (thread.handle, thread.low, thread.high);
        let context = &mut self.context.0;
        context.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
        let limit = match thread.want {
            0 => self.config.stack,
            want => want.min(self.config.stack),
        };
        let began = Instant::now();
        // SAFETY: a thread of this process that is not this one; the
        // context is aligned and ours; the copy has `limit + 16` bytes.
        let (read, offset, got) = unsafe {
            if SuspendThread(handle) == u32::MAX {
                return None;
            }
            let read = GetThreadContext(handle, context) != 0;
            let (mut offset, mut got) = (0, 0);
            if read {
                let rsp = context.Rsp as usize;
                let want = if rsp >= low && rsp < high {
                    (high - rsp).min(limit)
                } else {
                    limit.min(FOREIGN)
                };
                // The copy keeps the stack's alignment: unwinding loads
                // saved vector registers with aligned moves.
                offset = rsp & 15;
                ReadProcessMemory(
                    GetCurrentProcess(),
                    rsp as *const c_void,
                    self.copy.add(offset).cast(),
                    want,
                    &mut got,
                );
                got = got.min(want);
            }
            ResumeThread(handle);
            (read, offset, got)
        };
        let held = began.elapsed().as_nanos() as u64;
        self.held += 1;
        self.held_ns += held;
        self.held_longest = self.held_longest.max(held);
        self.held_by[held_class(held).0] += 1;
        if !read {
            return None;
        }
        // What an earlier, longer copy left behind it.
        let end = offset + got;
        if end < self.dirty {
            // SAFETY: inside the copy.
            unsafe { self.copy.add(end).write_bytes(0, self.dirty - end) };
        }
        self.dirty = end;
        Some((got, held))
    }

    /// Walks the stack copied by [`Sampler::capture`] (`got` bytes from
    /// the stack pointer in `self.context`) into `self.frames`, from the
    /// innermost: the count, whether the thread's first frame was
    /// reached, and the bytes of the copy the frames took.
    ///
    /// The thread runs again, so the walk reads the copy: the stack
    /// pointer and every saved register that points into the copied part
    /// of the stack are moved into the copy before each step (frame
    /// pointers are such registers), and a step is taken only if all it
    /// can read lies in the copy or the zeroes after it ([`frame_fits`]).
    pub(super) fn walk(&mut self, at: usize, got: usize) -> (usize, bool, usize) {
        let (low, high) = (self.threads[at].low, self.threads[at].high);
        let depth = self.config.depth.min(MAX_DEPTH);
        let context = &mut self.context.0;
        let lo = context.Rsp as usize;
        let start = self.copy as usize + (lo & 15);
        let end = start + got;
        let limit = self.copy as usize + self.room;
        let top = if lo >= low && lo < high {
            high
        } else {
            lo + got
        };
        let mut clipped = false;
        self.frames[0] = context.Rip;
        let mut frames = 1;
        let (mut blind, mut last) = (0, 0);
        while frames < depth {
            // Into the copy: what points into the stack as it was.
            for register in [
                &mut context.Rsp,
                &mut context.Rbx,
                &mut context.Rbp,
                &mut context.Rsi,
                &mut context.Rdi,
                &mut context.R12,
                &mut context.R13,
                &mut context.R14,
                &mut context.R15,
            ] {
                let value = *register as usize;
                if value >= lo && value < top {
                    if value - lo < got {
                        *register = (start + (value - lo)) as u64;
                    } else {
                        // Above what was copied: reads there find zeroes.
                        *register = end as u64;
                        clipped = true;
                    }
                }
            }
            let rsp = context.Rsp as usize;
            // Out of the copy, or not upwards: the walk ends.
            if rsp < start || rsp + 8 > end || rsp <= last {
                break;
            }
            last = rsp;
            let mut image = 0;
            // SAFETY: looks up the unwind data covering `Rip`, if any.
            let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
            if entry.is_null() {
                // Code without unwind data is a leaf function (the
                // system's call stubs are): its return address is at
                // `rsp`. Twice in a row it is no stack of calls.
                blind += 1;
                if blind > 2 {
                    break;
                }
                // SAFETY: `rsp..rsp + 8` is inside the copy.
                context.Rip = unsafe { (rsp as *const u64).read_unaligned() };
                context.Rsp += 8;
            } else {
                blind = 0;
                // SAFETY: `entry` is `image`'s, as just looked up.
                if !unsafe { frame_fits(image, entry.cast(), context, start, end, limit) } {
                    break;
                }
                let (mut data, mut frame) = (null_mut(), 0);
                // SAFETY: `entry` belongs to `image`; the context is our
                // aligned copy, and what the step reads is in our copy of
                // the stack (checked above).
                unsafe {
                    RtlVirtualUnwind(
                        UNW_FLAG_NHANDLER,
                        image,
                        context.Rip,
                        entry,
                        context,
                        &mut data,
                        &mut frame,
                        null_mut(),
                    )
                };
            }
            if context.Rip == 0 {
                // The first frame's caller: none. (Zeroes read above a
                // clipped copy look the same.)
                return (frames, !clipped, last + 8 - start);
            }
            self.frames[frames] = context.Rip - 1;
            frames += 1;
        }
        (frames, false, (last + 8).saturating_sub(start))
    }

    /// Follows the thread `id` as `role`; `handle`, if not null, is open
    /// with [`ACCESS`] and becomes ours.
    pub(super) fn follow(&mut self, id: u32, role: Role, handle: HANDLE, name: Option<String>) {
        if let Some(thread) = self.threads.iter_mut().find(|t| t.alive && t.id == id) {
            // Seen doing more than it was followed for.
            if (role as usize) < thread.role as usize {
                thread.role = role;
            }
            thread.round = self.round;
            if !handle.is_null() {
                // SAFETY: ours, as the caller says.
                unsafe { CloseHandle(handle) };
            }
            return;
        }
        let handle = if handle.is_null() {
            // SAFETY: opens a thread of this process by its id.
            unsafe { OpenThread(ACCESS, 0, id) }
        } else {
            handle
        };
        if handle.is_null() {
            return;
        }
        if self.threads.iter().filter(|t| t.alive).count() >= self.config.most {
            // SAFETY: opened above or given to us.
            unsafe { CloseHandle(handle) };
            return;
        }
        let (low, high) = stack_of(handle);
        let mut cycles = 0;
        // SAFETY: a thread handle of ours and a valid out pointer.
        unsafe { QueryThreadCycleTime(handle, &mut cycles) };
        self.threads.push(Thread {
            id,
            handle,
            name: name.unwrap_or_else(|| thread_name(handle)),
            start: start_of(handle),
            role,
            low,
            high,
            cycles,
            last: None,
            stood: false,
            every: 1,
            turn: 1,
            owed: 0,
            cost: 0.0,
            want: 0,
            tree: Tree::new(),
            pending: Vec::new(),
            alive: true,
            round: self.round,
            looks: 0,
            reused: 0,
            missed: 0,
            cut: 0,
        });
    }
}

/// Whether unwinding one frame of the function `entry` of the image at
/// `image` from `context` reads only our copy of a stack (`start..end`)
/// and the zeroes after it (to `limit`): the stack pointer, and the frame
/// pointer if the function has set one up, must lie in the copy, and what
/// the function's unwind codes take off the stack must fit in the zeroes.
///
/// `RtlVirtualUnwind` trusts the registers it is given. Ours come from a
/// thread stopped anywhere, and a return address may be none (code
/// without unwind data in the middle of a stack): a frame pointer that
/// points nowhere would be read through.
///
/// # Safety
/// `entry` is the function table entry of `image` for `context.Rip`.
unsafe fn frame_fits(
    image: u64,
    entry: *const [u32; 3],
    context: &CONTEXT,
    start: usize,
    end: usize,
    limit: usize,
) -> bool {
    // SAFETY: the caller's entry, and the unwind data it names in its
    // loaded image: a header of four bytes, `count` two-byte codes, and
    // after them (made even) the entry of the function this one is a
    // part of, if the header says so.
    unsafe {
        let [begin, finish, mut data] = entry.read_unaligned();
        let at = context
            .Rip
            .wrapping_sub(image)
            .wrapping_sub(u64::from(begin));
        // The frame register the function itself names (its first part).
        let mut pointer = 0;
        // Bytes above the frame's base that unwinding may read: the
        // return address, a machine frame's tail.
        let mut reach = 64usize;
        // Bases other than the stack pointer: frame pointers set up.
        let mut bases = [0usize; 4];
        let mut based = 0;
        for part in 0..8 {
            if data & 1 != 0 {
                return false;
            }
            let info = (image + u64::from(data)) as *const u8;
            let [version, _prolog, count, frame] = info.cast::<[u8; 4]>().read();
            if !matches!(version & 7, 1 | 2) {
                return false;
            }
            let chained = version >> 3 & 4 != 0;
            if part == 0 {
                pointer = frame & 15;
            }
            let codes = info.add(4);
            let count = usize::from(count);
            let slot = |i: usize| codes.add(2 * i).cast::<u16>().read_unaligned();
            let mut i = 0;
            let (mut found, mut set) = (false, false);
            while i < count {
                let [offset, op] = codes.add(2 * i).cast::<[u8; 2]>().read();
                let (op, op_info) = (op & 15, usize::from(op >> 4));
                i += match op {
                    // A register pushed.
                    0 => {
                        reach += 8;
                        1
                    }
                    // A large allocation: its size in the next one or two slots.
                    1 if op_info == 0 => {
                        reach += usize::from(slot(i + 1)) * 8;
                        2
                    }
                    1 => {
                        reach += usize::from(slot(i + 1)) | usize::from(slot(i + 2)) << 16;
                        3
                    }
                    // A small allocation.
                    2 => {
                        reach += op_info * 8 + 8;
                        1
                    }
                    // The frame pointer set: done already if the thread is
                    // past that instruction, or in a later part of the function.
                    3 => {
                        found = true;
                        set = part > 0 || chained || at >= u64::from(offset);
                        1
                    }
                    // Registers saved in the frame (near, far), an epilogue
                    // note and a spare code, vector registers saved.
                    4 | 8 => 2,
                    5 | 9 => 3,
                    6 => 1,
                    7 => 2,
                    // A machine frame.
                    10 => {
                        reach += 48;
                        1
                    }
                    _ => return false,
                };
            }
            if frame & 15 != 0 && (set || !found || part > 0 || chained) {
                let register = gpr(context, frame & 15) as usize;
                let back = usize::from(frame >> 4) * 16;
                if register < start + back || register > end || based == bases.len() {
                    return false;
                }
                bases[based] = register - back;
                based += 1;
            }
            if !chained {
                let rsp = context.Rsp as usize;
                let code = image + u64::from(finish) - context.Rip;
                return rsp >= start
                    && rsp < end
                    && reach <= SLACK
                    && rsp + reach <= limit
                    && bases[..based].iter().all(|base| base + reach <= limit)
                    && epilogue_fits(context, code as usize, pointer, start, end);
            }
            let parent = codes
                .add(2 * ((count + 1) & !1))
                .cast::<[u32; 3]>()
                .read_unaligned();
            data = parent[2];
        }
        false
    }
}

/// Whether the instructions at `context.Rip` (`code` bytes of them are the
/// function's), if the unwinder takes them for the end of a function,
/// leave the stack pointer inside our copy of a stack (`start..end`).
/// `pointer` is the function's frame register (0: none).
///
/// Where a thread stands at a function's last instructions, the
/// unwinder does not use the unwind codes: it runs those instructions
/// itself, an `add rsp, n` or a `lea rsp, [frame register + n]`, then the
/// `pop`s, then the return. An address that is no instruction's start can
/// read as a `pop rsp`, or as an `add` of any number: this reads the
/// bytes as the unwinder does and refuses what would take the stack
/// pointer out of the copy. It takes a little more for a function's end
/// than the unwinder does (any jump after the `pop`s, wherever it goes).
///
/// # Safety
/// `code` bytes at `context.Rip` are readable.
pub(super) unsafe fn epilogue_fits(
    context: &CONTEXT,
    code: usize,
    pointer: u8,
    start: usize,
    end: usize,
) -> bool {
    let rip = context.Rip as *const u8;
    // The unwinder reads on past the function entry's end: a function cut
    // in parts has its last `ret` in the next part (RPCRT4's
    // `NdrpValidateCorrelatedValue`: the entry ends at the `ret` itself, and
    // a stop in the middle of its `pop r12` reads as `pop rsp; pop rdi; pop
    // rbx; ret`). So the bytes are read as far as `Rip`'s own page, which is
    // there as `Rip`'s code is; one needed past both the entry and that page
    // is not known, and the frame is refused.
    let page = 4096 - (context.Rip as usize & 4095);
    let unknown = std::cell::Cell::new(false);
    let byte = |i: usize| {
        if i < code || i < page {
            // SAFETY: inside the `code` bytes the caller says are readable,
            // or in the page of `Rip`'s own code.
            unsafe { rip.add(i).read() }
        } else {
            unknown.set(true);
            0xcc
        }
    };
    let number = |i: usize| i32::from_le_bytes([byte(i), byte(i + 1), byte(i + 2), byte(i + 3)]);
    let moved = |from: u64, by: i32| (from as usize).wrapping_add(by as isize as usize);
    let mut rsp = context.Rsp as usize;
    let mut at = 0;
    if byte(0) == 0x48 && byte(1) == 0x83 && byte(2) == 0xc4 {
        // add rsp, n (a byte).
        rsp = moved(context.Rsp, i32::from(byte(3) as i8));
        at = 4;
    } else if byte(0) == 0x48 && byte(1) == 0x81 && byte(2) == 0xc4 {
        // add rsp, n.
        rsp = moved(context.Rsp, number(3));
        at = 7;
    } else if byte(0) & 0xfe == 0x48 && byte(1) == 0x8d {
        // lea rsp, [register + n]: taken only from the frame register.
        let register = (byte(0) & 1) << 3 | byte(2) & 7;
        let (near, far) = (byte(2) & 0xf8 == 0x60, byte(2) & 0xf8 == 0xa0);
        if register != 0 && register == pointer && (near || far) {
            let by = if near {
                i32::from(byte(3) as i8)
            } else {
                number(3)
            };
            rsp = moved(gpr(context, register), by);
            at = if near { 4 } else { 7 };
        }
    }
    // The `pop`s.
    let (mut pops, mut pops_rsp) = (0, false);
    loop {
        let (op, rex) = (byte(at), byte(at) & 0xf0 == 0x40);
        let register = if rex { byte(at + 1) } else { op };
        if register & 0xf8 != 0x58 || pops == 64 {
            break;
        }
        pops_rsp |= register & 7 == 4 && !(rex && op & 1 != 0);
        at += if rex { 2 } else { 1 };
        pops += 1;
    }
    // A return or a jump: only then are the instructions before it run.
    let leaves = matches!(byte(at), 0xc3 | 0xc2 | 0xeb | 0xe9)
        || byte(at) == 0xf3 && byte(at + 1) == 0xc3
        || byte(at) == 0xff && byte(at + 1) == 0x25
        || byte(at) & 0xf0 == 0x40 && byte(at + 1) == 0xff && byte(at + 2) & 0x38 == 0x20;
    if unknown.get() {
        return false;
    }
    !leaves || (!pops_rsp && pops < 64 && rsp >= start && rsp + 8 * (pops + 1) <= end)
}
