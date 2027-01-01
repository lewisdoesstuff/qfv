//! Live auto-switching button prompts (KB/M key caps ↔ Xbox ↔ PlayStation
//! on the very next frame!).
//!
//! Serves a combined 3-style Scaleform icon movie (built dynamically in
//! memory from the user's own movie — zero game bytes stored in the repo) and
//! detours `scaleform.gfx.Extensions.getEdgeAAMode(null)` so the movie's
//! injected `mx.core:SpriteAsset` sync handler switches visible child sprites
//! on the very next frame whenever the player switches input devices.
//!
//! Escape hatch: `VICTORY_LIVE_PROMPTS=0` disables the live hook and falls
//! back to the existing static `VICTORY_PROMPTS` movie-read patcher
//! ([`super::prompts`]).
//!
//! Clean public getters/setters for future F1/launcher integration:
//! - [`enabled()`], [`installed()`], [`live_style_index()`]
//! - `victory_core::pad::{active_device, active_pad_family, prompt_mode,
//!   set_prompt_mode, set_prompt_mode_str, active_prompt_style}`
//!
//! Ported from `proneon/Vertex` (`engine/crates/larp-game/src/prompts/hook.rs`,
//! GPL-3.0-or-later) and "mythical - larp" (GPL-3.0-or-later).

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use victory_core::pad::{PromptMode, PromptStyle, Situation, active_prompt_style, set_prompt_mode};
use victory_game::live_prompts::SITUATIONS;

#[cfg(windows)]
mod font;

/// Expected BLAKE3 of the retail 1.0.2.1 executable.
pub const BUILD_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
/// Pointer slot through which Scaleform resolves movie addresses.
pub const MOVIE_ADDRESS_BUILDER_PTR: usize = 0x62f_3388;
/// C-string assign helper for UI runtime strings.
pub const STRING_ASSIGN: usize = 0x0eb_ba60;
/// `scaleform.gfx.Extensions.getEdgeAAMode`.
pub const EDGE_AA_MODE: usize = 0x4d4_7700;
/// Exact 6-byte prologue of `EDGE_AA_MODE`: `push rsi; push rdi; sub rsp, 0x48`.
pub const EDGE_AA_ENTRY: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48];
/// The two functions that release a script value before overwriting it.
pub const VALUE_RELEASE: [usize; 2] = [0x528_2af0, 0x1a1_bbd0];

static LIVE: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static SITUATION: AtomicU8 = AtomicU8::new(0);
/// 0 = unset (env/default), 1 = force off, 2 = force on.
static ENABLED_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Parses `VICTORY_LIVE_PROMPTS` (default `true`; `0`/`off`/`false` disables).
#[must_use]
pub fn parse_enabled_env(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// Evaluates `VICTORY_LIVE_PROMPTS` together with `LARP_PROMPTS=xbox` (set by
/// pre-map input mods such as `native_input.dll`).
#[must_use]
pub fn parse_enabled_with_larp(
    victory_live_prompts: Option<&str>,
    larp_prompts: Option<&str>,
) -> bool {
    if let Some(v) = victory_live_prompts
        && !v.trim().is_empty()
    {
        return parse_enabled_env(Some(v));
    }
    if larp_prompts.is_some_and(|v| v.trim().eq_ignore_ascii_case("xbox")) {
        return false;
    }
    true
}

/// Live override for the Scaleform live-prompt hook (for mod coexistence /
/// launcher integration).
pub fn set_enabled_override(on: Option<bool>) {
    ENABLED_OVERRIDE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether live prompt switching is enabled by `VICTORY_LIVE_PROMPTS` (default ON),
/// respecting [`set_enabled_override`] and `LARP_PROMPTS=xbox`.
#[must_use]
pub fn enabled() -> bool {
    match ENABLED_OVERRIDE.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_enabled_with_larp(
            std::env::var("VICTORY_LIVE_PROMPTS").ok().as_deref(),
            std::env::var("LARP_PROMPTS").ok().as_deref(),
        )
    })
}

/// Whether the Scaleform live-prompt hook is currently installed and active.
#[must_use]
pub fn installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

/// Whether the `getEdgeAAMode(null)` detour is active.
#[must_use]
pub fn live_active() -> bool {
    LIVE.load(Ordering::Acquire)
}

/// Sets the current gameplay [`Situation`] for context-sensitive key-cap prompts.
pub fn set_situation(situation: Situation) {
    let idx = SITUATIONS.iter().position(|s| *s == situation).unwrap_or(0) as u8;
    SITUATION.store(idx, Ordering::Relaxed);
}

/// Returns the current gameplay [`Situation`].
#[must_use]
pub fn current_situation() -> Situation {
    let idx = usize::from(SITUATION.load(Ordering::Relaxed));
    SITUATIONS.get(idx).copied().unwrap_or(Situation::Foot)
}

/// Child sprite index for the combined movie:
/// 0 = Xbox, 1 = PlayStation, `2 + situation_index` = KB/M key caps.
#[must_use]
pub fn style_index_for(style: PromptStyle, situation: Situation) -> u32 {
    match style {
        PromptStyle::Xbox => 0,
        PromptStyle::PlayStation => 1,
        PromptStyle::KeyCaps => {
            2 + SITUATIONS.iter().position(|s| *s == situation).unwrap_or(0) as u32
        }
    }
}

/// Active child sprite index answered to `Extensions.getEdgeAAMode(null)`.
#[must_use]
pub fn live_style_index() -> u32 {
    style_index_for(active_prompt_style(), current_situation())
}

/// Syncs `victory_core::pad::prompt_mode()` with `VICTORY_PROMPTS` on startup.
pub fn sync_prompt_mode_from_env() {
    if let Ok(val) = std::env::var("VICTORY_PROMPTS")
        && let Some(mode) = PromptMode::parse(&val)
    {
        set_prompt_mode(mode);
    }
}

#[cfg(windows)]
mod hook {
    use std::cell::OnceCell;
    use std::ffi::{CString, c_char, c_void};
    use std::mem::offset_of;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

    use victory_formats::gfx;
    use victory_game::live_prompts::{
        bound_keys_version, combined, is_icon_movie, key_caps, playstation_sheet,
    };

    use super::font::Fonts;
    use super::*;

    const TEXT_BUFFER_BYTES: usize = 512;
    const LARGEST_MOVIE_BYTES: usize = 256 << 10;
    const MOST_DRAWN: usize = 32;
    const MOST_STORED: usize = 64;
    const STRING_FLAG_MASK: usize = 3;
    const STRING_TEXT_OFFSET_BYTES: usize = 12;
    const COMBINED_BIT: u64 = 1 << 62;
    const XBOX_FINGERPRINT: u64 = u64::MAX - 1;
    const PLAYSTATION_FINGERPRINT: u64 = u64::MAX;

    #[repr(transparent)]
    #[derive(Clone, Copy, Debug)]
    struct UiString(usize);

    #[repr(C)]
    struct Location {
        kind: u32,
        name: UiString,
    }

    const _: () = assert!(offset_of!(Location, kind) == 0 && offset_of!(Location, name) == 8);

    #[repr(C)]
    struct ScriptValue {
        flags: u32,
        _pad: [u32; 3],
        payload: u64,
    }

    const _: () = assert!(offset_of!(ScriptValue, payload) == 0x10);

    type BuildAddress = unsafe extern "system" fn(*mut c_void, *mut UiString, *const Location);
    type AssignString = unsafe extern "system" fn(*mut UiString, *const c_char);
    type EdgeAaMode = unsafe extern "system" fn(
        *const c_void,
        *mut c_void,
        *const c_void,
        *mut ScriptValue,
        u32,
        *const ScriptValue,
    );
    type ValueRelease = unsafe extern "system" fn(*mut ScriptValue);

    struct Title {
        build_address: BuildAddress,
        assign_string: AssignString,
    }

    static TITLE: OnceLock<Title> = OnceLock::new();
    static ORIGINAL_EDGE_AA: AtomicUsize = AtomicUsize::new(0);
    static VALUE_RELEASE_FNS: OnceLock<[ValueRelease; 2]> = OnceLock::new();
    static LIVE_SEEN: AtomicBool = AtomicBool::new(false);
    static SERVED_MODE: AtomicU8 = AtomicU8::new(0);

    struct Drawn {
        original_index: usize,
        fingerprint: u64,
        redrawn: &'static [u8],
    }

    struct Stored {
        tag: String,
        address: usize,
        len: usize,
        original_index: usize,
    }

    struct Kept {
        originals: Vec<Box<[u8]>>,
        drawn: Vec<Drawn>,
        stored: Vec<Stored>,
    }

    static KEPT: Mutex<Kept> = Mutex::new(Kept {
        originals: Vec::new(),
        drawn: Vec::new(),
        stored: Vec::new(),
    });

    fn kept() -> MutexGuard<'static, Kept> {
        KEPT.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[derive(Debug, PartialEq, Eq)]
    struct InMemory<'a> {
        address: usize,
        len: usize,
        tag: &'a str,
    }

    impl<'a> InMemory<'a> {
        fn parse(text: &'a str) -> Option<Self> {
            let (fields, tag) = text.strip_prefix("memory:$")?.split_once(':')?;
            let mut fields = fields.split(',');
            let address = usize::from_str_radix(fields.next()?, 16).ok()?;
            let len: usize = fields.next()?.parse().ok()?;
            (address != 0 && (gfx::HEADER_BYTES..=LARGEST_MOVIE_BYTES).contains(&len))
                .then_some(Self { address, len, tag })
        }
    }

    struct UiText {
        bytes: [u8; TEXT_BUFFER_BYTES],
        len: usize,
    }

    impl UiText {
        fn as_str(&self) -> &str {
            self.bytes
                .get(..self.len)
                .and_then(|text| std::str::from_utf8(text).ok())
                .unwrap_or_default()
        }

        unsafe fn read(string: UiString) -> Option<Self> {
            let block = string.0 & !STRING_FLAG_MASK;
            if block == 0 {
                return None;
            }
            let from = block.checked_add(STRING_TEXT_OFFSET_BYTES)? as *const u8;
            let mut text = Self {
                bytes: [0; TEXT_BUFFER_BYTES],
                len: 0,
            };
            for at in 0..TEXT_BUFFER_BYTES {
                // SAFETY: caller guarantees live NUL-terminated UI string.
                let byte = unsafe { from.add(at).read() };
                if byte == 0 {
                    text.len = at;
                    let valid = std::str::from_utf8(text.bytes.get(..at)?).is_ok();
                    return (valid && at > 0).then_some(text);
                }
                *text.bytes.get_mut(at)? = byte;
            }
            None
        }
    }

    unsafe fn copy_of(memory: &InMemory) -> Option<Box<[u8]>> {
        let from = memory.address as *const u8;
        // SAFETY: `InMemory` guarantees at least `gfx::HEADER_BYTES` bytes.
        let header = unsafe { from.cast::<[u8; gfx::HEADER_BYTES]>().read_unaligned() };
        if !gfx::names_movie(&header, memory.len) {
            return None;
        }
        let mut copy = Vec::with_capacity(memory.len);
        // SAFETY: title buffer is readable for the duration of this call.
        unsafe {
            from.copy_to_nonoverlapping(copy.as_mut_ptr(), memory.len);
            copy.set_len(memory.len);
        }
        Some(copy.into_boxed_slice())
    }

    fn original_xbox(original_index: usize) -> Option<&'static [u8]> {
        let mut kept = kept();
        if let Some(hit) = kept
            .drawn
            .iter()
            .find(|d| d.original_index == original_index && d.fingerprint == XBOX_FINGERPRINT)
        {
            return Some(hit.redrawn);
        }
        let copy = kept.originals.get(original_index)?.clone();
        let pinned: &'static [u8] = Box::leak(copy);
        kept.drawn.push(Drawn {
            original_index,
            fingerprint: XBOX_FINGERPRINT,
            redrawn: pinned,
        });
        Some(pinned)
    }

    fn redrawn_playstation(original_index: usize) -> Option<&'static [u8]> {
        let original_bytes: Box<[u8]> = {
            let kept = kept();
            if let Some(hit) = kept.drawn.iter().find(|d| {
                d.original_index == original_index && d.fingerprint == PLAYSTATION_FINGERPRINT
            }) {
                return Some(hit.redrawn);
            }
            kept.originals.get(original_index)?.clone()
        };
        let fonts = OnceCell::new();
        let glyph = |c| fonts.get_or_init(Fonts::open).glyph(c);
        let drawn = playstation_sheet(&original_bytes, &glyph).ok()?;
        let mut kept = kept();
        if let Some(hit) = kept.drawn.iter().find(|d| {
            d.original_index == original_index && d.fingerprint == PLAYSTATION_FINGERPRINT
        }) {
            return Some(hit.redrawn);
        }
        let redrawn: &'static [u8] = Box::leak(drawn.into_boxed_slice());
        kept.drawn.push(Drawn {
            original_index,
            fingerprint: PLAYSTATION_FINGERPRINT,
            redrawn,
        });
        Some(redrawn)
    }

    fn redrawn_keys(original_index: usize, version: u64) -> Option<&'static [u8]> {
        let original_bytes: Box<[u8]> = {
            let kept = kept();
            if let Some(hit) = kept
                .drawn
                .iter()
                .find(|d| d.original_index == original_index && d.fingerprint == version)
            {
                return Some(hit.redrawn);
            }
            if kept.drawn.len() >= MOST_DRAWN {
                return None;
            }
            kept.originals.get(original_index)?.clone()
        };
        let fonts = OnceCell::new();
        let glyph = |c| fonts.get_or_init(Fonts::open).glyph(c);
        let drawn = key_caps(&original_bytes, &glyph).ok()?;
        let mut kept = kept();
        if let Some(hit) = kept
            .drawn
            .iter()
            .find(|d| d.original_index == original_index && d.fingerprint == version)
        {
            return Some(hit.redrawn);
        }
        let redrawn: &'static [u8] = Box::leak(drawn.into_boxed_slice());
        kept.drawn.push(Drawn {
            original_index,
            fingerprint: version,
            redrawn,
        });
        Some(redrawn)
    }

    fn redrawn_combined(original_index: usize, version: u64) -> Option<&'static [u8]> {
        let fingerprint = version | COMBINED_BIT;
        let original_bytes: Box<[u8]> = {
            let kept = kept();
            if let Some(hit) = kept
                .drawn
                .iter()
                .find(|d| d.original_index == original_index && d.fingerprint == fingerprint)
            {
                return Some(hit.redrawn);
            }
            if kept.drawn.len() >= MOST_DRAWN {
                return None;
            }
            kept.originals.get(original_index)?.clone()
        };
        let fonts = OnceCell::new();
        let glyph = |c| fonts.get_or_init(Fonts::open).glyph(c);
        match combined(&original_bytes, &glyph) {
            Ok(drawn) => {
                let mut kept = kept();
                if let Some(hit) = kept
                    .drawn
                    .iter()
                    .find(|d| d.original_index == original_index && d.fingerprint == fingerprint)
                {
                    return Some(hit.redrawn);
                }
                let redrawn: &'static [u8] = Box::leak(drawn.into_boxed_slice());
                kept.drawn.push(Drawn {
                    original_index,
                    fingerprint,
                    redrawn,
                });
                drop(kept);
                tracing::info!(
                    bytes = redrawn.len(),
                    version,
                    "live_prompts: combined 3-style icon movie built (Xbox / PlayStation / KB+M)"
                );
                Some(redrawn)
            }
            Err(refusal) => {
                tracing::warn!(
                    ?refusal,
                    "live_prompts: combined movie refused, falling back to per-style sheet"
                );
                None
            }
        }
    }

    unsafe fn keep(memory: &InMemory) {
        // SAFETY: forwarded from caller.
        let Some(copy) = (unsafe { copy_of(memory) }) else {
            kept().stored.retain(|s| s.tag != memory.tag);
            return;
        };
        if !is_icon_movie(&copy) {
            kept().stored.retain(|s| s.tag != memory.tag);
            return;
        }
        let original_index = {
            let mut kept = kept();
            let idx = if let Some(pos) = kept.originals.iter().position(|o| *o == copy) {
                pos
            } else {
                if kept.originals.len() >= MOST_DRAWN {
                    return;
                }
                let idx = kept.originals.len();
                kept.originals.push(copy);
                idx
            };
            kept.stored.retain(|s| s.tag != memory.tag);
            if kept.stored.len() >= MOST_STORED {
                kept.stored.remove(0);
            }
            kept.stored.push(Stored {
                tag: memory.tag.to_owned(),
                address: memory.address,
                len: memory.len,
                original_index: idx,
            });
            idx
        };
        if LIVE.load(Ordering::Acquire)
            && redrawn_combined(original_index, bound_keys_version()).is_some()
        {
            return;
        }
        let _ = redrawn_keys(original_index, bound_keys_version());
        let _ = redrawn_playstation(original_index);
    }

    fn stored_index(memory: &InMemory) -> Option<usize> {
        kept()
            .stored
            .iter()
            .find(|s| s.tag == memory.tag && s.address == memory.address && s.len == memory.len)
            .map(|s| s.original_index)
    }

    fn serve(title: &Title, out: *mut UiString, name: UiString, memory: &InMemory) {
        let Some(original_index) = stored_index(memory) else {
            return;
        };
        let version = bound_keys_version();
        if LIVE.load(Ordering::Acquire)
            && let Some(movie) = redrawn_combined(original_index, version)
            // SAFETY: live UI string owned by caller.
            && let Some(text) = unsafe { UiText::read(name) }.and_then(|n| {
                CString::new(format!(
                    "memory:${:016X},{},0:qfv:live:{version:016x}:{}",
                    movie.as_ptr().addr(),
                    movie.len(),
                    n.as_str()
                ))
                .ok()
            })
        {
            // SAFETY: title's own string-assign helper writing into `out`.
            unsafe { (title.assign_string)(out, text.as_ptr()) };
            return;
        }
        let style = active_prompt_style();
        let (movie, tag, mode_id) = match style {
            PromptStyle::KeyCaps => (redrawn_keys(original_index, version), "keys", 1u8),
            PromptStyle::Xbox => (original_xbox(original_index), "xbox", 2u8),
            PromptStyle::PlayStation => (redrawn_playstation(original_index), "ps", 3u8),
        };
        if let Some(movie) = movie
            // SAFETY: live UI string owned by caller.
            && let Some(text) = unsafe { UiText::read(name) }.and_then(|n| {
                CString::new(format!(
                    "memory:${:016X},{},0:qfv:{tag}:{version:016x}:{}",
                    movie.as_ptr().addr(),
                    movie.len(),
                    n.as_str()
                ))
                .ok()
            })
        {
            if SERVED_MODE.swap(mode_id, Ordering::Relaxed) != mode_id {
                tracing::info!(?style, "live_prompts: switched prompt icon sheet");
            }
            // SAFETY: title's own string-assign helper writing into `out`.
            unsafe { (title.assign_string)(out, text.as_ptr()) };
        }
    }

    unsafe extern "system" fn movie_address(
        manager: *mut c_void,
        out: *mut UiString,
        location: *const Location,
    ) {
        let Some(title) = TITLE.get() else { return };
        // SAFETY: forward verbatim to the title's original builder.
        unsafe { (title.build_address)(manager, out, location) };
        if out.is_null() || location.is_null() {
            return;
        }
        // SAFETY: live Location and output UiString from the title.
        let (kind, name, result) = unsafe { ((*location).kind, (*location).name, *out) };
        if !matches!(kind, 0 | 3) {
            return;
        }
        // SAFETY: reading UI string just written by `build_address`.
        let Some(text) = (unsafe { UiText::read(result) }) else {
            return;
        };
        let Some(memory) = InMemory::parse(text.as_str()) else {
            return;
        };
        if kind == 0 {
            // SAFETY: streaming store handed over this movie buffer for the call.
            unsafe { keep(&memory) };
        } else {
            serve(title, out, name, &memory);
        }
    }

    unsafe extern "system" fn edge_aa_mode(
        thunk: *const c_void,
        vm: *mut c_void,
        this: *const c_void,
        result: *mut ScriptValue,
        argc: u32,
        argv: *const ScriptValue,
    ) {
        // SAFETY: `argv` holds `argc` script values.
        let asked_null = argc == 1 && !argv.is_null() && {
            let value = unsafe { &*argv };
            let kind = value.flags & 0x1f;
            value.payload == 0 && (kind == 0 || kind >= 10)
        };
        if asked_null && LIVE.load(Ordering::Acquire) && !vm.is_null() && !result.is_null() {
            // SAFETY: leave pending VM exceptions alone.
            if unsafe { *(vm as *const u8).add(0xb8) } & 1 != 0 {
                return;
            }
            if !LIVE_SEEN.swap(true, Ordering::AcqRel) {
                tracing::info!("live_prompts: first live prompt style query answered");
            }
            // SAFETY: release previous script value if needed, write integer index.
            unsafe {
                let flags = (*result).flags;
                if flags & 0x1e >= 0x0a
                    && let Some(release) = VALUE_RELEASE_FNS.get()
                {
                    release[usize::from(flags & (1 << 9) != 0)](result);
                }
                (*result).flags = ((*result).flags & !0x1f) | 3;
                ((result as *mut u8).add(0x10) as *mut u32).write_unaligned(live_style_index());
            }
            return;
        }
        let original = ORIGINAL_EDGE_AA.load(Ordering::Acquire);
        if original != 0 {
            // SAFETY: detour trampoline with identical signature.
            unsafe {
                std::mem::transmute::<usize, EdgeAaMode>(original)(
                    thunk, vm, this, result, argc, argv,
                );
            }
        }
    }

    /// Installs the live 3-style prompt hook if enabled and build hash +
    /// prologue match. Safe to skip/fall back cleanly on any mismatch.
    ///
    /// # Safety
    /// `base` is the mapped image of the title and no title thread runs yet.
    pub unsafe fn install(base: usize, image_size: usize, blake3_hex: &str) -> bool {
        sync_prompt_mode_from_env();
        if !enabled() {
            tracing::info!(
                "live_prompts: disabled (VICTORY_LIVE_PROMPTS=0 or mod override), skipping hook"
            );
            return false;
        }
        if !blake3_hex.eq_ignore_ascii_case(BUILD_BLAKE3) {
            tracing::warn!(
                build = blake3_hex,
                "live_prompts: unknown build hash, falling back to static prompts"
            );
            return false;
        }
        let slot = base + MOVIE_ADDRESS_BUILDER_PTR;
        let assign_addr = base + STRING_ASSIGN;
        let edge_addr = base + EDGE_AA_MODE;
        let rel0 = base + VALUE_RELEASE[0];
        let rel1 = base + VALUE_RELEASE[1];
        for off in [
            MOVIE_ADDRESS_BUILDER_PTR,
            STRING_ASSIGN,
            EDGE_AA_MODE,
            VALUE_RELEASE[0],
            VALUE_RELEASE[1],
        ] {
            if off + 8 > image_size {
                tracing::warn!(
                    offset = format_args!("{off:#x}"),
                    "live_prompts: offset out of image bounds"
                );
                return false;
            }
        }
        // SAFETY: caller guarantees `base` is mapped and no title thread runs yet.
        let orig_builder = unsafe { (slot as *const usize).read() };
        if orig_builder < base || orig_builder >= base + image_size {
            tracing::warn!(
                orig_builder = format_args!("{orig_builder:#x}"),
                "live_prompts: movie_address_builder pointer outside image"
            );
            return false;
        }
        // SAFETY: all addresses checked within mapped image bounds.
        let title = unsafe {
            Title {
                build_address: std::mem::transmute::<usize, BuildAddress>(orig_builder),
                assign_string: std::mem::transmute::<usize, AssignString>(assign_addr),
            }
        };
        if TITLE.set(title).is_err() {
            return false;
        }
        // SAFETY: both release addresses checked within mapped image bounds.
        let _ = VALUE_RELEASE_FNS.set(unsafe {
            [
                std::mem::transmute::<usize, ValueRelease>(rel0),
                std::mem::transmute::<usize, ValueRelease>(rel1),
            ]
        });
        // SAFETY: prologue bytes verified verbatim before patching.
        match unsafe {
            victory_loader::callhook::detour(
                edge_addr,
                &EDGE_AA_ENTRY,
                edge_aa_mode as *const () as usize,
                &ORIGINAL_EDGE_AA,
            )
        } {
            Ok(()) => {
                LIVE.store(true, Ordering::Release);
                tracing::info!("live_prompts: getEdgeAAMode detour installed (next-frame switch)");
            }
            Err(e) => {
                tracing::warn!(
                    %e,
                    "live_prompts: getEdgeAAMode prologue mismatch, live switching disabled"
                );
            }
        }
        // SAFETY: no title thread runs yet; replace the movie address builder pointer
        // (lives in read-only `.rdata`, so mark writable briefly via `write_slot`).
        let hook_fn: BuildAddress = movie_address;
        if let Err(e) = unsafe { victory_loader::callhook::write_slot(slot, hook_fn as usize) } {
            tracing::warn!(%e, "live_prompts: failed to patch movie_address_builder slot");
            return false;
        }
        INSTALLED.store(true, Ordering::Release);
        tracing::info!("live_prompts: movie_address_builder hook installed");
        true
    }
}

#[cfg(windows)]
pub use hook::install;

#[cfg(not(windows))]
pub unsafe fn install(_base: usize, _image_size: usize, _blake3_hex: &str) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_enabled_defaults_on() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("")));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("false")));
        assert!(parse_enabled_with_larp(None, None));
        assert!(!parse_enabled_with_larp(None, Some("xbox")));
        assert!(!parse_enabled_with_larp(None, Some(" Xbox ")));
        assert!(parse_enabled_with_larp(Some("1"), Some("xbox")));
        assert!(!parse_enabled_with_larp(Some("0"), None));
    }

    #[test]
    fn style_index_maps_xbox_ps_and_all_situations() {
        assert_eq!(style_index_for(PromptStyle::Xbox, Situation::Foot), 0);
        assert_eq!(style_index_for(PromptStyle::Xbox, Situation::Vehicle), 0);
        assert_eq!(
            style_index_for(PromptStyle::PlayStation, Situation::Foot),
            1
        );
        for (i, &sit) in SITUATIONS.iter().enumerate() {
            assert_eq!(style_index_for(PromptStyle::KeyCaps, sit), 2 + i as u32);
        }
    }
}
