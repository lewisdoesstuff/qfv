//! The title's output size and render scale (`VICTORY_OUTPUT`,
//! `VICTORY_RENDER_SCALE`, `VICTORY_FFX_SCALE`, `VICTORY_UPSCALER`; each off
//! without it): places
//! in the title's code changed at load, each compared byte for byte first
//! and left alone, said so, if it differs (another build of the title).
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets):
//!
//! - **Output size.** Its settings (`settings.xml` in its storage,
//!   `video/resolutionFullscreen`, 3840x2160 as a Series X wrote it; read
//!   into the live settings at +0x204/+0x208, the defaults' 1920x1080 at
//!   +0x5b37a20 overwritten) are applied by +0x22434a0: from +0x224352b it
//!   hands them to +0x2478130, the one writer of the screen size
//!   (+0xa9438cc/+0xa9438d0), and when the height changes calls +0xd8c3a0.
//!   The back buffers (+0x247ad10, by +0x501f4a0 and +0xcc2780) take that
//!   size through the copy +0x5eb24f0 makes (+0x75e6fe0). The display mode
//!   list it matches against is its own (+0x5a38910: 1280x720, 1664x936,
//!   1920x1080, 2560x1440, 3840x2160 at 60 Hz, table +0x615c0c0), not the
//!   DXGI output's, which is why `VICTORY_DISPLAY_MODE` changes nothing.
//!   Here that block becomes: write the size asked for into the settings
//!   (+0x204/+0x208), then the title's own else-path (screen size set,
//!   +0xd8c3a0 if the height changed). Everything that reads the settings
//!   after it (the device parameters +0x1e0fb30, the render size +0x7b4e10)
//!   sees the same size. The back buffers' pool (64 MB on Series X) is
//!   checked to be used up but for 2 MB (+0x247af25, an `int3`); for another
//!   size that check is jumped over.
//! - **Render scale.** The upscaler the title picks (+0x7e93f0: 6, its own,
//!   except on Series S with a flag, 7, AMD FidelityFX) gives the render
//!   size from the output size (+0x7e92f0 → the upscaler's +0x50 method):
//!   its own (+0x7e9440) multiplies by a scale at +0x90 of it, set to 2/3 at
//!   +0x28f1e78 (so 2560x1440 for 4K, 1280x720 for 1080p);
//!   `VICTORY_RENDER_SCALE` replaces that constant (Series X; run res-4 at
//!   1.0). FidelityFX's (+0x28ef680, Series S) multiplies by 1.0 on Series X,
//!   2/3 on Series S; `VICTORY_FFX_SCALE` points its two loads at a constant
//!   in its padding (as pull request #53 did). That one is not safe: at 0.5
//!   on Series S (run res-6) FidelityFX's jitter phase count came back 0 and
//!   the title divided by it (+0x28f03e8) 49 s in.
//! - **Upscaler.** `VICTORY_UPSCALER=<kind>` makes the picker return
//!   `kind` (pull request #53): 6 the title's own, 7 FidelityFX.
//! - **DLSS** (`VICTORY_DLSS=1`, [`apply_dlss`]; the three switches above
//!   are then not applied): the title renders through its FidelityFX path
//!   (renderer 7 at the picker's selection, [`SELECTION`]) with the scene at
//!   the DLSS mode's scale. FidelityFX's render size method notes the
//!   mode's FidelityFX quality mode and always takes its scaled branch; for
//!   a mode other than quality that branch loads the mode's scale from the
//!   native branch's literal (unreached then), as SandBar's byte-checked
//!   1.0.2.1 patch does (`apps/victory/src/native_1440p.rs`
//!   `prepare_upscaler`, from DexNom's `prepare_fsr_4k`). The title's own
//!   scene scale ([`OWN_SCALE`]) is set to the same, as the stock image
//!   pairs them. All four places are compared first; none is written if
//!   one differs.

/// What became of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Sizes the title has a display mode for (its own list, +0x615c0c0).
pub const MODES: [(u32, u32); 5] = [
    (1280, 720),
    (1664, 936),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
];

/// `VICTORY_OUTPUT=<w>x<h>`: one of [`MODES`], or a size of another shape
/// (21:9, 32:9, 16:10, ... [`crate::ultrawide`]). `None` if unset or neither
/// (said why).
pub fn asked_output() -> Option<(u32, u32)> {
    let spec = std::env::var("VICTORY_OUTPUT").ok()?;
    let size = parse_output(&spec).or_else(|| crate::ultrawide::parse(&spec));
    if size.is_none() {
        eprintln!(
            "VIctory: VICTORY_OUTPUT={spec}: expected one of the title's modes: 1920x1080, 2560x1440, 1280x720, 1664x936, 3840x2160, or a wide size such as 3440x1440 or 5120x1440 (even width and height, 1280..=7680 by 720..=4320; VICTORY_ULTRAWIDE=0 turns wide sizes off)"
        );
    }
    size
}

pub fn parse_output(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    MODES.contains(&size).then_some(size)
}

/// `VICTORY_RENDER_SCALE=<s>`, 0.5 to 1.0 (0.5: half the output's width and
/// height): the title's own upscaler's scale (Series X; 2/3 without it).
/// Tested at 1.0 (run res-4); below 2/3 the title's largest render size
/// (+0x94, max(2/3, scale)) stays at 2/3. `None` if unset or out of range
/// (said why).
pub fn asked_render_scale() -> Option<f32> {
    let spec = std::env::var("VICTORY_RENDER_SCALE").ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_RENDER_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

pub fn parse_render_scale(spec: &str) -> Option<f32> {
    spec.trim()
        .parse::<f32>()
        .ok()
        .filter(|s| (0.5..=1.0).contains(s))
}

/// `VICTORY_FFX_SCALE=<s>`, 0.5 to 1.0: FidelityFX's render scale (Series
/// S). Crashed at 0.5 (run res-6); see the module's notes.
pub fn asked_ffx_scale() -> Option<f32> {
    let spec = std::env::var("VICTORY_FFX_SCALE").ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_FFX_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

/// `VICTORY_UPSCALER=<kind>`: 6 (the title's own) or 7 (FidelityFX).
pub fn asked_upscaler() -> Option<u32> {
    let spec = std::env::var("VICTORY_UPSCALER").ok()?;
    let kind = parse_upscaler(&spec);
    if kind.is_none() && !upscaler_not_chosen(&spec) {
        eprintln!(
            "VIctory: VICTORY_UPSCALER={spec}: expected 6 (the title's own) or 7 (FidelityFX)"
        );
    }
    kind
}

/// `VICTORY_UPSCALER`'s value as a kind: `6` or `taau` (the title's own,
/// also `title`, `own`), `7` or `fsr` (FidelityFX, also `fidelityfx`,
/// `ffx`); anything else `None`.
pub fn parse_upscaler(spec: &str) -> Option<u32> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "6" | "taau" | "title" | "own" => Some(6),
        "7" | "fsr" | "fidelityfx" | "ffx" => Some(7),
        _ => None,
    }
}

/// Values of `VICTORY_UPSCALER` that choose no kind and are no mistake: an
/// empty value, `off` and `none` (the title's own pick stands), `dlss`
/// (DLSS is `VICTORY_DLSS=1`'s to choose, not this switch's).
pub fn upscaler_not_chosen(spec: &str) -> bool {
    matches!(
        spec.trim().to_ascii_lowercase().as_str(),
        "" | "off" | "none" | "dlss"
    )
}

/// A place to change: its offset in the image and the bytes there
/// (compared first; the replacement is at most as long).
pub struct Site {
    pub at: usize,
    pub what: &'static str,
    pub bytes: &'static [u8],
}

/// The screen size setter, its screen height, and what +0x22434a0 calls when
/// the height changed.
pub const SET_SCREEN_SIZE: usize = 0x2478130;
pub const SCREEN_HEIGHT: usize = 0xa9438d0;
pub const HEIGHT_CHANGED: usize = 0xd8c3a0;

/// +0x22434a0 from +0x224352b to +0x2243568: the settings' size handed to
/// the screen size.
pub const OUTPUT: Site = Site {
    at: 0x224352b,
    what: "settings' output size applied",
    bytes: &[
        0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, // mov ecx, [+0xa9438cc]
        0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, // mov eax, [rsi+204h]
        0x39, 0xc1, 0x75, 0x0d, // cmp ecx, eax ; jne
        0x8b, 0x96, 0x08, 0x02, 0x00, 0x00, // mov edx, [rsi+208h]
        0xe8, 0xea, 0x4b, 0x23, 0x00, 0xeb, 0x20, // call +0x2478130 ; jmp +0x2243568
        0x8b, 0xbe, 0x08, 0x02, 0x00, 0x00, // mov edi, [rsi+208h]
        0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, // mov ebp, [+0xa9438d0]
        0x89, 0xc1, 0x89, 0xfa, // mov ecx, eax ; mov edx, edi
        0xe8, 0xd3, 0x4b, 0x23, 0x00, // call +0x2478130
        0x39, 0xfd, 0x74, 0x07, 0xb1, 0x01, // cmp ebp, edi ; je ; mov cl, 1
        0xe8, 0x38, 0x8e, 0xb4, 0xfe, // call +0xd8c3a0
    ],
};

/// +0x247ad10, after the back buffers are made in their pool (64 MB on
/// Series X, 82 MB on Series S, from +0x247ad45): `int3` unless less than
/// 2 MB of the pool is left over. Sized for 3840x2160; at 1920x1080 49 MB
/// are left (run res-1 stopped here). With another output size the check
/// becomes a jump over the `int3`; the pool stays as large.
pub const POOL_CHECK: Site = Site {
    at: 0x247af25,
    what: "back buffer pool's left-over check",
    bytes: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc], // cmp rax, 1FFFFFh ; jbe +1 ; int3
};

/// What goes at [`POOL_CHECK`]: `jmp +1` in place of `jbe +1`.
pub fn pool_check_code() -> Vec<u8> {
    let mut c = POOL_CHECK.bytes[..8].to_vec();
    c[6] = 0xeb;
    c
}

/// The title's own upscaler, its method +0x28f1e70: `mov dword [rcx+90h],
/// 2/3` (the scale +0x7e9440 renders at).
pub const OWN_SCALE: Site = Site {
    at: 0x28f1e78,
    what: "the title's own upscaler's render scale",
    bytes: &[0xc7, 0x81, 0x90, 0x00, 0x00, 0x00, 0xab, 0xaa, 0x2a, 0x3f],
};

/// FidelityFX's render size method, +0x28ef680, and its padding: the scale
/// is 1.0 (+0x5fc6ed8) or, on Series S, 2/3 (+0x615d95c), loaded at +0x28
/// and +0x32.
pub const FFX_SCALE: Site = Site {
    at: 0x28ef680,
    what: "FidelityFX's render scale",
    bytes: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x44, 0x89, 0xcb, 0x4c, 0x89, 0xc6,
        0x48, 0x89, 0xd7, 0x49, 0x89, 0xce, 0xe8, 0xa6, 0x5a, 0x78, 0xfd, 0x0f, 0xb6, 0xc0, 0x41,
        0x89, 0x86, 0x90, 0x00, 0x00, 0x00, 0x84, 0xc0, 0x75, 0x0a, 0xc5, 0xfa, 0x10, 0x05, 0x28,
        0x78, 0x6d, 0x03, 0xeb, 0x08, 0xc5, 0xfa, 0x10, 0x05, 0xa2, 0xe2, 0x86, 0x03, 0xc5, 0xf2,
        0x2a, 0x54, 0x24, 0x70, 0xc5, 0xf2, 0x2a, 0xcb, 0xc5, 0xfa, 0x59, 0xc9, 0xc5, 0xfa, 0x2c,
        0xc1, 0x89, 0x07, 0xc5, 0xfa, 0x59, 0xc2, 0xc5, 0xfa, 0x2c, 0xc0, 0x89, 0x06, 0x48, 0x83,
        0xc4, 0x28, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
    ],
};

/// The upscaler picker, +0x7e93f0, to its first `ret`.
pub const PICKER: Site = Site {
    at: 0x7e93f0,
    what: "upscaler picker",
    bytes: &[
        0x48, 0x83, 0xec, 0x28, 0x80, 0x3d, 0x6d, 0xf0, 0x3a, 0x07, 0x00, 0x75, 0x09, 0x83, 0x3d,
        0x68, 0xf0, 0x3a, 0x07, 0x00, 0x74, 0x28, 0xe8, 0x35, 0xbd, 0x88, 0xff, 0x8a, 0x0d, 0x5b,
        0xf0, 0x3a, 0x07, 0x80, 0xe1, 0x40, 0x80, 0xf9, 0x01, 0xb9, 0x07, 0x00, 0x00, 0x00, 0x83,
        0xd9, 0x00, 0x84, 0xc0, 0xb8, 0x06, 0x00, 0x00, 0x00, 0x0f, 0x45, 0xc1, 0x48, 0x83, 0xc4,
        0x28, 0xc3,
    ],
};

/// The picker's choice, +0x7e9421: `mov eax, 6 ; cmovne eax, ecx` (6, or 7
/// on Series S with its flag).
pub const SELECTION: Site = Site {
    at: 0x7e9421,
    what: "renderer selection",
    bytes: &[0xb8, 0x06, 0x00, 0x00, 0x00, 0x0f, 0x45, 0xc1],
};

/// The scale FidelityFX's scaled branch loads, +0x615d95c (2/3; shared with
/// other code, so only compared, never written).
pub const UPSCALER_SCALE: Site = Site {
    at: 0x615d95c,
    what: "FidelityFX's scaled-branch scale",
    bytes: &[0xab, 0xaa, 0x2a, 0x3f],
};

/// What goes at [`SELECTION`] for DLSS: `mov eax, 7` and `nop`s.
pub const SELECTION_FFX: [u8; 8] = [0xb8, 0x07, 0x00, 0x00, 0x00, 0x90, 0x90, 0x90];

/// FidelityFX's quality modes (`FfxApiUpscaleQualityMode`) as the title
/// notes them at +0x90 of its upscaler.
pub const FFX_QUALITY: u8 = 1;

/// What goes at [`FFX_SCALE`] for DLSS at FidelityFX quality mode
/// `ffx_mode` and render scale `scale`. At +0x1a the console check's
/// result (`movzx eax, al ; mov [r14+90h], eax ; test al, al ; jne`)
/// becomes `mov eax, ffx_mode ; mov [r14+90h], eax ; jmp scaled`; for
/// another mode than quality the native branch's load (+0x28, unreached
/// now) keeps `scale` as its operand and the scaled branch's load (+0x32)
/// reads it there.
pub fn dlss_ffx_code(ffx_mode: u8, scale: f32) -> Vec<u8> {
    const SIZING: usize = 0x1a;
    const NATIVE_LOAD: usize = 0x28;
    const SCALED_LOAD: usize = 0x32;
    let mut c = FFX_SCALE.bytes.to_vec();
    c[SIZING..SIZING + 14].copy_from_slice(&[
        0xb8, ffx_mode, 0x00, 0x00, 0x00, // mov eax, mode
        0x41, 0x89, 0x86, 0x90, 0x00, 0x00, 0x00, // mov [r14+90h], eax
        0xeb, 0x0a, // jmp scaled
    ]);
    if ffx_mode != FFX_QUALITY {
        let literal = NATIVE_LOAD + 4;
        c[literal..literal + 4].copy_from_slice(&scale.to_le_bytes());
        let displacement = literal as i32 - (SCALED_LOAD as i32 + 8);
        c[SCALED_LOAD + 4..SCALED_LOAD + 8].copy_from_slice(&displacement.to_le_bytes());
    }
    c
}

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What goes at [`OUTPUT`] for `width` x `height` (the same length).
pub fn output_code(width: u32, height: u32) -> Vec<u8> {
    let at = OUTPUT.at;
    let mut c = Vec::with_capacity(OUTPUT.bytes.len());
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(SCREEN_HEIGHT, at + c.len() + 4));
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call the setter
    c.extend(rel(SET_SCREEN_SIZE, at + c.len() + 4));
    let end = OUTPUT.bytes.len();
    c.extend([0x39, 0xfd, 0x74, (end - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
    c.extend(rel(HEIGHT_CHANGED, at + c.len() + 4));
    c.extend([0xeb, (end - (c.len() + 2)) as u8]); // jmp end
    c.resize(end, 0xcc);
    c
}

/// What goes at [`OWN_SCALE`] for `scale`.
pub fn own_scale_code(scale: f32) -> Vec<u8> {
    let mut c = OWN_SCALE.bytes[..6].to_vec();
    c.extend(scale.to_le_bytes());
    c
}

/// What goes at [`FFX_SCALE`] for `scale`: both loads read `scale`, written
/// into the padding at +0x64.
pub fn ffx_scale_code(scale: f32) -> Vec<u8> {
    const LOADS: [usize; 2] = [0x28, 0x32];
    const SLOT: usize = 0x64;
    let mut c = FFX_SCALE.bytes.to_vec();
    c[SLOT..SLOT + 4].copy_from_slice(&scale.to_le_bytes());
    for l in LOADS {
        c[l + 4..l + 8].copy_from_slice(&((SLOT - (l + 8)) as i32).to_le_bytes());
    }
    c
}

/// `mov eax, kind ; ret`.
pub fn picker_code(kind: u32) -> Vec<u8> {
    let mut c = vec![0xb8];
    c.extend(kind.to_le_bytes());
    c.push(0xc3);
    c
}

/// Compares `site`'s bytes in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped.
pub unsafe fn matches(base: usize, size: usize, site: &Site) -> Patched {
    if site
        .at
        .checked_add(site.bytes.len())
        .is_none_or(|end| end > size)
    {
        return Patched::Failed("outside the image");
    }
    // SAFETY: inside the mapped image (checked above).
    let there =
        unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) };
    if there == site.bytes {
        Patched::Done
    } else {
        Patched::Differs
    }
}

/// Writes `code` over `site` if its bytes are the expected ones.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn write(base: usize, size: usize, site: &Site, code: &[u8]) -> Patched {
    if code.len() > site.bytes.len() {
        return Patched::Failed("replacement longer than the bytes compared");
    }
    // SAFETY: the caller's promise.
    let found = unsafe { matches(base, size, site) };
    if found != Patched::Done {
        return found;
    }
    // SAFETY: inside the image (checked); the caller's promise.
    unsafe { poke(base + site.at, code) }
}

/// Writes `code` at the address `at` of the mapped image, made writable for
/// the write and put back.
///
/// # Safety
/// `at..at + code.len()` is inside the mapped image and no thread runs its
/// code yet; the bytes there were checked by the caller.
#[cfg(windows)]
pub(crate) unsafe fn poke(at: usize, code: &[u8]) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut old = 0;
    // SAFETY: the caller's promise; made writable for this and put back.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Patched::Failed("Windows would not make it writable");
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    Patched::Done
}

/// Applies what the switches ask for; a line each in the log and on
/// standard output.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
/// With `dlss` (DLSS on, [`apply_dlss`] sets the renderer and scale) only
/// the output size is applied: `VICTORY_RENDER_SCALE`, `VICTORY_FFX_SCALE`
/// and `VICTORY_UPSCALER` are said to be ignored.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, dlss: bool) {
    let mut asked: Vec<(&Site, Vec<u8>, String)> = Vec::new();
    let output = asked_output();
    if let Some((w, h)) = output {
        asked.push((&OUTPUT, output_code(w, h), format!("{w}x{h}")));
        if (w, h) != (3840, 2160) {
            asked.push((&POOL_CHECK, pool_check_code(), format!("{w}x{h}")));
        }
    }
    // A wide output (not one of the title's modes): its scene is kept inside
    // the 2560x1440 the title's memory is laid out for ([`crate::ultrawide`]).
    let wide = output.filter(|s| !MODES.contains(s));
    if dlss {
        for name in [
            "VICTORY_RENDER_SCALE",
            "VICTORY_FFX_SCALE",
            "VICTORY_UPSCALER",
        ] {
            if std::env::var_os(name).is_some() {
                tracing::warn!(
                    name,
                    "resolution: ignored with VICTORY_DLSS=1 (DLSS sets the renderer and its scale)"
                );
                println!("resolution: {name} ignored with VICTORY_DLSS=1");
            }
        }
    } else {
        let upscaler = asked_upscaler();
        let mut own = asked_render_scale();
        let mut ffx = asked_ffx_scale();
        if let Some(size) = wide {
            // The title's own upscaler renders at 2/3 unless asked (it fits
            // at 21:9 1440p; 32:9 needs less); FidelityFX at 1.0 on Series X.
            let want_own = own.unwrap_or(crate::ultrawide::STOCK_SCALE);
            let cap = crate::ultrawide::capped(size, want_own);
            if cap < want_own {
                own = Some(cap);
            }
            if upscaler == Some(7) {
                let want_ffx = ffx.unwrap_or(1.0);
                let cap = crate::ultrawide::capped(size, want_ffx);
                if cap < want_ffx {
                    ffx = Some(cap);
                }
            }
        }
        // An output whose interface is laid out as the 4K one (wide, or
        // 16:9 below 2160 lines): the title's own scale stays just under
        // 1.0, or a quarter of the frame is all that shows.
        if let (Some(size), Some(s)) = (output, own) {
            own = Some(crate::ultrawide::interface_scale(size, s));
        }
        if let Some(s) = own {
            asked.push((&OWN_SCALE, own_scale_code(s), format!("{s}")));
        }
        if let Some(s) = ffx {
            asked.push((&FFX_SCALE, ffx_scale_code(s), format!("{s}")));
        }
        if let Some(kind) = upscaler {
            asked.push((&PICKER, picker_code(kind), format!("returns {kind}")));
        }
    }
    for (site, code, value) in asked {
        // SAFETY: the caller's promise.
        let done = unsafe { write(base, size, site, &code) };
        let offset = format!("{:#x}", site.at);
        match done {
            Patched::Done => {
                tracing::info!(site = %offset, what = site.what, value, "resolution: patched")
            }
            Patched::Differs => {
                tracing::warn!(site = %offset, what = site.what, "resolution: not patched, the title's bytes there are not the ones expected (another build?)")
            }
            Patched::Failed(why) => {
                tracing::warn!(site = %offset, what = site.what, why, "resolution: not patched")
            }
        }
        println!(
            "resolution: {} ({value}) at title+{offset}: {done:?}",
            site.what
        );
    }
}

/// DLSS's renderer path: renderer 7 (FidelityFX) every time, its render
/// size at FidelityFX quality mode `ffx_mode` and `scale`, and the title's
/// own scene scale the same. Every place is compared first; none is written
/// unless all are the expected bytes (`Err` says which is not).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_dlss(base: usize, size: usize, ffx_mode: u8, scale: f32) -> Result<(), String> {
    let sites: [(&Site, Option<Vec<u8>>); 4] = [
        (&SELECTION, Some(SELECTION_FFX.to_vec())),
        (&FFX_SCALE, Some(dlss_ffx_code(ffx_mode, scale))),
        (&UPSCALER_SCALE, None),
        (&OWN_SCALE, Some(own_scale_code(scale))),
    ];
    for (site, _) in &sites {
        // SAFETY: the caller's promise.
        let found = unsafe { matches(base, size, site) };
        if found != Patched::Done {
            return Err(format!("{} at title+{:#x}: {found:?}", site.what, site.at));
        }
    }
    for (site, code) in &sites {
        let Some(code) = code else {
            continue;
        };
        // SAFETY: the caller's promise.
        let done = unsafe { write(base, size, site, code) };
        if done != Patched::Done {
            return Err(format!("{} at title+{:#x}: {done:?}", site.what, site.at));
        }
    }
    tracing::info!(
        ffx_mode,
        scale,
        "resolution: DLSS's renderer path (renderer 7, FidelityFX at the mode's scale) patched"
    );
    println!(
        "resolution: DLSS's renderer path (renderer 7, FidelityFX mode {ffx_mode}, scale {scale:.4}): Done"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DLSS's sites are the title's 1.0.2.1 bytes SandBar checks (the
    /// selection inside the picker, the sizing inside FidelityFX's method),
    /// and its code changes only what SandBar's patch does.
    #[test]
    fn the_dlss_codes() {
        // The selection is the picker's `mov eax, 6 ; cmovne eax, ecx`.
        let at = SELECTION.at - PICKER.at;
        assert_eq!(&PICKER.bytes[at..at + 8], SELECTION.bytes);
        assert_eq!(UPSCALER_SCALE.bytes, (2.0f32 / 3.0).to_le_bytes());
        // The stock sizing, native and scaled loads.
        let b = FFX_SCALE.bytes;
        assert_eq!(
            b[0x1a..0x28],
            [
                0x0f, 0xb6, 0xc0, 0x41, 0x89, 0x86, 0x90, 0x00, 0x00, 0x00, 0x84, 0xc0, 0x75, 0x0a
            ]
        );
        assert_eq!(b[0x28..0x2c], [0xc5, 0xfa, 0x10, 0x05]);
        assert_eq!(b[0x32..0x36], [0xc5, 0xfa, 0x10, 0x05]);
        let scaled = |c: &[u8]| {
            let disp = i32::from_le_bytes(c[0x36..0x3a].try_into().unwrap());
            (FFX_SCALE.at as i64 + 0x3a + i64::from(disp)) as usize
        };
        assert_eq!(
            scaled(b),
            UPSCALER_SCALE.at,
            "the scaled branch loads +0x615d95c"
        );
        // Quality: the mode noted and the jump only.
        let q = dlss_ffx_code(FFX_QUALITY, 2.0 / 3.0);
        assert_eq!(q.len(), b.len());
        assert_eq!(
            q[0x1a..0x28],
            [
                0xb8, 1, 0, 0, 0, 0x41, 0x89, 0x86, 0x90, 0, 0, 0, 0xeb, 0x0a
            ]
        );
        assert_eq!(0x1a + 14 + 0x0a, 0x32, "the jump lands on the scaled load");
        assert!(
            (0..b.len())
                .filter(|&i| q[i] != b[i])
                .all(|i| (0x1a..0x28).contains(&i))
        );
        // Performance: the scaled load reads the native load's literal.
        let p = dlss_ffx_code(3, 0.5);
        assert_eq!(p[0x1b], 3);
        assert_eq!(p[0x2c..0x30], 0.5f32.to_le_bytes());
        assert_eq!(i32::from_le_bytes(p[0x36..0x3a].try_into().unwrap()), -14);
        assert_eq!(scaled(&p), FFX_SCALE.at + 0x2c);
        assert!(
            (0..b.len())
                .filter(|&i| p[i] != b[i])
                .all(|i| (0x1a..0x28).contains(&i)
                    || (0x2c..0x30).contains(&i)
                    || (0x36..0x3a).contains(&i))
        );
        assert_eq!(SELECTION_FFX, [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90]);
    }

    #[test]
    fn switches_parse() {
        assert_eq!(parse_output("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_output(" 2560X1440 "), Some((2560, 1440)));
        assert_eq!(parse_output("1600x900"), None);
        assert_eq!(parse_output("1080p"), None);
        assert_eq!(parse_render_scale("0.67"), Some(0.67));
        assert_eq!(parse_render_scale("0.5"), Some(0.5));
        assert_eq!(parse_render_scale("1"), Some(1.0));
        assert_eq!(parse_render_scale("0.4"), None);
        assert_eq!(parse_render_scale("1.5"), None);
    }

    #[test]
    fn upscaler_names_parse() {
        for (spec, kind) in [
            ("6", Some(6)),
            (" 7 ", Some(7)),
            ("taau", Some(6)),
            ("TAAU", Some(6)),
            ("title", Some(6)),
            ("fsr", Some(7)),
            ("FidelityFX", Some(7)),
            ("5", None),
            ("off", None),
            ("dlss", None),
            ("", None),
            ("bogus", None),
        ] {
            assert_eq!(parse_upscaler(spec), kind, "{spec:?}");
        }
        // Off, none and dlss choose nothing and are no mistake to report;
        // anything else that is no kind is.
        for spec in ["", " ", "off", "OFF", "none", "dlss"] {
            assert!(upscaler_not_chosen(spec), "{spec:?}");
        }
        for spec in ["6", "7", "taau", "bogus", "5"] {
            assert!(!upscaler_not_chosen(spec), "{spec:?}");
        }
    }

    /// The calls and loads in the bytes compared are the ones the
    /// replacement keeps.
    #[test]
    fn the_output_block_is_the_titles() {
        let b = OUTPUT.bytes;
        assert_eq!(b.len(), 61);
        let target = |op_end: usize| {
            (OUTPUT.at + op_end) as i64
                + i64::from(i32::from_le_bytes(
                    b[op_end - 4..op_end].try_into().unwrap(),
                ))
        };
        assert_eq!(target(27), SET_SCREEN_SIZE as i64);
        assert_eq!(target(50), SET_SCREEN_SIZE as i64);
        assert_eq!(target(61), HEIGHT_CHANGED as i64);
        assert_eq!(target(41), SCREEN_HEIGHT as i64);
        assert_eq!(target(6), (SCREEN_HEIGHT - 4) as i64, "the width before it");
        // jne to the else path at 29; jmp +0x20 and je +7 both land at the end.
        assert_eq!((b[14], 16 + b[15] as usize), (0x75, 29));
        assert_eq!((b[27], 29 + b[28] as usize), (0xeb, 61));
        assert_eq!((b[52], 54 + b[53] as usize), (0x74, 61));
    }

    #[test]
    fn the_output_code_keeps_the_titles_else_path() {
        let c = output_code(1920, 1080);
        assert_eq!(c.len(), OUTPUT.bytes.len());
        assert_eq!(c[0], 0xb8);
        assert_eq!(c[1..5], 1920u32.to_le_bytes());
        assert_eq!(c[5..11], [0x89, 0x86, 0x04, 0x02, 0x00, 0x00]);
        assert_eq!(c[12..16], 1080u32.to_le_bytes());
        assert_eq!(c[16..22], [0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]);
        let target = |op_end: usize| {
            (OUTPUT.at + op_end) as i64
                + i64::from(i32::from_le_bytes(
                    c[op_end - 4..op_end].try_into().unwrap(),
                ))
        };
        assert_eq!(c[22..24], [0x8b, 0x2d]);
        assert_eq!(target(28), SCREEN_HEIGHT as i64);
        assert_eq!(c[32], 0xe8);
        assert_eq!(target(37), SET_SCREEN_SIZE as i64);
        assert_eq!(c[37..40], [0x39, 0xfd, 0x74]);
        assert_eq!(41 + c[40] as usize, 61, "je lands at the end");
        assert_eq!(c[43], 0xe8);
        assert_eq!(target(48), HEIGHT_CHANGED as i64);
        assert_eq!(c[48], 0xeb);
        assert_eq!(50 + c[49] as usize, 61, "jmp lands at the end");
        assert!(c[50..].iter().all(|&x| x == 0xcc));
    }

    #[test]
    fn the_scale_codes() {
        let own = own_scale_code(0.5);
        assert_eq!(own[..6], OWN_SCALE.bytes[..6]);
        assert_eq!(own[6..], 0.5f32.to_le_bytes());
        assert_eq!(OWN_SCALE.bytes[6..], (2.0f32 / 3.0).to_le_bytes());
        let ffx = ffx_scale_code(0.75);
        assert_eq!(ffx.len(), FFX_SCALE.bytes.len());
        assert_eq!(ffx[0x64..0x68], 0.75f32.to_le_bytes());
        for at in [0x28, 0x32] {
            assert_eq!(
                ffx[at..at + 4],
                [0xc5, 0xfa, 0x10, 0x05],
                "vmovss xmm0, [rip+d]"
            );
            let disp = i32::from_le_bytes(ffx[at + 4..at + 8].try_into().unwrap());
            assert_eq!(at as i32 + 8 + disp, 0x64);
        }
        // Only the two displacements and the padding change.
        let changed: Vec<usize> = (0..ffx.len())
            .filter(|&i| ffx[i] != FFX_SCALE.bytes[i])
            .collect();
        assert!(changed.iter().all(|&i| (0x2c..0x30).contains(&i)
            || (0x36..0x3a).contains(&i)
            || (0x64..0x68).contains(&i)));
        assert_eq!(picker_code(7), [0xb8, 7, 0, 0, 0, 0xc3]);
        assert_eq!(
            pool_check_code(),
            [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01]
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_site_is_written_only_over_its_bytes() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, VirtualAlloc, VirtualFree,
        };
        // SAFETY: fresh memory of our own, read-only to code as the image's is.
        unsafe {
            let place =
                VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, 0x40) as *mut u8;
            assert!(!place.is_null());
            let site = Site {
                at: 0x100,
                what: "test",
                bytes: OWN_SCALE.bytes,
            };
            std::ptr::copy_nonoverlapping(site.bytes.as_ptr(), place.add(0x100), site.bytes.len());
            let mut old = 0;
            windows_sys::Win32::System::Memory::VirtualProtect(
                place.cast(),
                0x1000,
                PAGE_EXECUTE_READ,
                &mut old,
            );
            assert_eq!(
                write(place as usize, 0x1000, &site, &own_scale_code(0.5)),
                Patched::Done
            );
            assert_eq!(
                std::slice::from_raw_parts(place.add(0x106), 4),
                0.5f32.to_le_bytes()
            );
            // Already changed: its bytes differ now, nothing is written again.
            assert_eq!(
                write(place as usize, 0x1000, &site, &own_scale_code(0.75)),
                Patched::Differs
            );
            assert_eq!(
                std::slice::from_raw_parts(place.add(0x106), 4),
                0.5f32.to_le_bytes()
            );
            let far = Site {
                at: 0xffa,
                what: "test",
                bytes: OWN_SCALE.bytes,
            };
            assert!(matches!(
                write(place as usize, 0x1000, &far, &own_scale_code(0.5)),
                Patched::Failed(_)
            ));
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }
}
