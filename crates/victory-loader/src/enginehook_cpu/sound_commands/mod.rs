//! `policy/sound-commands` from `SavageCore/EngineHook` v3.3.0 (`a0f91fcef`,
//! GPL-3.0-or-later).
//!
//! Expands the game update's sound command ring from 2 to 4 buffers so high-fps
//! updates do not stall waiting for the audio mixer (3 sound blocks / ~16 ms)
//! and eliminates driving audio crackle.
//!
//! The two extra slots live at indices 6 and 7 behind the title's original
//! `0xD8`-byte client allocation (expanded to `0x1B0` bytes). All 19 retail
//! `1.0.2.1` sites (5 patched + 14 probed) are verified by exact bytes and
//! BLAKE3 digest before writing anything.

pub mod ring;

#[cfg(all(windows, target_arch = "x86_64"))]
use std::sync::OnceLock;
#[cfg(all(windows, target_arch = "x86_64"))]
use std::sync::atomic::{AtomicUsize, Ordering};

/// A single verified site row from `sites/sound-commands.toml`.
pub(crate) struct Site {
    #[allow(dead_code)]
    pub name: &'static str,
    pub rva: usize,
    pub bytes: &'static [u8],
    pub blake3: &'static str,
}

// --- Patched sites (5) ---
pub(crate) const CLIENT_SIZE_RVA: usize = 0x1D1_B827;
pub(crate) const CLIENT_SIZE_BYTES: [u8; 5] = [0xB9, 0xD8, 0x00, 0x00, 0x00];

pub(crate) const CLIENT_CREATE_RVA: usize = 0x5CC_ABE3;
pub(crate) const CLIENT_CREATE_BYTES: [u8; 5] = [0xE8, 0x18, 0x0C, 0x05, 0xFC];
pub(crate) const CLIENT_CREATE_TARGET: usize = 0x1D1_B800;

pub(crate) const CLIENT_COLLECT_RVA: usize = 0x43A_6B68;
pub(crate) const CLIENT_COLLECT_BYTES: [u8; 5] = [0x49, 0x8B, 0x06, 0x31, 0xC9];
pub(crate) const CLIENT_COLLECT_NEXT: usize = 0x43A_6D1B;

pub(crate) const CLIENT_HAND_OVER_RVA: usize = 0x03E_14C3;
pub(crate) const CLIENT_HAND_OVER_BYTES: [u8; 5] = [0xE8, 0x18, 0x00, 0x00, 0x00];
pub(crate) const CLIENT_HAND_OVER_TARGET: usize = 0x03E_14E0;

pub(crate) const CLIENT_FREE_RVA: usize = 0x43A_FD98;
pub(crate) const CLIENT_FREE_BYTES: [u8; 5] = [0xE8, 0x53, 0x2C, 0xAA, 0x00];
pub(crate) const CLIENT_FREE_TARGET: usize = 0x4E5_29F0;

// --- Probed constants & targets ---
pub(crate) const BLOCK_COUNT_OFFSET: usize = 0x1548;
pub(crate) const BLOCK_DELAY: u32 = 3;

pub(crate) const CLIENTS_TARGET: usize = 0x9AE_9950;
pub(crate) const SLOT_INIT_TARGET: usize = 0x4E5_2B50;
pub(crate) const BUFFERS_INIT_TARGET: usize = 0x5A5_8550;
pub(crate) const SLOT_FILL_TARGET: usize = 0x5E1_3840;
pub(crate) const CLOSE_HANDLE_TARGET: usize = 0x153_4710;
pub(crate) const WALK_BEGIN_TARGET: usize = 0x43A_A610;
pub(crate) const WALK_NEXT_TARGET: usize = 0x55C_BE40;
pub(crate) const RUN_TARGET: usize = 0x4EE_D290;
pub(crate) const WALK_END_TARGET: usize = 0x00B_C260;
pub(crate) const RELEASE_TARGET: usize = 0x4DA_A220;

/// All 19 verified retail `1.0.2.1` sites from `sites/sound-commands.toml`.
pub(crate) const SITES: [Site; 19] = [
    Site {
        name: "client_size",
        rva: CLIENT_SIZE_RVA,
        bytes: &CLIENT_SIZE_BYTES,
        blake3: "6780dbf660e16b2ab193e4320d5937186a8b2fc7d5355ff987ed3795c30cf73e",
    },
    Site {
        name: "client_create",
        rva: CLIENT_CREATE_RVA,
        bytes: &CLIENT_CREATE_BYTES,
        blake3: "1a28106585f098f821e2d697c196972c3ac7448c81e6a8cfdbd43589aaca60e3",
    },
    Site {
        name: "client_collect",
        rva: CLIENT_COLLECT_RVA,
        bytes: &CLIENT_COLLECT_BYTES,
        blake3: "58b711d83b509a145ab38138f40af1570107b2b1e0620860d5a557c4855947b8",
    },
    Site {
        name: "client_hand_over",
        rva: CLIENT_HAND_OVER_RVA,
        bytes: &CLIENT_HAND_OVER_BYTES,
        blake3: "fee37deeeafa799cdfd8cc37ae82ca05d5979bc72f6d85b3e31ace965833f93c",
    },
    Site {
        name: "client_free",
        rva: CLIENT_FREE_RVA,
        bytes: &CLIENT_FREE_BYTES,
        blake3: "f7b6852ddf1793b6452a79e12636d68265fc3e839efdcea0256a9c2697b125e8",
    },
    Site {
        name: "block_count",
        rva: 0x43A_6BD1,
        bytes: &[0x8B, 0x86, 0x48, 0x15, 0x00, 0x00],
        blake3: "b7665281ed76d43bbadb145114452ba451e7d004ce9875f1601d82627eab27e3",
    },
    Site {
        name: "block_delay",
        rva: 0x43A_6BE6,
        bytes: &[0x83, 0xC1, 0x03, 0x39, 0xC8],
        blake3: "13b848399d382bf0e7e99518f5dbdc0744a32257bc43c41429c54cc340e2d195",
    },
    Site {
        name: "hand_over_as_it_was",
        rva: 0x03E_1531,
        bytes: &[
            0x44, 0x89, 0x80, 0xCC, 0x00, 0x00, 0x00, 0x4C, 0x8B, 0x04, 0xC8, 0x41, 0x89, 0x50,
            0x30, 0x0F, 0xAE, 0xF0, 0x48, 0x8B, 0x0C, 0xC8, 0xC6, 0x41, 0x28, 0x01, 0x8B, 0x88,
            0xC8, 0x00, 0x00, 0x00, 0x89, 0xCA, 0xFF, 0xC2, 0xC1, 0xEA, 0x1F, 0x8D, 0x54, 0x11,
            0x01, 0x83, 0xE2, 0xFE, 0xF7, 0xDA, 0x8D, 0x4C, 0x11, 0x01, 0x89, 0x88, 0xC8, 0x00,
            0x00, 0x00, 0xC3,
        ],
        blake3: "57df72925571ad530b2cac3dc3b7f1147581713cf9d6593e581549491a0a8ad0",
    },
    Site {
        name: "index_to_slot",
        rva: 0x4DC_BC10,
        bytes: &[
            0x85, 0xC9, 0x78, 0x1F, 0x48, 0x8B, 0x05, 0x35, 0xDD, 0xD1, 0x04, 0x89, 0xC9, 0x48,
            0x8B, 0x04, 0xC8, 0x8B, 0x88, 0xC8, 0x00, 0x00, 0x00, 0x48, 0x63, 0xC9, 0x48, 0x8D,
            0x0C, 0x89, 0x48, 0x8D, 0x04, 0xC8, 0xC3, 0x31, 0xC0, 0xC3,
        ],
        blake3: "cf9b783f13a49505f521999df1c49567d1d6e6fb5d090eef5ed0ad9adea48344",
    },
    Site {
        name: "clients",
        rva: 0x1D1_B88A,
        bytes: &[0x48, 0x8B, 0x0D, 0xBF, 0xE0, 0xDC, 0x07],
        blake3: "ea10a567f4661bfe8d281236c3cbb049c24df5916e40364c775d8d37353cb65f",
    },
    Site {
        name: "slot_init",
        rva: 0x5A5_8508,
        bytes: &[0xE8, 0x43, 0xA6, 0x3F, 0xFF],
        blake3: "9ef059ba77eb2987db29c2d0e85c484e0be17d91879c72ce3d9db975c7e851e5",
    },
    Site {
        name: "buffers_init",
        rva: 0x5A5_851A,
        bytes: &[0xE8, 0x31, 0x00, 0x00, 0x00],
        blake3: "b95f214a76eeef90949686a31cb8663539852fb14bb5c05bdd3ed3a4971a4cad",
    },
    Site {
        name: "slot_fill",
        rva: 0x1D1_B84D,
        bytes: &[0xE8, 0xEE, 0x7F, 0x0F, 0x04],
        blake3: "474c18eef2cbdcc5220ef70133155ff2c10fe531ed176a532342239fd9efde1f",
    },
    Site {
        name: "close_handle",
        rva: 0x43A_FD7E,
        bytes: &[0xE8, 0x8D, 0x49, 0x18, 0xFD],
        blake3: "ed58688ba31d4409ffa3ede39c70ffcd64d0f24aba99f56d9cfa5d9170ec6a36",
    },
    Site {
        name: "walk_begin",
        rva: 0x43A_6C16,
        bytes: &[0xE8, 0xF5, 0x39, 0x00, 0x00],
        blake3: "9df2cbc2312e6e8a5f7b7601f499de25de6ec3ab5ec0e8c4535300193be1aba2",
    },
    Site {
        name: "walk_next",
        rva: 0x43A_6C1E,
        bytes: &[0xE8, 0x1D, 0x52, 0x22, 0x01],
        blake3: "762ca90128d6f577bf95f18626357ad5b20e0d52fc1dd6512b8ba4e6cfdbd7ed",
    },
    Site {
        name: "run",
        rva: 0x43A_6C39,
        bytes: &[0xE8, 0x52, 0x66, 0xB4, 0x00],
        blake3: "8c6824c917690534f2c115dec0feb4e8a19c1a06afd2b6c3e439f801a7b04aed",
    },
    Site {
        name: "walk_end",
        rva: 0x43A_6C49,
        bytes: &[0xE8, 0x12, 0x56, 0xD1, 0xFB],
        blake3: "46a15690bd5b094dd92a9cbe8367a98eaf59738d921654072426270c278b3889",
    },
    Site {
        name: "release",
        rva: 0x43A_6C5D,
        bytes: &[0xE8, 0xBE, 0x35, 0xA0, 0x00],
        blake3: "e17d7627385d318a26127959ce172bf44b1ab95164a4b6129add40da803aec63",
    },
];

/// Verifies all 19 sites (exact bytes + BLAKE3) and all derived targets.
///
/// # Safety
/// `base..base + size` is mapped and readable.
pub unsafe fn verify_all(base: usize, size: usize) -> Result<(), &'static str> {
    use crate::peng_cpu::patch::{check_blake3, check_bytes};

    // Check internal consistency of call/RIP-relative targets.
    if super::call_target(CLIENT_CREATE_RVA, &CLIENT_CREATE_BYTES) != Some(CLIENT_CREATE_TARGET)
        || super::call_target(CLIENT_HAND_OVER_RVA, &CLIENT_HAND_OVER_BYTES)
            != Some(CLIENT_HAND_OVER_TARGET)
        || super::call_target(CLIENT_FREE_RVA, &CLIENT_FREE_BYTES) != Some(CLIENT_FREE_TARGET)
        || super::wide_clear::global_target(SITES[9].rva, SITES[9].bytes) != Some(CLIENTS_TARGET)
        || super::call_target(SITES[10].rva, SITES[10].bytes) != Some(SLOT_INIT_TARGET)
        || super::call_target(SITES[11].rva, SITES[11].bytes) != Some(BUFFERS_INIT_TARGET)
        || super::call_target(SITES[12].rva, SITES[12].bytes) != Some(SLOT_FILL_TARGET)
        || super::call_target(SITES[13].rva, SITES[13].bytes) != Some(CLOSE_HANDLE_TARGET)
        || super::call_target(SITES[14].rva, SITES[14].bytes) != Some(WALK_BEGIN_TARGET)
        || super::call_target(SITES[15].rva, SITES[15].bytes) != Some(WALK_NEXT_TARGET)
        || super::call_target(SITES[16].rva, SITES[16].bytes) != Some(RUN_TARGET)
        || super::call_target(SITES[17].rva, SITES[17].bytes) != Some(WALK_END_TARGET)
        || super::call_target(SITES[18].rva, SITES[18].bytes) != Some(RELEASE_TARGET)
    {
        return Err("sound_commands target mismatch");
    }

    for site in &SITES {
        // SAFETY: caller guarantees mapped image.
        unsafe {
            check_bytes(base, size, site.rva, site.bytes)?;
            check_blake3(
                base,
                size,
                site.rva,
                site.rva + site.bytes.len(),
                site.blake3,
            )?;
        }
    }
    Ok(())
}

/// 14-byte absolute indirect jump `jmp [rip+0]; dq target`.
pub(crate) fn far_jump(target: usize) -> [u8; 14] {
    let mut out = [0u8; 14];
    out[..6].copy_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    out[6..].copy_from_slice(&(target as u64).to_le_bytes());
    out
}

/// Head stub for the mixer's loop over clients (replaces `mov rax, [r14]; xor ecx, ecx`):
/// ```text
/// mov rax, [r14]
/// mov r11, game
/// cmp rax, [r11]
/// je  ours
/// xor ecx, ecx
/// jmp [back]
/// ours:
/// mov rcx, rsi
/// mov rdx, rax
/// mov r11, hook
/// call r11
/// jmp [next]
/// ```
pub(crate) fn collect_stub(game: usize, hook: usize, back: usize, next: usize) -> Vec<u8> {
    let mut stub = Vec::with_capacity(67);
    stub.extend_from_slice(&[0x49, 0x8B, 0x06, 0x49, 0xBB]);
    stub.extend_from_slice(&(game as u64).to_le_bytes());
    stub.extend_from_slice(&[0x49, 0x3B, 0x03, 0x74, 0x10, 0x31, 0xC9]);
    stub.extend_from_slice(&far_jump(back));
    stub.extend_from_slice(&[0x48, 0x89, 0xF1, 0x48, 0x89, 0xC2, 0x49, 0xBB]);
    stub.extend_from_slice(&(hook as u64).to_le_bytes());
    stub.extend_from_slice(&[0x41, 0xFF, 0xD3]);
    stub.extend_from_slice(&far_jump(next));
    stub
}

#[cfg(all(windows, target_arch = "x86_64"))]
static CALLS: OnceLock<ring::Calls> = OnceLock::new();
#[cfg(all(windows, target_arch = "x86_64"))]
static GAME: AtomicUsize = AtomicUsize::new(0);

#[cfg(all(windows, target_arch = "x86_64"))]
fn calls() -> &'static ring::Calls {
    CALLS.get().expect("sound_commands CALLS set before patch")
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn create(id: u32, bytes: u32) -> u32 {
    let calls = calls();
    let index = (calls.create)(id, bytes);
    // SAFETY: title's client list holds the client it just created at `index`.
    let client =
        ring::Client(unsafe { *(*(calls.clients as *const *const usize)).add(index as usize) });
    // SAFETY: client allocated by the title with `ring::BYTES`.
    if let Err(why) = unsafe { client.widen(id, bytes, calls) } {
        panic!("{why} (bytes={bytes})");
    }
    if GAME.swap(client.0, Ordering::AcqRel) != 0 {
        panic!("sound-commands: game update client created twice without shutdown");
    }
    tracing::info!(
        buffers = ring::RING.len(),
        title_buffers = 2,
        bytes,
        "enginehook_cpu sound_commands: game update client widened"
    );
    index
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn hand_over(noted: u32) {
    let client = GAME.load(Ordering::Acquire);
    if client == 0 {
        return;
    }
    // SAFETY: live widened client; only the game update thread calls hand_over.
    if let Err(index) = unsafe { ring::Client(client).hand_over(noted) } {
        panic!("sound-commands: unexpected ring slot index {index}");
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn collect(mixer: usize, client: usize) {
    let calls = calls();
    // SAFETY: live mixer and widened client on the mixer thread.
    unsafe {
        let blocks = ((mixer + calls.block_count) as *const u32).read();
        ring::Client(client).collect(mixer, blocks, calls);
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn free(client: usize) {
    let calls = calls();
    if GAME
        .compare_exchange(client, 0, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        // SAFETY: widened client at shutdown.
        unsafe { ring::Client(client).close(calls) };
    }
    (calls.slot_free)(client);
}

/// Verifies all 19 retail sites and installs the 4-buffer sound command ring.
///
/// # Safety
/// The title image of `size` bytes is mapped at `base` and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut crate::peng_cpu::patch::Arena,
) -> Result<(), &'static str> {
    use crate::peng_cpu::patch::{rel_jump, retarget_call, write_in_place};
    use crate::resolution::{Patched, poke};

    // Verify every single site before writing anything.
    // SAFETY: caller's promise.
    unsafe { verify_all(base, size)? };

    // SAFETY: all targets were verified against retail 1.0.2.1 bytes above.
    let resolved = unsafe {
        ring::Calls {
            clients: base + CLIENTS_TARGET,
            block_count: BLOCK_COUNT_OFFSET,
            delay: BLOCK_DELAY,
            create: std::mem::transmute::<usize, extern "system" fn(u32, u32) -> u32>(
                base + CLIENT_CREATE_TARGET,
            ),
            slot_init: std::mem::transmute::<usize, extern "system" fn(usize) -> usize>(
                base + SLOT_INIT_TARGET,
            ),
            buffers_init: std::mem::transmute::<usize, extern "system" fn(usize) -> usize>(
                base + BUFFERS_INIT_TARGET,
            ),
            slot_fill: std::mem::transmute::<
                usize,
                extern "system" fn(usize, u32, usize, u32) -> usize,
            >(base + SLOT_FILL_TARGET),
            slot_free: std::mem::transmute::<usize, extern "system" fn(usize) -> usize>(
                base + CLIENT_FREE_TARGET,
            ),
            close_handle: std::mem::transmute::<usize, extern "system" fn(usize) -> i32>(
                base + CLOSE_HANDLE_TARGET,
            ),
            walk_begin: std::mem::transmute::<
                usize,
                extern "system" fn(*mut ring::Walk, usize) -> usize,
            >(base + WALK_BEGIN_TARGET),
            walk_next: std::mem::transmute::<usize, extern "system" fn(*mut ring::Walk) -> usize>(
                base + WALK_NEXT_TARGET,
            ),
            run: std::mem::transmute::<usize, extern "system" fn(usize, usize) -> usize>(
                base + RUN_TARGET,
            ),
            walk_end: std::mem::transmute::<usize, extern "system" fn(usize, u32)>(
                base + WALK_END_TARGET,
            ),
            release: std::mem::transmute::<usize, extern "system" fn(usize, i32) -> i32>(
                base + RELEASE_TARGET,
            ),
        }
    };
    CALLS
        .set(resolved)
        .map_err(|_| "sound_commands already installed")?;

    let mut new_size = [0u8; 5];
    new_size[0] = 0xB9;
    new_size[1..].copy_from_slice(&ring::BYTES.to_le_bytes());

    let loop_at = base + CLIENT_COLLECT_RVA;
    let stub = collect_stub(
        GAME.as_ptr() as usize,
        collect as *const () as usize,
        loop_at + CLIENT_COLLECT_BYTES.len(),
        base + CLIENT_COLLECT_NEXT,
    );
    let stub_addr = arena.emit_bytes(&stub)?;
    let loop_jmp = rel_jump(loop_at, stub_addr)?;

    // SAFETY: all 19 sites verified above; no title thread runs yet.
    unsafe {
        write_in_place(base, size, CLIENT_SIZE_RVA, &CLIENT_SIZE_BYTES, &new_size)?;
        match poke(loop_at, &loop_jmp) {
            Patched::Done => {}
            Patched::Differs => return Err("sound_commands loop bytes differ"),
            Patched::Failed(why) => return Err(why),
        }
        retarget_call(
            base,
            size,
            arena,
            CLIENT_CREATE_RVA,
            CLIENT_CREATE_BYTES,
            create as *const () as usize,
        )?;
        retarget_call(
            base,
            size,
            arena,
            CLIENT_HAND_OVER_RVA,
            CLIENT_HAND_OVER_BYTES,
            hand_over as *const () as usize,
        )?;
        retarget_call(
            base,
            size,
            arena,
            CLIENT_FREE_RVA,
            CLIENT_FREE_BYTES,
            free as *const () as usize,
        )?;
    }
    Ok(())
}
