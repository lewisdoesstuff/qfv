//! Resizable BAR and Above 4G Decoding: whether the CPU sees all of the
//! card's memory. The game's Vulkan path keeps much of its data in card
//! memory the CPU writes; without Resizable BAR only a 256 MiB window of it
//! is visible to the CPU.
//!
//! Two views, read once on a thread at start:
//! - Vulkan (the driver's): the largest heap with a memory type that is both
//!   DEVICE_LOCAL and HOST_VISIBLE. Resizable BAR on: about the card's size;
//!   off: 256 MiB.
//! - The PCI resources Windows gave the card (Configuration Manager): the
//!   largest memory range (its BAR), and whether any range starts above
//!   4 GiB, which only Above 4G Decoding allows.

/// What one card shows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Card {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    /// The card's own memory (its largest DEVICE_LOCAL heap).
    pub vram: u64,
    /// The largest heap the CPU can map that is the card's memory (0: none).
    pub cpu_visible: u64,
    /// The card's PCI memory ranges (start, length), if Windows gave them.
    pub ranges: Option<Vec<(u64, u64)>>,
}

/// The verdict for the card the game uses.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// Resizable BAR is on (Above 4G Decoding then is too).
    On { name: String, visible: u64 },
    /// Resizable BAR is off; `above_4g` as far as Windows says.
    Off {
        name: String,
        visible: u64,
        above_4g: Option<bool>,
    },
    /// Not checked (no Vulkan, no discrete card): nothing to say.
    Unknown(String),
}

const GIB: u64 = 1 << 30;
const FOUR_GIB: u64 = 4 * GIB;

impl Card {
    /// Resizable BAR on: the driver maps (nearly) all of the card, or the
    /// card's BAR covers its memory.
    fn rebar(&self) -> bool {
        let big = |n: u64| n >= GIB && n * 10 >= self.vram * 9;
        big(self.cpu_visible)
            || self
                .ranges
                .as_ref()
                .is_some_and(|r| r.iter().any(|&(_, len)| big(len)))
    }

    /// Above 4G Decoding: a range of the card starts at or above 4 GiB.
    fn above_4g(&self) -> Option<bool> {
        self.ranges
            .as_ref()
            .filter(|r| !r.is_empty())
            .map(|r| r.iter().any(|&(start, _)| start >= FOUR_GIB))
    }
}

/// The verdict for `cards` (Vulkan's discrete cards first, the game picks
/// the first): the first card with its own memory.
pub fn assess(cards: &[Card]) -> Verdict {
    let Some(card) = cards.iter().find(|c| c.vram >= GIB) else {
        return Verdict::Unknown("no card with its own memory found".into());
    };
    let visible = card.cpu_visible.max(
        card.ranges
            .as_ref()
            .and_then(|r| r.iter().map(|&(_, len)| len).max())
            .unwrap_or(0)
            .min(card.vram),
    );
    if card.rebar() {
        Verdict::On {
            name: card.name.clone(),
            visible,
        }
    } else {
        Verdict::Off {
            name: card.name.clone(),
            visible,
            above_4g: card.above_4g(),
        }
    }
}

fn size_text(n: u64) -> String {
    if n >= GIB {
        format!("{:.0} GB", n as f64 / GIB as f64)
    } else {
        format!("{} MB", n >> 20)
    }
}

impl Verdict {
    /// The warning to show, if any.
    pub fn warning(&self) -> Option<String> {
        let Verdict::Off {
            name,
            visible,
            above_4g,
        } = self
        else {
            return None;
        };
        let seen = if *visible > 0 {
            format!(" (the CPU sees {} of its memory)", size_text(*visible))
        } else {
            String::new()
        };
        let what = match above_4g {
            Some(false) => {
                "Resizable BAR and Above 4G Decoding both look off. In your BIOS/UEFI turn on \"Above 4G Decoding\", then \"Resizable BAR\" (or \"Re-Size BAR Support\"); both need UEFI boot (CSM off)."
            }
            Some(true) => {
                "Above 4G Decoding is on, but Resizable BAR is off. Turn on \"Resizable BAR\" (or \"Re-Size BAR Support\") in your BIOS/UEFI; it needs UEFI boot (CSM off)."
            }
            None => {
                "Resizable BAR is off. In your BIOS/UEFI check that \"Above 4G Decoding\" and \"Resizable BAR\" (or \"Re-Size BAR Support\") are on; both need UEFI boot (CSM off)."
            }
        };
        Some(format!(
            "{name}: Resizable BAR is not in use{seen}. The game may run slowly or run out of memory. {what}"
        ))
    }

    /// A short badge text for the Setup card.
    pub fn badge(&self) -> Option<(bool, String)> {
        match self {
            Verdict::On { visible, .. } => Some((
                true,
                format!("Resizable BAR on ({} visible)", size_text(*visible)),
            )),
            Verdict::Off { above_4g, .. } => Some((
                false,
                match above_4g {
                    Some(true) => "Resizable BAR off (Above 4G Decoding on)".to_owned(),
                    Some(false) => "Resizable BAR and Above 4G Decoding off".to_owned(),
                    None => "Resizable BAR off".to_owned(),
                },
            )),
            Verdict::Unknown(_) => None,
        }
    }
}

/// The cards as Vulkan and Windows see them (Windows only).
#[cfg(windows)]
pub fn cards() -> Result<Vec<Card>, String> {
    let mut cards = vulkan_cards()?;
    for c in &mut cards {
        c.ranges = pci_ranges(c.vendor, c.device);
    }
    Ok(cards)
}

/// The check, run once on a thread: its verdict.
#[cfg(windows)]
pub fn check() -> Verdict {
    match cards() {
        Ok(cards) => assess(&cards),
        Err(why) => Verdict::Unknown(why),
    }
}

#[cfg(windows)]
fn vulkan_cards() -> Result<Vec<Card>, String> {
    use ash::vk;
    // SAFETY: loads the system's Vulkan loader; nothing else is called
    // before it succeeds.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
    let app = vk::ApplicationInfo::default()
        .application_name(c"victory-launcher")
        .api_version(vk::API_VERSION_1_1);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: a plain instance, destroyed below.
    let instance = unsafe { entry.create_instance(&info, None) }
        .map_err(|e| format!("Vulkan instance: {e}"))?;
    let mut cards = Vec::new();
    // SAFETY: the instance lives until destroyed at the end.
    let devices = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
    for pd in devices {
        // SAFETY: a device of this instance.
        let (props, mem) = unsafe {
            (
                instance.get_physical_device_properties(pd),
                instance.get_physical_device_memory_properties(pd),
            )
        };
        let heaps = &mem.memory_heaps[..mem.memory_heap_count as usize];
        let types = &mem.memory_types[..mem.memory_type_count as usize];
        let vram = heaps
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        let both = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let cpu_visible = types
            .iter()
            .filter(|t| t.property_flags.contains(both))
            .filter_map(|t| heaps.get(t.heap_index as usize))
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        let name = props
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
        let card = Card {
            name,
            vendor: props.vendor_id,
            device: props.device_id,
            vram: if discrete { vram } else { 0 },
            cpu_visible,
            ranges: None,
        };
        cards.push(card);
    }
    // SAFETY: nothing made from the instance is left.
    unsafe { instance.destroy_instance(None) };
    // Discrete cards first, as the game picks.
    cards.sort_by_key(|c| std::cmp::Reverse(c.vram));
    Ok(cards)
}

/// The memory ranges Windows gave the display device with these PCI ids.
#[cfg(windows)]
fn pci_ranges(vendor: u32, device: u32) -> Option<Vec<(u64, u64)>> {
    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
        ALLOC_LOG_CONF, CM_Free_Log_Conf_Handle, CM_Free_Res_Des_Handle, CM_Get_Device_IDW,
        CM_Get_First_Log_Conf, CM_Get_Next_Res_Des, CM_Get_Res_Des_Data, CM_Get_Res_Des_Data_Size,
        CR_SUCCESS, DIGCF_PRESENT, GUID_DEVCLASS_DISPLAY, MEM_DES, MEM_LARGE_DES, ResType_All,
        ResType_Mem, ResType_MemLarge, SP_DEVINFO_DATA, SetupDiDestroyDeviceInfoList,
        SetupDiEnumDeviceInfo, SetupDiGetClassDevsW,
    };
    let want = format!("PCI\\VEN_{vendor:04X}&DEV_{device:04X}");
    // SAFETY: a device list of present display devices, destroyed below.
    let set = unsafe {
        SetupDiGetClassDevsW(
            &GUID_DEVCLASS_DISPLAY,
            std::ptr::null(),
            std::ptr::null_mut(),
            DIGCF_PRESENT,
        )
    };
    if set == -1 {
        return None;
    }
    let mut found = None;
    for index in 0.. {
        let mut data = SP_DEVINFO_DATA {
            cbSize: size_of::<SP_DEVINFO_DATA>() as u32,
            ..Default::default()
        };
        // SAFETY: `data` is sized; the set is live.
        if unsafe { SetupDiEnumDeviceInfo(set, index, &mut data) } == 0 {
            break;
        }
        let mut id = [0u16; 512];
        // SAFETY: a buffer of its stated length.
        if unsafe { CM_Get_Device_IDW(data.DevInst, id.as_mut_ptr(), id.len() as u32, 0) }
            != CR_SUCCESS
        {
            continue;
        }
        let len = id.iter().position(|&c| c == 0).unwrap_or(id.len());
        let id = String::from_utf16_lossy(&id[..len]).to_ascii_uppercase();
        if !id.starts_with(&want) {
            continue;
        }
        let mut conf = 0usize;
        // SAFETY: an out handle, freed below.
        if unsafe { CM_Get_First_Log_Conf(&mut conf, data.DevInst, ALLOC_LOG_CONF) } != CR_SUCCESS {
            continue;
        }
        let mut ranges = Vec::new();
        let mut prev = conf;
        loop {
            let mut next = 0usize;
            let mut kind = 0u32;
            // SAFETY: `prev` is the log conf or a descriptor handle of it.
            let r = unsafe { CM_Get_Next_Res_Des(&mut next, prev, ResType_All, &mut kind, 0) };
            if prev != conf {
                // SAFETY: a descriptor handle we got and no longer need.
                unsafe { CM_Free_Res_Des_Handle(prev) };
            }
            if r != CR_SUCCESS {
                break;
            }
            prev = next;
            if kind != ResType_Mem && kind != ResType_MemLarge {
                continue;
            }
            let mut size = 0u32;
            // SAFETY: a live descriptor handle.
            if unsafe { CM_Get_Res_Des_Data_Size(&mut size, next, 0) } != CR_SUCCESS {
                continue;
            }
            let mut buf = vec![0u8; (size as usize).max(size_of::<MEM_LARGE_DES>())];
            // SAFETY: a buffer of at least `size` bytes.
            if unsafe { CM_Get_Res_Des_Data(next, buf.as_mut_ptr().cast(), size, 0) } != CR_SUCCESS
            {
                continue;
            }
            // Both headers have the base and end at the same offsets.
            let (base, end) = if kind == ResType_Mem {
                // SAFETY: the buffer holds at least the header (packed).
                let d: MEM_DES = unsafe { std::ptr::read_unaligned(buf.as_ptr().cast()) };
                (d.MD_Alloc_Base, d.MD_Alloc_End)
            } else {
                // SAFETY: as above.
                let d: MEM_LARGE_DES = unsafe { std::ptr::read_unaligned(buf.as_ptr().cast()) };
                (d.MLD_Alloc_Base, d.MLD_Alloc_End)
            };
            if end > base {
                ranges.push((base, end - base + 1));
            }
        }
        if prev != conf {
            // SAFETY: the last descriptor handle.
            unsafe { CM_Free_Res_Des_Handle(prev) };
        }
        // SAFETY: the log conf handle from above.
        unsafe { CM_Free_Log_Conf_Handle(conf) };
        if !ranges.is_empty() {
            found = Some(ranges);
            break;
        }
    }
    // SAFETY: the set from above.
    unsafe { SetupDiDestroyDeviceInfoList(set) };
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn card(vram: u64, cpu_visible: u64, ranges: Option<Vec<(u64, u64)>>) -> Card {
        Card {
            name: "Card".into(),
            vendor: 0x10de,
            device: 1,
            vram,
            cpu_visible,
            ranges,
        }
    }

    #[test]
    fn rebar_on_from_the_driver() {
        let v = assess(&[card(16 * GIB, 16 * GIB, None)]);
        assert!(matches!(v, Verdict::On { visible, .. } if visible == 16 * GIB));
        assert_eq!(v.warning(), None);
    }

    #[test]
    fn rebar_on_from_the_bar_alone() {
        let ranges = vec![(0xf000_0000, 16 * MIB), (0x40_0000_0000, 16 * GIB)];
        let v = assess(&[card(16 * GIB, 256 * MIB, Some(ranges))]);
        assert!(matches!(v, Verdict::On { .. }));
    }

    #[test]
    fn rebar_off_above_4g_on() {
        let ranges = vec![(0xf000_0000, 16 * MIB), (0x40_0000_0000, 256 * MIB)];
        let v = assess(&[card(16 * GIB, 256 * MIB, Some(ranges))]);
        assert_eq!(
            v,
            Verdict::Off {
                name: "Card".into(),
                visible: 256 * MIB,
                above_4g: Some(true)
            }
        );
        assert!(v.warning().unwrap().contains("Above 4G Decoding is on"));
    }

    #[test]
    fn both_off() {
        let ranges = vec![(0xf000_0000, 16 * MIB), (0xe000_0000, 256 * MIB)];
        let v = assess(&[card(16 * GIB, 256 * MIB, Some(ranges))]);
        assert!(matches!(
            v,
            Verdict::Off {
                above_4g: Some(false),
                ..
            }
        ));
        assert!(v.warning().unwrap().contains("both look off"));
    }

    #[test]
    fn off_without_ranges() {
        let v = assess(&[card(8 * GIB, 256 * MIB, None)]);
        assert!(matches!(v, Verdict::Off { above_4g: None, .. }));
    }

    /// This PC's cards and verdict (Vulkan and Windows; run by hand with
    /// `--ignored --nocapture`).
    #[cfg(windows)]
    #[test]
    #[ignore = "reads this PC's cards"]
    fn this_pc() {
        let cards = cards();
        println!("{cards:#x?}");
        let v = assess(&cards.unwrap_or_default());
        println!("{v:?}\n{:?}\n{:?}", v.badge(), v.warning());
    }

    #[test]
    fn integrated_only_is_unknown() {
        let v = assess(&[card(0, 512 * MIB, None)]);
        assert!(matches!(v, Verdict::Unknown(_)));
        assert_eq!(v.badge(), None);
    }
}
