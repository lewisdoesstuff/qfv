//! The card a backend would run on, named without making a device: for
//! `victory warm`'s stamp (`victory-gpu`'s `pipeline::warm_stamp`), which
//! must tell whether the driver's pipeline cache was made by this driver on
//! this card. Only an instance is made (no device, no queue, no memory), so
//! it is cheap and safe beside a running game.

use ash::vk;

/// One physical device as [`card`] reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub discrete: bool,
    /// The driver's own version number (its encoding is the vendor's).
    pub driver: u32,
    /// `pipelineCacheUUID`: a blob made under another one is not loaded.
    pub cache_uuid: [u8; 16],
    /// `deviceUUID` (Vulkan 1.1).
    pub device_uuid: [u8; 16],
}

impl Card {
    /// One line naming the card and what keys its pipeline cache.
    pub fn line(&self) -> String {
        format!(
            "{} {:04x}:{:04x} driver {:#x} device {} cache {}",
            self.name,
            self.vendor,
            self.device,
            self.driver,
            hex(&self.device_uuid),
            hex(&self.cache_uuid)
        )
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The device the backend picks among `cards`: the first discrete one, else
/// the first (`device::Device::new`'s rule).
pub fn pick(cards: &[Card]) -> Option<&Card> {
    cards.iter().find(|c| c.discrete).or_else(|| cards.first())
}

/// The card the backend would run on and its driver.
pub fn card() -> Result<Card, String> {
    let entry = crate::device::loader()?;
    let app = vk::ApplicationInfo::default()
        .application_name(c"victory-identity")
        .api_version(vk::make_api_version(0, 1, 1, 0));
    let ici = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: valid create info; the instance is destroyed below.
    let instance =
        unsafe { entry.create_instance(&ici, None) }.map_err(|e| format!("instance: {e}"))?;
    let cards = read_cards(&instance);
    // SAFETY: made above; nothing made from it is alive.
    unsafe { instance.destroy_instance(None) };
    let cards = cards?;
    pick(&cards)
        .cloned()
        .ok_or_else(|| "no Vulkan device".into())
}

fn read_cards(instance: &ash::Instance) -> Result<Vec<Card>, String> {
    // SAFETY: plain queries on a live instance.
    let pdevs = unsafe { instance.enumerate_physical_devices() }.map_err(|e| e.to_string())?;
    Ok(pdevs
        .iter()
        .map(|&p| {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            // SAFETY: a valid chain of out structures.
            unsafe { instance.get_physical_device_properties2(p, &mut props2) };
            let props = props2.properties;
            Card {
                name: props
                    .device_name_as_c_str()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                vendor: props.vendor_id,
                device: props.device_id,
                discrete: props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                driver: props.driver_version,
                cache_uuid: props.pipeline_cache_uuid,
                device_uuid: id.device_uuid,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(name: &str, discrete: bool) -> Card {
        Card {
            name: name.into(),
            vendor: 0x10de,
            device: 0x2c05,
            discrete,
            driver: 0x9a4c_0000,
            cache_uuid: [7; 16],
            device_uuid: [1; 16],
        }
    }

    #[test]
    fn the_first_discrete_card_is_picked() {
        let cards = [card("igpu", false), card("a", true), card("b", true)];
        assert_eq!(pick(&cards).map(|c| c.name.as_str()), Some("a"));
        let only = [card("igpu", false)];
        assert_eq!(pick(&only).map(|c| c.name.as_str()), Some("igpu"));
        assert_eq!(pick(&[]), None);
    }

    #[test]
    fn the_line_names_driver_and_cache() {
        let l = card("RTX", true).line();
        assert!(
            l.starts_with("RTX 10de:2c05 driver 0x9a4c0000 device "),
            "{l}"
        );
        assert!(l.ends_with(&"07".repeat(16)), "{l}");
    }
}
