//! The backend's error type.
//!
//! Device loss is not an ordinary error: the first `ERROR_DEVICE_LOST` from
//! any call goes to [`crate::sync::lost`] (hard seam, vk-lead), which
//! records what was in flight and stops every queue; callers only see
//! [`Error::DeviceLost`] afterwards.

use ash::vk;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A Vulkan call failed (not device loss).
    Vk(&'static str, vk::Result),
    /// The device is lost; nothing more runs.
    DeviceLost,
    /// The card or driver lacks something the backend needs.
    Unsupported(&'static str),
    /// Out of a fixed-size resource (heap slots, arena space): the caller
    /// reports it, never silently drops work.
    Exhausted(&'static str),
    /// Anything else, with its reason.
    Other(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Wraps a failed call: `ERROR_DEVICE_LOST` becomes [`Error::DeviceLost`]
    /// (after [`crate::sync::lost`] has seen it).
    pub fn vk(call: &'static str, r: vk::Result) -> Error {
        if r == vk::Result::ERROR_DEVICE_LOST {
            crate::sync::lost(call);
            Error::DeviceLost
        } else {
            Error::Vk(call, r)
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Vk(call, r) => write!(f, "{call}: {r}"),
            Error::DeviceLost => f.write_str("device lost"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::Exhausted(what) => write!(f, "out of {what}"),
            Error::Other(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}
