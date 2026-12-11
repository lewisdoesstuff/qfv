//! A dark Windows 11 (Fluent) look: Segoe UI and Segoe Fluent Icons from
//! the system's own fonts folder (nothing bundled), the user's accent
//! colour, layered card surfaces, 4/8 px corners, and a dark title bar.

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Stroke,
    TextStyle,
};

/// Fluent's dark palette (WinUI 3 "Dark" theme resources).
pub mod color {
    use super::Color32;
    /// Window background (Mica's dark base).
    pub const BASE: Color32 = Color32::from_rgb(0x20, 0x20, 0x20);
    /// Cards (layer fill on Mica).
    pub const CARD: Color32 = Color32::from_rgb(0x2b, 0x2b, 0x2b);
    pub const CARD_STROKE: Color32 = Color32::from_rgb(0x1d, 0x1d, 0x1d);
    /// Controls at rest, hovered, pressed.
    pub const CONTROL: Color32 = Color32::from_rgb(0x37, 0x37, 0x37);
    pub const CONTROL_HOVER: Color32 = Color32::from_rgb(0x3d, 0x3d, 0x3d);
    pub const CONTROL_PRESSED: Color32 = Color32::from_rgb(0x32, 0x32, 0x32);
    pub const CONTROL_STROKE: Color32 = Color32::from_rgb(0x45, 0x45, 0x45);
    /// Text boxes' sunken fill.
    pub const INPUT: Color32 = Color32::from_rgb(0x1e, 0x1e, 0x1e);
    pub const TEXT: Color32 = Color32::from_rgb(0xff, 0xff, 0xff);
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(0xc5, 0xc5, 0xc5);
    pub const TEXT_TERTIARY: Color32 = Color32::from_rgb(0x9a, 0x9a, 0x9a);
    pub const SUCCESS: Color32 = Color32::from_rgb(0x6c, 0xcb, 0x5f);
    pub const CAUTION: Color32 = Color32::from_rgb(0xfc, 0xe1, 0x00);
    pub const CRITICAL: Color32 = Color32::from_rgb(0xff, 0x99, 0xa4);
    /// Fluent's default dark accent, when the system's can't be read.
    pub const ACCENT_DEFAULT: Color32 = Color32::from_rgb(0x60, 0xcd, 0xff);
}

/// Segoe Fluent Icons / Segoe MDL2 Assets code points.
pub mod icon {
    pub const FOLDER: &str = "\u{E838}";
    pub const PLAY: &str = "\u{E768}";
    pub const STOP: &str = "\u{E71A}";
    pub const CANCEL: &str = "\u{E711}";
    pub const COPY: &str = "\u{E8C8}";
    pub const DOCUMENT: &str = "\u{E8A5}";
    pub const CHECK: &str = "\u{E73E}";
    pub const ERROR: &str = "\u{E783}";
    pub const WARNING: &str = "\u{E7BA}";
    pub const FLASH: &str = "\u{E945}";
    pub const GAME: &str = "\u{E7FC}";
    pub const INFO: &str = "\u{E946}";
}

/// The heading family (Segoe UI Semibold), if it loaded.
pub fn strong() -> FontFamily {
    FontFamily::Name("semibold".into())
}

/// The theme as applied: whether the icon font loaded, and the accent.
#[derive(Clone, Copy)]
pub struct Theme {
    pub icons: bool,
    pub accent: Color32,
}

impl Theme {
    /// `icon` and a space before `text` when the icon font is there.
    pub fn with_icon(&self, icon: &str, text: &str) -> String {
        if self.icons {
            format!("{icon}  {text}")
        } else {
            text.to_owned()
        }
    }
}

fn system_font(names: &[&str]) -> Option<Vec<u8>> {
    let windir = std::env::var_os("WINDIR").unwrap_or_else(|| r"C:\Windows".into());
    let dir = std::path::Path::new(&windir).join("Fonts");
    names.iter().find_map(|n| std::fs::read(dir.join(n)).ok())
}

/// Sets fonts, colours and spacing; returns what it could use.
pub fn apply(ctx: &egui::Context) -> Theme {
    let mut fonts = FontDefinitions::default();
    let mut add = |name: &str, bytes: Vec<u8>, family: FontFamily, first: bool| {
        fonts.font_data.insert(
            name.to_owned(),
            std::sync::Arc::new(FontData::from_owned(bytes)),
        );
        let list = fonts.families.entry(family).or_default();
        if first {
            list.insert(0, name.to_owned());
        } else {
            list.push(name.to_owned());
        }
    };
    if let Some(regular) = system_font(&["segoeui.ttf"]) {
        add("segoe", regular, FontFamily::Proportional, true);
    }
    let semibold = system_font(&["seguisb.ttf", "segoeuib.ttf"]);
    let icons = system_font(&["SegoeIcons.ttf", "segmdl2.ttf"]);
    let have_icons = icons.is_some();
    if let Some(icons) = icons {
        add("icons", icons, FontFamily::Proportional, false);
    }
    // The heading family: semibold, then whatever Proportional has.
    let mut strong_list: Vec<String> = Vec::new();
    if let Some(sb) = semibold {
        fonts.font_data.insert(
            "segoe-sb".into(),
            std::sync::Arc::new(FontData::from_owned(sb)),
        );
        strong_list.push("segoe-sb".into());
    }
    strong_list.extend(
        fonts
            .families
            .get(&FontFamily::Proportional)
            .cloned()
            .unwrap_or_default(),
    );
    fonts.families.insert(strong(), strong_list);
    ctx.set_fonts(fonts);

    let accent = system_accent().unwrap_or(color::ACCENT_DEFAULT);
    ctx.set_visuals_of(egui::Theme::Dark, visuals(accent));
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (TextStyle::Heading, FontId::new(26.0, strong())),
            (TextStyle::Body, FontId::new(14.0, FontFamily::Proportional)),
            (
                TextStyle::Button,
                FontId::new(14.0, FontFamily::Proportional),
            ),
            (
                TextStyle::Small,
                FontId::new(12.0, FontFamily::Proportional),
            ),
            (
                TextStyle::Monospace,
                FontId::new(12.5, FontFamily::Monospace),
            ),
        ]
        .into();
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 6.0);
        style.spacing.interact_size = egui::vec2(32.0, 32.0);
        style.spacing.combo_height = 320.0;
        style.spacing.window_margin = Margin::same(12);
        style.spacing.menu_margin = Margin::same(6);
        style.spacing.slider_width = 220.0;
    });
    Theme {
        icons: have_icons,
        accent,
    }
}

fn visuals(accent: Color32) -> egui::Visuals {
    use color::*;
    let mut v = egui::Visuals::dark();
    let r4 = CornerRadius::same(4);
    v.panel_fill = BASE;
    v.window_fill = CARD;
    v.window_stroke = Stroke::new(1.0, CONTROL_STROKE);
    v.window_corner_radius = CornerRadius::same(8);
    v.menu_corner_radius = CornerRadius::same(8);
    v.extreme_bg_color = INPUT;
    v.faint_bg_color = CARD;
    v.text_edit_bg_color = Some(INPUT);
    v.hyperlink_color = accent;
    v.warn_fg_color = CAUTION;
    v.error_fg_color = CRITICAL;
    v.selection.bg_fill = accent.gamma_multiply(0.45);
    v.selection.stroke = Stroke::new(1.0, accent);
    v.slider_trailing_fill = true;
    v.collapsing_header_frame = false;
    v.indent_has_left_vline = false;

    let w = &mut v.widgets;
    w.noninteractive.bg_fill = CARD;
    w.noninteractive.weak_bg_fill = CARD;
    w.noninteractive.bg_stroke = Stroke::new(1.0, CARD_STROKE);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);
    w.noninteractive.corner_radius = r4;
    for (state, fill) in [
        (&mut w.inactive, CONTROL),
        (&mut w.hovered, CONTROL_HOVER),
        (&mut w.active, CONTROL_PRESSED),
        (&mut w.open, CONTROL_PRESSED),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::new(1.0, CONTROL_STROKE);
        state.fg_stroke = Stroke::new(1.0, TEXT);
        state.corner_radius = r4;
        state.expansion = 0.0;
    }
    w.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    w.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x50, 0x50, 0x50));
    w.active.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);
    v
}

/// The user's Windows accent colour (`HKCU\...\DWM\AccentColor`, ABGR),
/// lightened as Fluent does for dark surfaces ("Accent Light 2").
fn system_accent() -> Option<Color32> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Registry::{
            HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW,
        };
        let key: Vec<u16> = "Software\\Microsoft\\Windows\\DWM\0"
            .encode_utf16()
            .collect();
        let value: Vec<u16> = "AccentColor\0".encode_utf16().collect();
        let mut data: u32 = 0;
        let mut size = std::mem::size_of::<u32>() as u32;
        // SAFETY: a DWORD read into a DWORD-sized buffer; the strings are
        // NUL-terminated.
        let status = unsafe {
            RegGetValueW(
                HKEY_CURRENT_USER,
                key.as_ptr(),
                value.as_ptr(),
                RRF_RT_REG_DWORD,
                std::ptr::null_mut(),
                (&raw mut data).cast(),
                &mut size,
            )
        };
        if status != 0 {
            return None;
        }
        let [r, g, b, _] = data.to_le_bytes();
        Some(lighten(Color32::from_rgb(r, g, b)))
    }
    #[cfg(not(windows))]
    None
}

/// Mixes `c` toward white until it reads on dark surfaces.
pub fn lighten(c: Color32) -> Color32 {
    let luma = |c: Color32| 0.2126 * c.r() as f32 + 0.7152 * c.g() as f32 + 0.0722 * c.b() as f32;
    let mut out = c;
    let mut t = 0.0f32;
    while luma(out) < 150.0 && t < 0.8 {
        t += 0.1;
        let mix = |a: u8| (a as f32 + (255.0 - a as f32) * t).round() as u8;
        out = Color32::from_rgb(mix(c.r()), mix(c.g()), mix(c.b()));
    }
    out
}

/// Text on the accent: black or white, whichever reads.
pub fn on_accent(accent: Color32) -> Color32 {
    let luma = 0.2126 * accent.r() as f32 + 0.7152 * accent.g() as f32 + 0.0722 * accent.b() as f32;
    if luma > 140.0 {
        Color32::BLACK
    } else {
        Color32::WHITE
    }
}

/// Dark title bar, caption in the window's base colour, round corners
/// (Windows 11; older Windows ignores what it does not know).
#[cfg(windows)]
pub fn style_title_bar(frame: &eframe::Frame) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows_sys::Win32::Graphics::Dwm::DwmSetWindowAttribute;
    let Ok(handle) = frame.window_handle() else {
        return;
    };
    let RawWindowHandle::Win32(h) = handle.as_raw() else {
        return;
    };
    let hwnd = h.hwnd.get() as windows_sys::Win32::Foundation::HWND;
    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWA_CAPTION_COLOR: u32 = 35;
    const DWMWCP_ROUND: u32 = 2;
    let dark: u32 = 1;
    let base = color::BASE;
    // COLORREF: 0x00BBGGRR.
    let caption: u32 = u32::from(base.r()) | u32::from(base.g()) << 8 | u32::from(base.b()) << 16;
    for (attr, value) in [
        (DWMWA_USE_IMMERSIVE_DARK_MODE, dark),
        (DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND),
        (DWMWA_CAPTION_COLOR, caption),
    ] {
        // SAFETY: our own top-level window; a DWORD attribute of DWORD size.
        unsafe {
            DwmSetWindowAttribute(
                hwnd,
                attr,
                (&raw const value).cast(),
                std::mem::size_of::<u32>() as u32,
            );
        }
    }
}

/// A Fluent toggle switch (pill with a sliding knob) and its label.
pub fn toggle(ui: &mut egui::Ui, on: &mut bool, accent: Color32) -> egui::Response {
    let size = egui::vec2(40.0, 20.0);
    let (rect, mut response) = ui.allocate_exact_size(size, egui::Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let t = ui.ctx().animate_bool_responsive(response.id, *on);
        let hovered = response.hovered();
        let painter = ui.painter();
        let radius = rect.height() / 2.0;
        if *on {
            let fill = if hovered { lighten(accent) } else { accent };
            painter.rect_filled(rect, radius, fill);
        } else {
            painter.rect(
                rect,
                radius,
                if hovered {
                    color::CONTROL_HOVER
                } else {
                    Color32::TRANSPARENT
                },
                Stroke::new(1.0, color::TEXT_SECONDARY),
                egui::StrokeKind::Inside,
            );
        }
        let knob_r = if hovered { 7.0 } else { 6.0 };
        let x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), t);
        let knob = if *on {
            on_accent(accent)
        } else {
            color::TEXT_SECONDARY
        };
        painter.circle_filled(egui::pos2(x, rect.center().y), knob_r, knob);
    }
    response
}

/// A rounded choice button (a preset): the accent outline and tint when
/// `selected`.
pub fn pill(ui: &mut egui::Ui, text: &str, selected: bool, accent: Color32) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(
        text.to_owned(),
        TextStyle::Button.resolve(ui.style()),
        color::TEXT,
    );
    let size = galley.size() + egui::vec2(32.0, 16.0);
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let (fill, stroke, text_color) = if selected {
            (
                accent.gamma_multiply(0.3),
                Stroke::new(1.0, accent),
                color::TEXT,
            )
        } else if response.hovered() {
            (
                color::CONTROL_HOVER,
                Stroke::new(1.0, color::CONTROL_STROKE),
                color::TEXT,
            )
        } else {
            (
                color::CONTROL,
                Stroke::new(1.0, color::CONTROL_STROKE),
                color::TEXT_SECONDARY,
            )
        };
        let painter = ui.painter();
        painter.rect(rect, size.y / 2.0, fill, stroke, egui::StrokeKind::Inside);
        painter.galley(rect.center() - galley.size() / 2.0, galley, text_color);
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A page tab: semibold text, the accent underline under the open one.
pub fn tab(ui: &mut egui::Ui, text: &str, selected: bool, accent: Color32) -> egui::Response {
    let text_color = if selected {
        color::TEXT
    } else {
        color::TEXT_SECONDARY
    };
    let galley =
        ui.painter()
            .layout_no_wrap(text.to_owned(), FontId::new(15.0, strong()), text_color);
    let size = galley.size() + egui::vec2(28.0, 18.0);
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        if !selected && response.hovered() {
            painter.rect_filled(rect.shrink2(egui::vec2(0.0, 3.0)), 4.0, color::CONTROL);
        }
        painter.galley(rect.center() - galley.size() / 2.0, galley, text_color);
        if selected {
            let bar = egui::Rect::from_min_max(
                egui::pos2(rect.left() + 12.0, rect.bottom() - 3.0),
                egui::pos2(rect.right() - 12.0, rect.bottom()),
            );
            painter.rect_filled(bar, 1.5, accent);
        }
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A card: the layer fill, a hairline border, 8 px corners.
pub fn card() -> egui::Frame {
    egui::Frame::new()
        .fill(color::CARD)
        .stroke(Stroke::new(1.0, color::CARD_STROKE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(20, 16))
}

/// The filled accent button (Fluent's primary button).
pub fn accent_button(text: impl Into<egui::WidgetText>, accent: Color32) -> egui::Button<'static> {
    egui::Button::new(text.into().color(on_accent(accent)))
        .fill(accent)
        .stroke(Stroke::new(1.0, accent.gamma_multiply(0.8)))
        .corner_radius(CornerRadius::same(4))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accents_are_readable() {
        let dark_blue = Color32::from_rgb(0x00, 0x33, 0x66);
        let l = lighten(dark_blue);
        assert!(l.r() > dark_blue.r() && l.b() > dark_blue.b());
        assert_eq!(lighten(color::ACCENT_DEFAULT), color::ACCENT_DEFAULT);
        assert_eq!(on_accent(color::ACCENT_DEFAULT), Color32::BLACK);
        assert_eq!(
            on_accent(Color32::from_rgb(0x10, 0x10, 0x60)),
            Color32::WHITE
        );
    }
}
