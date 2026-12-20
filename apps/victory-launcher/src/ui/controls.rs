//! The Controls tab: generic HID pads, and the keyboard and mouse bindings
//! file (opened in Notepad to change; shown here as it is).

use rune::{El, col, row, text};

use crate::app::{self, App, Tone};
use crate::theme::ty;

use super::icons;
use super::widgets::{
    Btn, Look, act, badge, button, path_line, section, setting, slab, toggle_row, well,
};

pub fn page(s: &App, l: &Look) -> El {
    col().gap(18.0).child(devices(s, l)).child(bindings(s, l))
}

fn devices(s: &App, l: &Look) -> El {
    let rows = vec![
        toggle_row(
            "hid-pads",
            "Generic HID controllers",
            "Enables non-XInput controllers, flight sticks, and wheels. Turn off if a device interferes with keyboard input.",
            s.s.generic_hid_pads,
            |s| s.s.generic_hid_pads = !s.s.generic_hid_pads,
        ),
        setting(
            "bindings-row",
            "Keyboard & mouse bindings",
            "Opens %LOCALAPPDATA%\\victory\\bindings.ini in Notepad. Changes apply on next launch.",
            act(
                button(
                    "edit-bindings",
                    "Edit bindings.ini",
                    Some(&icons::EDIT),
                    Btn::Neutral,
                ),
                true,
                |s: &mut App, _| s.edit_bindings(),
            )
            .help(app::BINDINGS_NOTE),
        ),
    ];
    section(l, "controls", "Controls", None, rows)
}

/// The bindings as the game will read them.
fn bindings(s: &App, l: &Look) -> El {
    let p = l.p;
    let (tag, tone) = match &s.facts.bindings_path {
        Some(_) => ("In use", Some(Tone::Success)),
        None => ("Built-in defaults", None),
    };
    let head = row()
        .key("bindings-head")
        .w_full()
        .gap(10.0)
        .center_y()
        .child(
            text("bindings.ini")
                .key("bindings-title")
                .font(ty::TITLE)
                .color(p.text),
        )
        .child(badge("bindings-tag", tag, tone));
    let mut body = col()
        .key("bindings-body")
        .w_full()
        .padding(18.0)
        .gap(10.0)
        .child(head);
    if let Some(path) = &s.facts.bindings_path {
        body = body.child(path_line("bindings-path", path.display().to_string()));
    }
    // The whole file: the page scrolls, not a box in it.
    body = body.child(well(
        "bindings-well",
        col().key("bindings-scroll").w_full().padding(12.0).child(
            text(s.facts.bindings_text.clone())
                .key("bindings-text")
                .w_full()
                .font(ty::MONO)
                .color(p.text_secondary)
                .wrap()
                .selectable(true),
        ),
    ));
    col()
        .key("bindings")
        .w_full()
        .gap(8.0)
        .child(
            row()
                .key("head")
                .w_full()
                .min_h(20.0)
                .px(2.0)
                .center_y()
                .child(
                    text("Current bindings")
                        .key("title")
                        .font(ty::SECTION)
                        .color(p.text_secondary),
                ),
        )
        .child(slab(l, "bindings-card", body))
}
