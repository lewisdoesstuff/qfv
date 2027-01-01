//! The Mods tab: master toggle (`VICTORY_MODS=0`), folder & refresh actions,
//! and per-mod inspection and enable/disable toggles (`VICTORY_MODS_DISABLED`).

use rune::{Align, Color, El, col, row, spacer, text};

use crate::app::{App, Tone};
use crate::mods_scan::{DiscoveredMod, ModKind};
use crate::theme::{Pal, mat, mk, ty};

use super::icons;
use super::widgets::{
    self, Btn, Look, act, badge, button, note, path_line, section, toggle, toggle_row, well,
};

pub fn page(s: &App, l: &Look) -> El {
    col().gap(18.0).child(controls(s, l)).child(mod_list(s, l))
}

fn summary_counts(s: &App) -> (usize, usize, usize) {
    let mut active = 0usize;
    let mut disabled = 0usize;
    let mut blocked = 0usize;
    for m in &s.facts.mods {
        if m.kind.is_blocked() {
            blocked += 1;
        } else if s.s.mods_enabled && !s.s.is_mod_disabled(&m.filename_lower) {
            active += 1;
        } else {
            disabled += 1;
        }
    }
    (active, disabled, blocked)
}

fn summary_text(s: &App) -> (String, Option<Tone>) {
    if !s.s.mods_enabled {
        return ("Mods disabled".into(), None);
    }
    if s.facts.mods.is_empty() {
        return ("No mods installed".into(), None);
    }
    let (active, disabled, blocked) = summary_counts(s);
    let mut parts = Vec::new();
    parts.push(format!("{active} active"));
    if disabled > 0 {
        parts.push(format!("{disabled} disabled"));
    }
    if blocked > 0 {
        parts.push(format!("{blocked} blocked"));
    }
    let tone = if active > 0 {
        Some(Tone::Success)
    } else if blocked > 0 {
        Some(Tone::Warning)
    } else {
        None
    };
    (parts.join(", "), tone)
}

fn controls(s: &App, l: &Look) -> El {
    let (summary, tone) = summary_text(s);
    let actions = row()
        .key("mods-actions")
        .w_full()
        .gap(10.0)
        .center_y()
        .flex_wrap()
        .child(act(
            button(
                "mods-open-folder",
                "Open mods/ folder",
                Some(&icons::FOLDER),
                Btn::Neutral,
            ),
            true,
            |s: &mut App, _| s.open_mods_folder(),
        ))
        .child(act(
            button(
                "mods-refresh",
                "Refresh",
                Some(&icons::REFRESH),
                Btn::Neutral,
            ),
            true,
            |s: &mut App, _| s.refresh_mods(),
        ))
        .child(spacer())
        .child(badge("mods-summary-badge", summary, tone));

    let mut action_body = col()
        .key("mods-actions-body")
        .w_full()
        .gap(8.0)
        .child(actions);
    if !s.facts.mods_dir.as_os_str().is_empty() {
        action_body = action_body.child(path_line(
            "mods-dir-path",
            s.facts.mods_dir.display().to_string(),
        ));
    }

    let rows = vec![
        toggle_row(
            "mods-enabled",
            "Enable Mods (mods/ & .asi)",
            "Loads pre-map native DLLs, runtime SDKs (ScriptHookVI / ViceHook), and .asi plugins. Automatically skipped during benchmark runs.",
            s.s.mods_enabled,
            |s| s.s.mods_enabled = !s.s.mods_enabled,
        ),
        widgets::block("mods-actions-row", action_body),
    ];
    section(l, "mods-controls", "Mods", None, rows)
}

fn mod_list(s: &App, l: &Look) -> El {
    if s.facts.mods.is_empty() {
        return section(l, "mods-list", "Installed mods", None, vec![empty_state(l)]);
    }

    let rows: Vec<El> = s
        .facts
        .mods
        .iter()
        .enumerate()
        .map(|(i, m)| mod_row(s, l, i, m))
        .collect();

    section(l, "mods-list", "Installed mods", None, rows)
}

fn empty_state(l: &Look) -> El {
    let p = l.p;
    let folder_line = |key: &str, dir: &str, what: &str| {
        row()
            .key(key)
            .w_full()
            .gap(12.0)
            .center_y()
            .child(
                text(dir)
                    .key("dir")
                    .w(156.0)
                    .font(ty::MONO)
                    .color(p.text_secondary),
            )
            .child(
                text(what)
                    .key("what")
                    .grow(1.0)
                    .shrink()
                    .font(ty::SMALL)
                    .color(p.text_tertiary)
                    .wrap(),
            )
    };
    let guide = well(
        "mods-empty-guide",
        col()
            .key("guide-rows")
            .w_full()
            .padding(12.0)
            .gap(6.0)
            .child(folder_line(
                "guide-premap",
                "mods/*.dll",
                "Pre-map native DLL mods (e.g. native_input.dll)",
            ))
            .child(folder_line(
                "guide-sdk",
                "mods/ or exe folder",
                "Runtime SDKs (ScriptHookVI.dll, ViceHook.dll)",
            ))
            .child(folder_line(
                "guide-asi",
                "mods/, scripts/",
                ".asi script plugins (also mods/shvi/plugins/)",
            )),
    );
    widgets::block(
        "mods-empty",
        col()
            .key("empty-body")
            .w_full()
            .gap(10.0)
            .child(
                text("No mods found")
                    .key("empty-title")
                    .font(ty::TITLE)
                    .color(p.text),
            )
            .child(note(
                "empty-desc",
                "Click Open mods/ folder above and drop native DLL mods, ScriptHookVI.dll, or .asi plugins into the folders below, then click Refresh.",
                p.text_tertiary,
            ))
            .child(guide),
    )
}

fn tag_pill(key: &str, label: impl Into<String>, tint: Color) -> El {
    row()
        .key(key)
        .h(20.0)
        .px(7.0)
        .radius(widgets::R_INNER)
        .center()
        .fill(tint.alpha(0.13))
        .border(1.0, tint.alpha(0.35))
        .mark(mk(mat::NONE))
        .child(
            text(label.into())
                .key("t")
                .font(ty::SMALL_STRONG)
                .color(tint),
        )
}

fn kind_color(p: &Pal, kind: ModKind) -> Color {
    match kind {
        ModKind::PreMapDll => p.accent,
        ModKind::RuntimeSdk => p.success,
        ModKind::AsiScript => p.lagoon,
        ModKind::ProxyBlocked => p.caution,
    }
}

fn mod_row(s: &App, l: &Look, idx: usize, m: &DiscoveredMod) -> El {
    let p = l.p;
    let blocked = m.kind.is_blocked();
    let enabled_indiv = !s.s.is_mod_disabled(&m.filename_lower);
    let active = !blocked && s.s.mods_enabled && enabled_indiv;

    let mut head = row()
        .key("head")
        .w_full()
        .gap(8.0)
        .center_y()
        .flex_wrap()
        .child(
            text(m.display_title().to_owned())
                .key("title")
                .font(ty::TITLE)
                .color(if active { p.text } else { p.text_secondary }),
        );

    if m.display_title() != m.filename {
        head = head.child(
            text(m.filename.clone())
                .key("filename")
                .font(ty::MONO)
                .color(p.text_tertiary),
        );
    }

    if let Some(ver) = &m.meta.version {
        let shown = if ver.starts_with('v') || ver.starts_with('V') {
            ver.clone()
        } else {
            format!("v{ver}")
        };
        head = head.child(
            row()
                .key("version")
                .h(20.0)
                .px(6.0)
                .radius(widgets::R_INNER)
                .center()
                .fill(p.input)
                .border(1.0, p.card_stroke)
                .mark(mk(mat::NONE))
                .child(text(shown).key("t").font(ty::MONO).color(p.text_secondary)),
        );
    }

    head = head.child(tag_pill("phase", m.kind.label(), kind_color(p, m.kind)));

    if m.is_native_input() && active {
        head = head.child(tag_pill(
            "native-input-hint",
            "Replaces built-in KB/M & prompts",
            p.lagoon,
        ));
    }

    let mut copy = col().key("copy").grow(1.0).shrink().gap(3.0).child(head);

    if let Some(desc) = &m.meta.description {
        copy = copy.child(
            text(desc.clone())
                .key("desc")
                .font(ty::SMALL)
                .color(p.text_secondary)
                .wrap(),
        );
    }

    let mut details = Vec::new();
    if let Some(author) = &m.meta.author {
        details.push(author.clone());
    }
    details.push(m.size_display());
    details.push(m.location.clone());
    copy = copy.child(
        text(details.join("  \u{b7}  "))
            .key("meta")
            .font(ty::SMALL)
            .color(p.text_tertiary)
            .wrap(),
    );

    let control = if blocked {
        badge(
            &format!("mod-blocked-{idx}"),
            "Skipped",
            Some(Tone::Warning),
        )
    } else {
        let key_lower = m.filename_lower.clone();
        let switch_on = enabled_indiv;
        row()
            .key("control")
            .gap(10.0)
            .center_y()
            .child(
                text(if switch_on { "On" } else { "Off" })
                    .key("state")
                    .w(24.0)
                    .align(Align::End)
                    .font(ty::SMALL_STRONG)
                    .color(if active { p.text } else { p.text_tertiary }),
            )
            .child(toggle(
                &format!("mod-toggle-{idx}"),
                m.display_title(),
                switch_on,
                s.s.mods_enabled,
                move |s| s.toggle_mod(&key_lower),
            ))
    };

    row()
        .key(format!("mod-row-{idx}"))
        .w_full()
        .min_h(52.0)
        .py(10.0)
        .gap(18.0)
        .center_y()
        .child(copy)
        .child(control)
}
