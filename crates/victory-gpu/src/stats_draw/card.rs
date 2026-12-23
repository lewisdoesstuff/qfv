//! The card and the pill, drawn from a snapshot of the numbers.

use super::*;

/// The card's rim and corners.
fn draw_frame(c: &mut Canvas, sh: &Shape, accent: Option<Px>) {
    let (w, h) = (sh.layout.width(), sh.height);
    c.rect(0, 0, w, h, colour::CARD);
    // The accent, inside the border: from where the border's run on each
    // row ends.
    if let Some(a) = accent {
        for y in 1..=sh.layout.accent() {
            let edge = sh.inset_at(y).max(sh.inset_at(y - 1)) + 1;
            if w > 2 * edge {
                c.rect(i64::from(edge), i64::from(y), w - 2 * edge, 1, a);
            }
        }
    }
    // The border: the top and bottom rows between the corners, and on each
    // row a run from its inset to the one of the row nearer the edge, so the
    // corner has no gaps.
    for y in 0..h {
        let near = y.min(h - 1 - y);
        let a = sh.inset_at(y);
        if near == 0 {
            c.rect(
                i64::from(a),
                i64::from(y),
                w.saturating_sub(2 * a),
                1,
                colour::BORDER,
            );
            continue;
        }
        let toward = if y == near { y - 1 } else { y + 1 };
        let b = sh.inset_at(toward).max(a);
        c.rect(i64::from(a), i64::from(y), b - a + 1, 1, colour::BORDER);
        c.rect(
            i64::from(w - 1 - b),
            i64::from(y),
            b - a + 1,
            1,
            colour::BORDER,
        );
    }
}

/// The card's status text at its level, from `snap`, for the pill.
pub(super) fn draw_pill(c: &mut Canvas, sh: &Shape, snap: &Snap) {
    let l = &sh.layout;
    let t = l.scale;
    let g = |f: F| snap[f as usize];
    let known = g(F::Ms) > 0.0;
    draw_frame(c, sh, None);
    let (x, y) = (i64::from(l.left()), i64::from(l.top()));
    let dot = if known {
        health(g(F::Fps))
    } else {
        colour::LABEL
    };
    for (row, bits) in DOT.into_iter().enumerate() {
        c.dots(
            x,
            y + (row as i64 + 1) * i64::from(t),
            u32::from(bits),
            5,
            t,
            dot,
        );
    }
    let text_x = x + 8 * i64::from(t);
    let cell = |col: u32| text_x + i64::from(col * CELL_D * t);
    let (fps, ms) = if known {
        (format!("{:.1}", g(F::Fps)), format!("{:.1}", g(F::Ms)))
    } else {
        ("--".to_string(), "--".to_string())
    };
    // Nine characters of room for each: the number and its unit.
    let (fps, ms) = (clip(&fps, 5), clip(&ms, 6));
    let n = fps.chars().count() as u32;
    c.text(
        cell(0),
        y,
        fps,
        t,
        if known { colour::VALUE } else { colour::LABEL },
    );
    c.text(cell(n + 1), y, "FPS", t, colour::LABEL);
    // The rule between them.
    let rule = (t / 2).max(1);
    c.rect(cell(10) + i64::from(2 * t), y, rule, 7 * t, colour::HINT);
    let n = ms.chars().count() as u32;
    c.text(
        cell(12),
        y,
        ms,
        t,
        if known { colour::VALUE } else { colour::LABEL },
    );
    c.text(cell(12 + n + 1), y, "MS", t, colour::LABEL);
    // The pipelines compiling, after the text, while there are any (the
    // pill is as wide as that needs: `Layout::pipes`).
    if l.pipes > 0
        && let Some(n) = pipes_count(g(F::PipesBusy))
    {
        c.text(
            cell(PILL_CELLS + PIPES_GAP_CELLS),
            y,
            "PIPES",
            t,
            colour::LABEL,
        );
        let at = PILL_CELLS + PIPES_GAP_CELLS + PIPES_LABEL_CELLS;
        c.text(cell(at), y, &n.to_string(), t, colour::AMBER);
    }
}

/// A frame size as the card prints it: `1440P` for a 16 by 9 one, else
/// `WIDTHXHEIGHT`.
pub(super) fn size_text(w: u32, h: u32) -> String {
    if u64::from(w) * 9 == u64::from(h) * 16 {
        format!("{h}P")
    } else {
        format!("{w}X{h}")
    }
}

/// The `RES` text and its colour: the render size, and `->` the presented
/// one when they differ (`1440P -> 2160P`); `--` when not known.
pub(super) fn res_text(snap: &Snap) -> (String, Px) {
    let ((iw, ih), (ow, oh)) = (
        stats::unpack(snap[F::ResIn as usize]),
        stats::unpack(snap[F::ResOut as usize]),
    );
    match (iw != 0, ow != 0) {
        (true, true) if (iw, ih) != (ow, oh) => (
            format!("{} -> {}", size_text(iw, ih), size_text(ow, oh)),
            colour::VALUE,
        ),
        (true, _) => (size_text(iw, ih), colour::VALUE),
        (false, true) => (size_text(ow, oh), colour::VALUE),
        (false, false) => ("--".to_string(), colour::LABEL),
    }
}

/// How full the card's memory is, 0 to 1 (0 when the budget is not known).
pub(super) fn vram_full(snap: &Snap) -> f64 {
    let (used, budget) = (snap[F::VramUsedMb as usize], snap[F::VramBudgetMb as usize]);
    if budget > 0.0 {
        (used / budget).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// The card's memory near its budget is what lost the device in runs 277
/// and 279 (90 and 92 hundredths of it).
pub(super) fn vram_tone(full: f64) -> Px {
    match full {
        f if f >= 0.95 => colour::CORAL,
        f if f >= 0.85 => colour::AMBER,
        _ => colour::VALUE,
    }
}

/// The PC's free RAM turns amber under 1.5 GB and coral under 0.75 (0 is
/// "not known").
pub(super) fn free_tone(free_mb: f64) -> Px {
    match free_mb {
        f if f <= 0.0 || f.is_nan() => colour::VALUE,
        f if f < 768.0 => colour::CORAL,
        f if f < 1536.0 => colour::AMBER,
        _ => colour::VALUE,
    }
}

/// Pixels a chip with `text` is wide, for dots of `t`: the text, and three
/// dots of room at each side.
fn chip_w(text: &str, t: u32) -> u32 {
    (text.chars().count() as u32 * CELL_D + 5) * t
}

/// A chip (a small tinted label) with `text` at (`x`, `y`) and its colour
/// `fg`; the x it ends at.
fn chip(c: &mut Canvas, x: i64, y: i64, text: &str, t: u32, fg: Px) -> i64 {
    let (w, h) = (chip_w(text, t), CHIP_D * t);
    c.rect(x, y, w, h, mix(colour::CARD, fg, 96));
    c.rect(
        x + 1,
        y + 1,
        w.saturating_sub(2),
        h - 2,
        mix(colour::CARD, fg, 34),
    );
    c.glyphs(x + i64::from(3 * t), y + i64::from(t), text, t, fg);
    x + i64::from(w)
}

/// Character column of the medium card's right group: its label; its numbers
/// end at [`R_END`] and its unit is at [`R_UNIT`], as the full card's.
const M_LABEL: u32 = 16;

/// Everything of the card but the graph's bars, from `snap` and the A/B
/// lines `ab`; the graph's rows have what is behind the bars.
pub(super) fn draw_card(c: &mut Canvas, sh: &Shape, snap: &Snap, ab: &[Line]) {
    let l = &sh.layout;
    let t = l.scale;
    let g = |f: F| snap[f as usize];
    let known = g(F::Ms) > 0.0;
    let hc = if known {
        health(g(F::Fps))
    } else {
        colour::LABEL
    };
    draw_frame(c, sh, Some(hc));
    for (item, y) in l.rows() {
        match item {
            Headline => {
                let fps = if known {
                    format!("{:.1}", g(F::Fps))
                } else {
                    "--".to_string()
                };
                // Room for "999.9" before the figures beside it.
                let fps = clip(&fps, 5);
                let end = c.text(i64::from(l.left()), i64::from(y), fps, 2 * t, hc);
                // The unit sits on the number's baseline.
                c.text(
                    end + i64::from(3 * t),
                    i64::from(y + 7 * t),
                    "FPS",
                    t,
                    colour::LABEL,
                );
                let ms = if known {
                    format!("{:.1}", g(F::Ms))
                } else {
                    "--".into()
                };
                let low = if g(F::P99Ms) > 0.0 {
                    format!("{:.1}", 1000.0 / g(F::P99Ms))
                } else {
                    "--".into()
                };
                put(c, l, y, R_LABEL, "MS/F", colour::LABEL);
                put_num(c, l, y, R_END, &ms, colour::VALUE);
                put(c, l, y, R_UNIT, "MS", colour::LABEL);
                put(c, l, y + 8 * t, R_LABEL, "1% LOW", colour::LABEL);
                put_num(c, l, y + 8 * t, R_END, &low, colour::VALUE);
            }
            Peak => pair(
                c,
                l,
                y,
                ("P99", &format!("{:.1}", g(F::P99Ms)), "MS"),
                Some(("MAX", &format!("{:.1}", g(F::MaxMs)), "MS")),
                colour::VALUE,
            ),
            Hitch => {
                // Frames over 50 ms and over 100 ms among those of the last
                // 10 s: amber and coral when there are any.
                let (slow, spike) = (g(F::Hitch50), g(F::Hitch100));
                let tone = |n: f64, hot: Px| if n > 0.0 { hot } else { colour::VALUE };
                put(c, l, y, 0, "HITCH", colour::LABEL);
                put(c, l, y, 6, ">50MS", colour::LABEL);
                put_num(
                    c,
                    l,
                    y,
                    14,
                    &format!("{slow:.0}"),
                    tone(slow, colour::AMBER),
                );
                put(c, l, y, R_LABEL, ">100MS", colour::LABEL);
                put_num(
                    c,
                    l,
                    y,
                    R_END,
                    &format!("{spike:.0}"),
                    tone(spike, colour::CORAL),
                );
            }
            Rule => c.rect(
                i64::from(l.left()),
                i64::from(y),
                INNER_D * t,
                1,
                colour::RULE,
            ),
            GraphHead => {
                put(c, l, y, 0, "FRAME TIME", colour::LABEL);
                let scale = format!("0-{} MS", stats::ms_label(g(F::GraphMaxUs)));
                put_num(c, l, y, stats::COLS, &scale, colour::LABEL);
            }
            Graph => draw_graph_back(c, sh, y, g(F::GraphMaxUs) as u32),
            Badges => {
                // The console and ray tracing, as chips.
                let (y, gap) = (i64::from(y), i64::from(3 * t));
                let console = if g(F::SeriesS) > 0.5 {
                    "SERIES S"
                } else {
                    "SERIES X"
                };
                let x = chip(c, i64::from(l.left()), y, console, t, colour::SKY) + gap;
                let (rt, tone) = if g(F::RtOn) > 0.5 {
                    ("RT ON", colour::GOOD)
                } else {
                    ("RT OFF", colour::LABEL)
                };
                chip(c, x, y, rt, t, tone);
            }
            Res => {
                let (text, tone) = res_text(snap);
                put(c, l, y, 0, "RES", colour::LABEL);
                // The medium card's size does not change, so the pipelines
                // compiling take the right end of this row while there are
                // any (`PIPES 3`), and the size text gives way to them.
                let pipes = if l.level == 2 {
                    pipes_count(g(F::PipesBusy)).map(|n| n.to_string())
                } else {
                    None
                };
                match pipes {
                    Some(num) => {
                        let start = stats::COLS - PIPES_LABEL_CELLS - num.len() as u32;
                        put(c, l, y, L_TEXT, clip(&text, start - 1 - L_TEXT), tone);
                        put(c, l, y, start, "PIPES", colour::LABEL);
                        put_num(c, l, y, stats::COLS, &num, colour::AMBER);
                    }
                    None => put(c, l, y, L_TEXT, &text, tone),
                }
            }
            Section(n) => {
                let name = SECTIONS[usize::from(n).min(SECTIONS.len() - 1)];
                let (y, tone) = (y + 2 * t, mix(colour::SKY, colour::CARD, 150));
                let end = c.text(i64::from(l.left()), i64::from(y), name, t, tone);
                // A rule runs on from the name to the card's text edge.
                let from = end + i64::from(4 * t);
                let right = i64::from(l.left() + INNER_D * t);
                if right > from {
                    c.rect(
                        from,
                        i64::from(y + 3 * t),
                        (right - from) as u32,
                        1,
                        colour::RULE,
                    );
                }
            }
            Gpu => pair(
                c,
                l,
                y,
                ("GPU", &format!("{:.0}%", g(F::GpuBusy)), "BUSY"),
                Some(("WAIT", &format!("{:.1}", g(F::WaitMs)), "MS")),
                colour::VALUE,
            ),
            Cpu => pair(
                c,
                l,
                y,
                ("CPU", &format!("{:.1}", g(F::Cores)), "CORES"),
                Some(("PREP", &format!("{:.1}", g(F::PrepMs)), "MS")),
                colour::VALUE,
            ),
            Queue => {
                // Of each frame, the time the card had work of ours queued,
                // and the time it had none (the CPU's or the title's wait).
                let busy = (g(F::GpuBusy) / 100.0).clamp(0.0, 1.0);
                let queued = g(F::Ms).max(0.0) * busy;
                let idle = g(F::Ms).max(0.0) - queued;
                let tone = if known && idle >= 0.5 * g(F::Ms) {
                    colour::AMBER
                } else {
                    colour::VALUE
                };
                put(c, l, y, 0, "QUEUED", colour::LABEL);
                put_num(c, l, y, 11, &format!("{queued:.1}"), colour::VALUE);
                put(c, l, y, 12, "MS", colour::LABEL);
                put(c, l, y, R_LABEL, "IDLE", colour::LABEL);
                put_num(c, l, y, R_END, &format!("{idle:.1}"), tone);
                put(c, l, y, R_UNIT, "MS", colour::LABEL);
            }
            Work => pair(
                c,
                l,
                y,
                ("DRAWS", &format!("{:.0}", g(F::Draws)), "/F"),
                Some(("DISP", &format!("{:.0}", g(F::Dispatches)), "/F")),
                colour::VALUE,
            ),
            Pipes => {
                let busy = g(F::PipesBusy);
                let tone = if busy > 0.5 {
                    colour::AMBER
                } else {
                    colour::VALUE
                };
                pair(
                    c,
                    l,
                    y,
                    ("PIPES", &format!("{busy:.0}"), "COMP"),
                    Some(("BUILT", &format!("{:.0}", g(F::PipesBuilt)), "")),
                    tone,
                );
            }
            Io => {
                put(c, l, y, 0, "IO", colour::LABEL);
                put_num(
                    c,
                    l,
                    y,
                    L_END,
                    &format!("{:.1}", g(F::IoMbs)),
                    colour::VALUE,
                );
                put(c, l, y, L_UNIT, "MB/S", colour::LABEL);
                put(c, l, y, R_LABEL, "TEX", colour::LABEL);
                put_num(c, l, y, 26, &format!("{:.1}", g(F::TexMbs)), colour::VALUE);
                put(c, l, y, 27, "MB/S", colour::LABEL);
            }
            Mem => pair(
                c,
                l,
                y,
                ("RAM", &stats::gb(g(F::RamMb)), "GB"),
                Some(("COMMIT", &stats::gb(g(F::CommitMb)), "GB")),
                colour::VALUE,
            ),
            Free => pair(
                c,
                l,
                y,
                ("FREE", &stats::gb(g(F::FreeMb)), "GB"),
                Some(("SHARED", &stats::gb(g(F::SharedMb)), "GB")),
                free_tone(g(F::FreeMb)),
            ),
            Vram => {
                let full = vram_full(snap);
                let tone = vram_tone(full);
                let used = format!(
                    "{}/{}",
                    stats::gb(g(F::VramUsedMb)),
                    stats::gb(g(F::VramBudgetMb))
                );
                put(c, l, y, 0, "VRAM", colour::LABEL);
                put(c, l, y, L_TEXT, &used, tone);
                put(
                    c,
                    l,
                    y,
                    L_TEXT + used.chars().count() as u32 + 1,
                    "GB",
                    colour::LABEL,
                );
                // How full it is, as a bar over the right group's columns.
                let x = cell_x(l, R_LABEL);
                let w = ((stats::COLS - R_LABEL) * CELL_D - 1) * t;
                let fill = (full * f64::from(w)).round() as u32;
                let bar = if tone == colour::VALUE {
                    colour::SKY
                } else {
                    tone
                };
                c.rect(x, i64::from(y + 2 * t), w, 3 * t, colour::RULE);
                c.rect(x, i64::from(y + 2 * t), fill, 3 * t, bar);
            }
            MedGpu => {
                put(c, l, y, 0, "GPU", colour::LABEL);
                put_num(c, l, y, 8, &format!("{:.0}%", g(F::GpuBusy)), colour::VALUE);
                put(c, l, y, 9, "BUSY", colour::LABEL);
                let used = format!(
                    "{}/{}",
                    stats::gb(g(F::VramUsedMb)),
                    stats::gb(g(F::VramBudgetMb))
                );
                put(c, l, y, M_LABEL, "VRAM", colour::LABEL);
                put_num(c, l, y, R_END, &used, vram_tone(vram_full(snap)));
                put(c, l, y, R_UNIT, "GB", colour::LABEL);
            }
            MedCpu => {
                put(c, l, y, 0, "CPU", colour::LABEL);
                put_num(c, l, y, 8, &format!("{:.1}", g(F::Cores)), colour::VALUE);
                put(c, l, y, 9, "CORES", colour::LABEL);
                put(c, l, y, M_LABEL, "RAM", colour::LABEL);
                put_num(c, l, y, R_END, &stats::gb(g(F::RamMb)), colour::VALUE);
                put(c, l, y, R_UNIT, "GB", colour::LABEL);
            }
            Ab(n) => {
                if let Some(line) = ab.get(usize::from(n)) {
                    let tone = match line.tone {
                        Tone::On => colour::GOOD,
                        Tone::Off => colour::AMBER,
                        Tone::Dim => colour::LABEL,
                    };
                    put(c, l, y, 0, &line.text, tone);
                }
            }
            Hint => {
                if let Some((rec, segs, secs, wps)) = crate::bench::record_status() {
                    if rec {
                        put(
                            c,
                            l,
                            y,
                            0,
                            &format!("F9 STOP  REC {secs}S {wps}WP"),
                            colour::CORAL,
                        );
                    } else if segs > 0 {
                        put(
                            c,
                            l,
                            y,
                            0,
                            &format!("F9 REC  {segs} SEG SAVED"),
                            colour::GOOD,
                        );
                    } else {
                        put(c, l, y, 0, "F9 REC ROUTE  F8 HIDE", colour::SKY);
                    }
                } else {
                    put(c, l, y, 0, "F8 HIDE  SHIFT+F8 DETAIL", colour::HINT);
                }
            }
        }
    }
}
