//! The reasons a program is not translated end up in the run's log, and the
//! actiVIty bench kit reads that log for shortcuts (`fair/cuts.json`, regular
//! expressions, case ignored). Two of its patterns are plain words: `16-bit`
//! and `native 16` (lowered shader maths), which a reason that names a
//! sixteen-bit operation must not contain, or the kit reports a shortcut that
//! is not one. So the reasons spell it `sixteen-bit`.

/// The sources whose `Err("...")` reasons name sixteen-bit operations.
const SOURCES: [(&str, &str); 9] = [
    ("emit/lower/exports.rs", include_str!("lower/exports.rs")),
    ("emit/lower/inputs.rs", include_str!("lower/inputs.rs")),
    ("emit/lower/interp.rs", include_str!("lower/interp.rs")),
    ("emit/lower/valu.rs", include_str!("lower/valu.rs")),
    ("emit/lower/valu16.rs", include_str!("lower/valu16.rs")),
    (
        "emit/lower/wave_sections.rs",
        include_str!("lower/wave_sections.rs"),
    ),
    ("emit/lower/geometry.rs", include_str!("lower/geometry.rs")),
    (
        "emit/lower/memory_ops.rs",
        include_str!("lower/memory_ops.rs"),
    ),
    ("emit/intersect.rs", include_str!("intersect.rs")),
];

/// The rest of the lowering: no reason there names a sixteen-bit operation today, and none
/// may do so in the kit's words.
const OTHER_SOURCES: [(&str, &str); 13] = [
    ("emit/lower.rs", include_str!("lower.rs")),
    ("emit/lower/arith.rs", include_str!("lower/arith.rs")),
    ("emit/lower/compare.rs", include_str!("lower/compare.rs")),
    (
        "emit/lower/cross_lane.rs",
        include_str!("lower/cross_lane.rs"),
    ),
    ("emit/lower/flow.rs", include_str!("lower/flow.rs")),
    ("emit/lower/handles.rs", include_str!("lower/handles.rs")),
    ("emit/lower/integer.rs", include_str!("lower/integer.rs")),
    ("emit/lower/lds.rs", include_str!("lower/lds.rs")),
    ("emit/lower/regions.rs", include_str!("lower/regions.rs")),
    ("emit/lower/scalar.rs", include_str!("lower/scalar.rs")),
    ("emit/lower/settings.rs", include_str!("lower/settings.rs")),
    ("emit/lower/smem.rs", include_str!("lower/smem.rs")),
    ("emit/lower/values.rs", include_str!("lower/values.rs")),
];

/// The words a log line must not hold, as the kit's patterns would find them
/// (lower case): `16-bit`, `native 16`, and `SHADER_OPT=` followed by 1 to 9.
fn cut_word(line: &str) -> Option<&'static str> {
    let l = line.to_ascii_lowercase();
    if l.contains("16-bit") {
        return Some("16-bit");
    }
    if l.contains("native 16") {
        return Some("native 16");
    }
    let mut rest = l.as_str();
    while let Some(at) = rest.find("shader_opt=") {
        rest = &rest[at + "shader_opt=".len()..];
        if rest.starts_with(|c: char| ('1'..='9').contains(&c)) {
            return Some("SHADER_OPT=n");
        }
    }
    None
}

/// The code of a source line: no comment (a `//` that is not in a string).
fn code(line: &str) -> &str {
    let mut in_string = false;
    let mut prev = ' ';
    for (i, c) in line.char_indices() {
        match c {
            '"' if prev != '\\' => in_string = !in_string,
            '/' if !in_string && prev == '/' => return &line[..i - 1],
            _ => {}
        }
        prev = c;
    }
    line
}

#[test]
fn the_kits_words_are_found() {
    for (line, word) in [
        ("a 16-bit input", Some("16-bit")),
        ("A 16-BIT input", Some("16-bit")),
        ("a native 16 path", Some("native 16")),
        ("VICTORY_SHADER_OPT=1 on", Some("SHADER_OPT=n")),
        ("shader_opt=0 shader_opt=3", Some("SHADER_OPT=n")),
        ("shader_opt=0", None),
        ("shader-opt=1", None),
        ("a sixteen-bit input", None),
        ("a 32-bit input", None),
        ("a native sixteen path", None),
        ("a 116 bit input", None),
    ] {
        assert_eq!(cut_word(line), word, "{line}");
    }
    assert_eq!(code("let a = 1; // 16-bit"), "let a = 1; ");
    assert_eq!(code("x(\"a // 16-bit\")"), "x(\"a // 16-bit\")");
    assert_eq!(code("// 16-bit"), "");
}

#[test]
fn no_reason_names_sixteen_bit_in_the_kits_words() {
    let mut found = Vec::new();
    for (name, text) in SOURCES.into_iter().chain(OTHER_SOURCES) {
        for (n, line) in text.lines().enumerate() {
            let line = code(line);
            // Only what is in a string reaches a log.
            if !line.contains('"') {
                continue;
            }
            if let Some(word) = cut_word(line) {
                found.push(format!("{name}:{}: {word}: {}", n + 1, line.trim()));
            }
        }
    }
    assert!(
        found.is_empty(),
        "the kit would count these as shortcuts:\n{}",
        found.join("\n")
    );
}

#[test]
fn the_reasons_still_say_what_is_not_translated() {
    // The words changed, not the reasons.
    for (name, text) in SOURCES {
        let n = text.matches("sixteen-bit").count();
        assert!(n > 0, "{name} has no `sixteen-bit` reason");
    }
}
