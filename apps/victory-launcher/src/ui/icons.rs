//! The launcher's own icons, drawn on a 16 point grid with a 1.5 point
//! round stroke.

use rune::Icon;

macro_rules! stroke {
    ($name:ident, $id:literal, $body:literal) => {
        pub static $name: Icon = Icon {
            name: $id,
            view: 16.0,
            body: concat!(
                r#"<g fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">"#,
                $body,
                "</g>"
            ),
        };
    };
}

macro_rules! solid {
    ($name:ident, $id:literal, $body:literal) => {
        pub static $name: Icon = Icon {
            name: $id,
            view: 16.0,
            body: concat!(r#"<g fill="currentColor">"#, $body, "</g>"),
        };
    };
}

solid!(
    PLAY,
    "qfv-play",
    r#"<path d="M4.6 2.6v10.8a.6.6 0 0 0 .92.5l8.4-5.4a.6.6 0 0 0 0-1L5.52 2.1a.6.6 0 0 0-.92.5Z"/>"#
);
solid!(
    STOP,
    "qfv-stop",
    r#"<rect x="3.5" y="3.5" width="9" height="9" rx="1.6"/>"#
);
solid!(
    BOLT,
    "qfv-bolt",
    r#"<path d="M9.3 1.4 3.4 8.9a.4.4 0 0 0 .32.65H7.2l-.9 4.9a.3.3 0 0 0 .54.24l5.8-7.6a.4.4 0 0 0-.32-.64H8.9l.94-4.8a.3.3 0 0 0-.54-.25Z"/>"#
);
stroke!(
    FOLDER,
    "qfv-folder",
    r#"<path d="M1.75 4.25c0-.83.67-1.5 1.5-1.5h2.6l1.5 1.75h5.4c.83 0 1.5.67 1.5 1.5v5.75c0 .83-.67 1.5-1.5 1.5h-9.5c-.83 0-1.5-.67-1.5-1.5V4.25Z"/>"#
);
stroke!(
    COPY,
    "qfv-copy",
    r#"<rect x="5.25" y="5.25" width="8.5" height="8.5" rx="1.6"/><path d="M10.75 5.25V3.75c0-.83-.67-1.5-1.5-1.5h-5.5c-.83 0-1.5.67-1.5 1.5v5.5c0 .83.67 1.5 1.5 1.5h1.5"/>"#
);
stroke!(
    DOCUMENT,
    "qfv-document",
    r#"<path d="M4.25 1.75h4.9l3.6 3.6v7.4c0 .83-.67 1.5-1.5 1.5h-7c-.83 0-1.5-.67-1.5-1.5v-9.5c0-.83.67-1.5 1.5-1.5Z"/><path d="M9 2v3.5h3.5M5.5 9h5M5.5 11.5h3.2"/>"#
);
stroke!(CLOSE, "qfv-close", r#"<path d="M4 4l8 8M12 4l-8 8"/>"#);
stroke!(CHECK, "qfv-check", r#"<path d="M3 8.5l3.2 3.2L13 4.8"/>"#);
stroke!(
    WARNING,
    "qfv-warning",
    r#"<path d="M8 2.2 14.3 13a.5.5 0 0 1-.43.75H2.13A.5.5 0 0 1 1.7 13L8 2.2Z"/><path d="M8 6.5v3.2M8 11.6v.1"/>"#
);
stroke!(
    ERROR,
    "qfv-error",
    r#"<circle cx="8" cy="8" r="6.25"/><path d="M5.8 5.8l4.4 4.4M10.2 5.8l-4.4 4.4"/>"#
);
stroke!(
    INFO,
    "qfv-info",
    r#"<circle cx="8" cy="8" r="6.25"/><path d="M8 7.4v3.6M8 5v.1"/>"#
);
stroke!(
    EDIT,
    "qfv-edit",
    r#"<path d="M2.5 13.5l.6-3L10.6 3a1.4 1.4 0 0 1 2 0l.4.4a1.4 1.4 0 0 1 0 2L5.5 12.9l-3 .6ZM9.5 4.2l2.3 2.3"/>"#
);
stroke!(
    DOWNLOAD,
    "qfv-download",
    r#"<path d="M8 2.25v8M4.75 7.25 8 10.5l3.25-3.25M2.75 13.25h10.5"/>"#
);
stroke!(
    REFRESH,
    "qfv-refresh",
    r#"<path d="M13.25 8a5.25 5.25 0 1 1-1.3-3.45M13.25 2.5v2.75H10.5"/>"#
);
stroke!(
    TAB_PLAY,
    "qfv-tab-play",
    r#"<path d="M5 3.2 12.8 8 5 12.8V3.2Z"/>"#
);
stroke!(
    TAB_DISPLAY,
    "qfv-tab-display",
    r#"<rect x="2" y="2.75" width="12" height="8.5" rx="1.4"/><path d="M5.5 13.5h5M8 11.25v2.25"/>"#
);
stroke!(
    TAB_GRAPHICS,
    "qfv-tab-graphics",
    r#"<path d="M8 2.4 13.6 5.5 8 8.6 2.4 5.5 8 2.4Z"/><path d="M2.4 8.5 8 11.6l5.6-3.1"/><path d="M2.4 11.3 8 14.2l5.6-2.9"/>"#
);
stroke!(
    TAB_CONTROLS,
    "qfv-tab-controls",
    r#"<rect x="1.75" y="4.25" width="12.5" height="7.5" rx="3"/><path d="M5 6.75v2.5M3.75 8h2.5"/><circle cx="10.2" cy="7.3" r=".6" fill="currentColor" stroke="none"/><circle cx="11.7" cy="8.7" r=".6" fill="currentColor" stroke="none"/>"#
);
stroke!(
    TAB_MODS,
    "qfv-tab-mods",
    r#"<path d="M8 2 13.25 5v6L8 14 2.75 11V5L8 2Z"/><path d="M2.75 5 8 8l5.25-3M8 8v6"/>"#
);
stroke!(
    TAB_ADVANCED,
    "qfv-tab-advanced",
    r#"<path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11"/><circle cx="5.5" cy="4.5" r="1.4" fill="currentColor"/><circle cx="10.5" cy="8" r="1.4" fill="currentColor"/><circle cx="6.5" cy="11.5" r="1.4" fill="currentColor"/>"#
);

/// The wordmark's box: its width over its height.
pub const QFV_ASPECT: f32 = 1.956;

/// The wordmark: the letters Q, F and V in a brush script, as outlines.
/// They are the capitals of Kaushan Script (Copyright (c) 2011 Pablo
/// Impallari and Igino Marini, SIL Open Font License 1.1,
/// github.com/google/fonts ofl/kaushanscript), set a little tighter than
/// the face sets them. Outlines in source, because the repository holds no
/// font file (docs/asset-policy.md).
pub static QFV: Icon = Icon::svg(
    "qfv-mark",
    r#"<svg viewBox="28 -760 2021 1033"><path fill="currentColor" d="
M597 -728 Q614 -720 633 -708 Q652 -695 668 -682 Q684 -668 695 -656 Q706 -643 706 -636
Q692 -639 676 -641 Q659 -643 644 -643 Q590 -643 539 -620 Q488 -596 442 -552
Q396 -508 358 -444 Q319 -381 291 -301 Q268 -234 254 -168 Q240 -103 240 -59 Q240 -3 263 -1
Q269 -1 284 2 Q298 4 314 8 Q331 12 348 16 Q364 21 375 25 Q413 23 464 -10 Q515 -43 564 -98
Q607 -146 642 -204 Q676 -261 700 -324 Q724 -388 736 -455 Q749 -522 749 -588
Q749 -608 748 -627 Q747 -646 745 -653 Q786 -633 803 -606 Q820 -579 820 -537
Q820 -477 801 -408 Q782 -339 748 -270 Q715 -201 669 -138 Q623 -74 569 -24 Q498 42 453 50
Q480 64 515 80 Q550 97 583 112 Q616 126 642 136 Q668 146 677 147 Q687 146 703 134
Q719 123 730 107 Q735 113 740 123 Q744 133 745 138 Q741 152 728 170 Q716 189 700 206
Q684 224 668 237 Q651 250 639 253 Q622 252 608 248 Q593 245 576 238 Q559 230 538 216
Q517 203 486 182 Q431 144 390 119 Q349 94 315 79 Q281 64 251 58 Q221 52 189 52 Q77 52 65 127
Q50 120 48 108 Q54 57 86 30 Q117 3 183 -5 Q137 -45 137 -145 Q137 -215 154 -286
Q170 -358 198 -424 Q227 -490 266 -548 Q304 -605 348 -648 Q393 -691 441 -716
Q489 -740 536 -740 Q553 -740 568 -737 Q582 -734 597 -728 Z M1205 -417 Q1237 -417 1256 -399
Q1274 -381 1274 -349 Q1274 -341 1273 -332 Q1272 -324 1269 -318 Q1256 -320 1240 -322
Q1224 -323 1202 -323 Q1157 -323 1112 -315 Q1067 -307 1026 -302 Q981 -196 952 -103
Q923 -10 907 81 Q873 73 847 52 Q821 31 798 -7 Q805 -23 815 -46 Q825 -68 839 -102
Q853 -137 872 -186 Q892 -236 919 -305 Q877 -319 864 -354 Q869 -359 892 -366
Q915 -372 948 -380 Q963 -419 974 -450 Q985 -480 994 -508 Q1003 -535 1010 -562
Q1018 -588 1024 -618H1019 Q981 -618 958 -636 Q934 -654 934 -683 Q934 -691 936 -702
Q939 -713 943 -721 Q962 -718 980 -717 Q999 -716 1029 -716 Q1092 -716 1147 -720
Q1202 -723 1246 -727 Q1291 -731 1323 -734 Q1355 -738 1372 -738 Q1395 -738 1413 -714
Q1431 -690 1441 -646 Q1409 -649 1390 -650 Q1370 -651 1355 -651 Q1304 -651 1262 -646
Q1219 -642 1181 -636 Q1175 -627 1168 -613 Q1160 -599 1148 -574 Q1136 -548 1118 -507
Q1099 -466 1071 -403 Q1110 -409 1146 -413 Q1181 -417 1205 -417 Z M1621 64 Q1598 76 1572 76
Q1540 72 1510 60 Q1481 48 1467 31 Q1459 -18 1454 -59 Q1449 -100 1446 -136
Q1443 -173 1442 -206 Q1441 -240 1441 -274 Q1441 -319 1442 -369 Q1443 -419 1444 -476
Q1446 -532 1447 -596 Q1448 -661 1448 -737 Q1461 -737 1487 -730 Q1513 -722 1538 -712
Q1564 -702 1584 -692 Q1604 -681 1606 -674 Q1596 -646 1588 -601 Q1581 -556 1576 -501
Q1572 -446 1570 -385 Q1568 -324 1568 -264 Q1568 -219 1569 -184 Q1570 -148 1572 -120
Q1573 -91 1576 -66 Q1579 -42 1583 -18 Q1611 -103 1644 -188 Q1678 -273 1714 -352
Q1749 -430 1784 -498 Q1819 -566 1850 -616 Q1882 -667 1907 -696 Q1932 -726 1948 -728
Q1959 -726 1972 -720 Q1984 -713 1995 -704 Q2006 -695 2015 -684 Q2024 -673 2029 -662
Q1992 -649 1950 -601 Q1907 -553 1864 -486 Q1821 -418 1780 -338 Q1740 -259 1708 -183
Q1675 -107 1652 -41 Q1629 25 1621 64 Z
"/></svg>"#,
);
