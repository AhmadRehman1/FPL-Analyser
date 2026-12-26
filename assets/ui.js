/* assets/ui.js
 *
 * The drawn parts of the interface, shared by index.html, track-record.html and landing.html:
 * the dot-matrix read-out on the board, club kits, and the icon set. Every function returns an
 * SVG string and touches no DOM, so the pages can use them inside template strings and the tests
 * can run them in Node. Styling lives in assets/ui.css.
 */
(function (root, factory) {
  if (typeof module !== "undefined" && module.exports) {
    module.exports = factory();
  } else {
    root.FQUI = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  // ---- dot matrix ---------------------------------------------------------------------------
  // Seven rows per glyph, written as they look. Narrow glyphs are narrow on purpose.
  var GLYPHS = {
    "0": "01110 10001 10001 10001 10001 10001 01110", "1": "010 110 010 010 010 010 111",
    "2": "01110 10001 00001 00110 01000 10000 11111", "3": "01110 10001 00001 00110 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "01110 10000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 00100 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00001 01110",
    A: "01110 10001 10001 11111 10001 10001 10001", B: "11110 10001 10001 11110 10001 10001 11110",
    C: "01110 10001 10000 10000 10000 10001 01110", D: "11110 10001 10001 10001 10001 10001 11110",
    E: "1111 1000 1000 1110 1000 1000 1111", F: "1111 1000 1000 1110 1000 1000 1000",
    G: "01110 10001 10000 10111 10001 10001 01110", H: "10001 10001 10001 11111 10001 10001 10001",
    I: "111 010 010 010 010 010 111", J: "0011 0001 0001 0001 0001 1001 0110",
    K: "10001 10010 10100 11000 10100 10010 10001", L: "1000 1000 1000 1000 1000 1000 1111",
    M: "10001 11011 10101 10101 10001 10001 10001", N: "10001 11001 10101 10101 10011 10001 10001",
    O: "01110 10001 10001 10001 10001 10001 01110", P: "11110 10001 10001 11110 10000 10000 10000",
    Q: "01110 10001 10001 10001 10101 10010 01101", R: "11110 10001 10001 11110 10100 10010 10001",
    S: "01111 10000 10000 01110 00001 00001 11110", T: "11111 00100 00100 00100 00100 00100 00100",
    U: "10001 10001 10001 10001 10001 10001 01110", V: "10001 10001 10001 10001 10001 01010 00100",
    W: "10001 10001 10001 10101 10101 10101 01010", X: "10001 10001 01010 00100 01010 10001 10001",
    Y: "10001 10001 01010 00100 00100 00100 00100", Z: "11111 00001 00010 00100 01000 10000 11111",
    ":": "0 0 1 0 1 0 0", ".": "0 0 0 0 0 0 1", ",": "00 00 00 00 00 01 10", "-": "000 000 000 111 000 000 000",
    "+": "00000 00100 00100 11111 00100 00100 00000", "/": "001 001 010 010 010 100 100", "'": "1 1 0 0 0 0 0",
    " ": "00 00 00 00 00 00 00", "%": "11001 11010 00010 00100 01000 01011 10011",
    "^": "00100 01110 11111 00100 00100 00100 00100", "_": "00100 00100 00100 00100 11111 01110 00100",
  };
  // Letters the fold below leaves behind (NFD does not decompose these).
  var FOLD = { "Ø": "O", "Æ": "AE", "Œ": "OE", "ß": "SS", "Ł": "L", "Đ": "D", "Þ": "TH", "–": "-", "—": "-", "−": "-", "’": "'" };

  function ledText(text) {
    var up = String(text == null ? "" : text).toUpperCase().replace(/[ØÆŒŁĐÞ–—−’]/g, function (c) { return FOLD[c]; });
    return up.normalize("NFD").replace(/[̀-ͯ]/g, "").split("").filter(function (c) { return GLYPHS[c]; }).join("");
  }

  /** Which dots are lit: { cols, on: [[x, y], ...] } for a 7-row panel. */
  function ledDots(text) {
    var cols = 0, on = [];
    ledText(text).split("").forEach(function (ch, i) {
      var rows = GLYPHS[ch].split(" ");
      if (i) cols += 1;
      rows.forEach(function (row, y) {
        for (var x = 0; x < row.length; x++) if (row[x] === "1") on.push([cols + x, y]);
      });
      cols += rows[0].length;
    });
    return { cols: cols, on: on };
  }

  function dotPath(points) {
    return points.map(function (p) { return "M" + (p[0] + 0.5) + " " + (p[1] + 0.5) + "h.01"; }).join("");
  }

  /** A dot-matrix read-out. `pitch` is px per dot, `label` what a screen reader says (omit it when
   *  the same words are in the text next door and the panel should be skipped), `blank` a panel with
   *  every dot off, for loading. */
  function led(text, opts) {
    opts = opts || {};
    var pitch = opts.pitch || 4, d = ledDots(text), cols = Math.max(d.cols, 1), all = [];
    for (var y = 0; y < 7; y++) for (var x = 0; x < cols; x++) all.push([x, y]);
    return '<svg class="led' + (opts.cls ? " " + opts.cls : "") + '" viewBox="0 0 ' + cols + ' 7" width="' + cols * pitch + '" height="' + 7 * pitch + '" '
      + (opts.label ? 'role="img" aria-label="' + esc(opts.label) + '"' : 'aria-hidden="true"') + ">"
      + '<path class="led-off" d="' + dotPath(all) + '"/>' + (opts.blank ? "" : '<path class="led-on" d="' + dotPath(d.on) + '"/>') + "</svg>";
  }

  // ---- clubs --------------------------------------------------------------------------------
  // Home colours. `b` body, `s` sleeves, `p` pattern colour, `k` pattern, `t` trim.
  var RED = "#D3122E", NAVY = "#132257", WHITE = "#FFFFFF", BLACK = "#17191A";
  var CLUBS = {
    ARS: { name: "Arsenal", b: "#DB0F1C", s: WHITE, t: WHITE },
    AVL: { name: "Aston Villa", b: "#7A1230", s: "#95BFE5", t: "#95BFE5" },
    BOU: { name: "Bournemouth", b: "#C8102E", s: "#C8102E", k: "stripes", p: BLACK, t: BLACK },
    BRE: { name: "Brentford", b: "#D20A1E", s: "#D20A1E", k: "stripes", p: WHITE, t: BLACK },
    BHA: { name: "Brighton", b: "#0A57B8", s: "#0A57B8", k: "stripes", p: WHITE, t: WHITE },
    BUR: { name: "Burnley", b: "#6C1D45", s: "#99D6EA", t: "#99D6EA" },
    CHE: { name: "Chelsea", b: "#0A3FA0", s: "#0A3FA0", t: WHITE },
    COV: { name: "Coventry City", b: "#6FB9E8", s: "#6FB9E8", t: WHITE },
    CRY: { name: "Crystal Palace", b: "#1B458F", s: "#1B458F", k: "stripes", p: "#C4122E", t: WHITE },
    EVE: { name: "Everton", b: "#0D3B9E", s: "#0D3B9E", t: WHITE },
    FUL: { name: "Fulham", b: WHITE, s: WHITE, t: BLACK },
    HUL: { name: "Hull City", b: "#F18A01", s: "#F18A01", k: "stripes", p: BLACK, t: BLACK },
    IPS: { name: "Ipswich Town", b: "#1F4BA5", s: WHITE, t: WHITE },
    LEE: { name: "Leeds", b: WHITE, s: WHITE, t: "#1D428A" },
    LEI: { name: "Leicester", b: "#0A53A8", s: "#0A53A8", t: WHITE },
    LIV: { name: "Liverpool", b: "#B80A24", s: "#B80A24", t: WHITE },
    MCI: { name: "Man City", b: "#74B4E2", s: "#74B4E2", t: WHITE },
    MUN: { name: "Man Utd", b: RED, s: RED, t: BLACK },
    NEW: { name: "Newcastle", b: BLACK, s: BLACK, k: "stripes", p: WHITE, t: WHITE },
    NFO: { name: "Nott'm Forest", b: "#C8102E", s: "#C8102E", t: WHITE },
    SOU: { name: "Southampton", b: "#D71920", s: "#D71920", k: "stripes", p: WHITE, t: BLACK },
    SUN: { name: "Sunderland", b: "#DB1022", s: "#DB1022", k: "stripes", p: WHITE, t: BLACK },
    TOT: { name: "Spurs", b: WHITE, s: WHITE, t: NAVY },
    WHU: { name: "West Ham", b: "#7A263A", s: "#6FB7E9", t: "#6FB7E9" },
    WOL: { name: "Wolves", b: "#FDB913", s: "#FDB913", t: BLACK },
  };
  // The feeds spell clubs three ways ("Ipswich Town", "Ipswich", "IPS").
  var ALIASES = {
    coventry: "COV", hull: "HUL", ipswich: "IPS", "nottingham forest": "NFO", "tottenham hotspur": "TOT", tottenham: "TOT",
    "manchester city": "MCI", "manchester united": "MUN", "man united": "MUN", "newcastle united": "NEW", "leeds united": "LEE",
    "west ham united": "WHU", "wolverhampton wanderers": "WOL", "leicester city": "LEI", "brighton and hove albion": "BHA",
  };
  Object.keys(CLUBS).forEach(function (code) { ALIASES[CLUBS[code].name.toLowerCase()] = code; });

  /** Three-letter code for any of a club's names, or null. */
  function clubCode(nameOrCode) {
    if (!nameOrCode) return null;
    var s = String(nameOrCode).trim();
    return CLUBS[s.toUpperCase()] ? s.toUpperCase() : ALIASES[s.toLowerCase()] || null;
  }

  /** A club's shirt. Unknown clubs get a plain grey one. Decorative by default: the club is always
   *  written next to it, so pass `label` only where it isn't. */
  function kit(club, size, label) {
    var c = CLUBS[clubCode(club)] || { b: "#9AA3A0", s: "#9AA3A0", t: "#E7EAE9" }, px = size || 28;
    var path = function (attrs, d) { return "<path " + attrs + ' d="' + d + '"/>'; };
    var collar = "M11 4c.6 1.9 2.4 3.2 5 3.2S20.4 5.9 21 4";
    return '<svg class="kit" viewBox="2 2.5 28 27" width="' + px + '" height="' + Math.round(px * 27 / 28) + '" '
      + (label ? 'role="img" aria-label="' + esc(label) + '"' : 'aria-hidden="true"') + ">"
      + path('fill="' + c.s + '"', "M9.5 4.8 3 8.2l2.7 6.3L9.5 13zM22.5 4.8 29 8.2l-2.7 6.3-3.8-1.5z")
      + path('fill="' + c.b + '"', "M9 5.1 11 4c.6 1.9 2.4 3.2 5 3.2S20.4 5.9 21 4l2 1.1V28H9z")
      + (c.k === "stripes" ? path('fill="' + c.p + '"', "M11.6 5.4V28h2.5V7zM17.9 7V28h2.5V5.4z") : "")
      + path('fill="none" stroke="' + c.t + '" stroke-width="1.3"', collar)
      + path('class="kit-line"', "M11 4 3 8.2l2.7 6.3L9 13.2V28h14V13.2l3.3 1.3L29 8.2 21 4c-.6 1.9-2.4 3.2-5 3.2S11.6 5.9 11 4z") + "</svg>";
  }

  // ---- icons --------------------------------------------------------------------------------
  // 24px grid, drawn with a 1.9 stroke in currentColor.
  var ICONS = {
    home: '<path d="M4 10.5 12 4l8 6.5V20h-5.5v-5.5h-5V20H4z"/>',
    team: '<path d="M8.5 4 4 6.5 5.8 11 8 10v10h8V10l2.2 1L20 6.5 15.5 4c-.7 1.6-2 2.4-3.5 2.4S9.2 5.6 8.5 4z"/>',
    transfers: '<path d="M7 20V5M3.5 8.5 7 5l3.5 3.5M17 4v15M13.5 15.5 17 19l3.5-3.5"/>',
    fixtures: '<rect x="4" y="5" width="16" height="15" rx="2.5"/><path d="M4 10h16M8.5 3v4M15.5 3v4"/>',
    leagues: '<path d="M8 4h8v5.5a4 4 0 0 1-8 0zM8 5.5H4.5c0 3 1.3 4.7 3.7 5M16 5.5h3.5c0 3-1.3 4.7-3.7 5M12 13.5V17M8.5 20h7M9.5 20c0-1.8 1-3 2.5-3s2.5 1.2 2.5 3"/>',
    plan: '<circle cx="6" cy="6" r="2.3"/><circle cx="18" cy="12" r="2.3"/><circle cx="6" cy="18" r="2.3"/><path d="M8.3 6H13a3 3 0 0 1 3 3v.7M8.3 18H13a3 3 0 0 0 3-3v-.7"/>',
    user: '<circle cx="12" cy="8.2" r="3.7"/><path d="M4.8 20c1-3.9 3.8-5.8 7.2-5.8s6.2 1.9 7.2 5.8"/>',
    bell: '<path d="M6.2 9.5a5.8 5.8 0 0 1 11.6 0c0 5.5 2.2 7 2.2 7H4s2.2-1.5 2.2-7zM10 19.5a2.2 2.2 0 0 0 4 0"/>',
    "bell-off": '<path d="M8 5.3a5.8 5.8 0 0 1 9.8 4.2c0 3 .7 4.8 1.3 5.8M15.5 16.5H4s2.2-1.5 2.2-7c0-.6.1-1.2.3-1.8M10 19.5a2.2 2.2 0 0 0 4 0M4 4l16 16"/>',
    right: '<path d="m9.5 5.5 6.5 6.5-6.5 6.5"/>', left: '<path d="M14.5 5.5 8 12l6.5 6.5"/>',
    down: '<path d="m5.5 9 6.5 6.5L18.5 9"/>', up: '<path d="m5.5 15 6.5-6.5 6.5 6.5"/>',
    "arrow-up": '<path d="M12 20V5M5.5 11.5 12 5l6.5 6.5"/>', "arrow-down": '<path d="M12 4v15M5.5 12.5 12 19l6.5-6.5"/>',
    "arrow-right": '<path d="M4 12h15M12.5 5.5 19 12l-6.5 6.5"/>', "arrow-left": '<path d="M20 12H5M11.5 5.5 5 12l6.5 6.5"/>',
    close: '<path d="m6 6 12 12M18 6 6 18"/>', check: '<path d="m4.5 12.5 5 5 10-11"/>', plus: '<path d="M12 5v14M5 12h14"/>',
    out: '<path d="M9 5H5v14h14v-4M13 4.5h6.5V11M19 5l-8.5 8.5"/>',
    alert: '<path d="M12 4 2.8 19.5h18.4zM12 10v4.5M12 17.2v.1"/>', info: '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5M12 7.8v.1"/>',
    search: '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.3-4.3"/>', filter: '<path d="M4 7h16M7 12h10M10 17h4"/>',
    star: '<path d="m12 4 2.5 5.1 5.6.8-4 4 .9 5.6-5-2.6-5 2.6.9-5.6-4-4 5.6-.8z"/>',
    compare: '<rect x="4" y="5" width="6.5" height="14" rx="1.5"/><rect x="13.5" y="5" width="6.5" height="14" rx="1.5"/>', lock: '<rect x="5.5" y="10.5" width="13" height="9.5" rx="2"/><path d="M8.5 10.5V8a3.5 3.5 0 0 1 7 0v2.5"/>',
    undo: '<path d="M8.5 5 4.5 9l4 4M5 9h9a5 5 0 0 1 0 10h-3"/>', refresh: '<path d="M19.5 12a7.5 7.5 0 1 1-2.3-5.4M19.5 4v4.5H15"/>',
    more: '<path d="M5.5 12h.01M12 12h.01M18.5 12h.01" stroke-width="2.8"/>', clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
    share: '<path d="M12 15V4M8 8l4-4 4 4M6 12H5v8h14v-8h-1"/>', install: '<path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14"/>',
    copy: '<rect x="8.5" y="8.5" width="11" height="11" rx="2"/><path d="M15.5 8.5V4.5h-11v11h4"/>', trash: '<path d="M4.5 7h15M9.5 7V4.5h5V7M6.5 7l1 13h9l1-13"/>',
    swipe: '<path d="M8.5 7 4 12l4.5 5M15.5 7l4.5 5-4.5 5"/>', wildcard: '<path d="M4 7h2.5c5 0 5.5 10 10.5 10h3M17.5 14.5 20 17l-2.5 2.5M4 17h2.5c1.5 0 2.6-.9 3.4-2.2M13.9 9.2C14.8 7.9 15.8 7 17 7h3M17.5 4.5 20 7l-2.5 2.5"/>',
    free_hit: '<path d="M13.5 3.5 5.5 13.5h6l-1 7 8-10h-6z"/>', bench_boost: '<path d="M4 20h16M6.5 20v-4.5h11V20M12 12V4M8.5 7.5 12 4l3.5 3.5"/>',
    triple_captain: '<path d="M3.5 8.5h17v7h-17zM9.2 8.5v7M14.8 8.5v7"/>',
  };

  function icon(name, size, label) {
    var px = size || 20;
    return '<svg class="i" viewBox="0 0 24 24" width="' + px + '" height="' + px + '" ' + (label ? 'role="img" aria-label="' + esc(label) + '"' : 'aria-hidden="true"') + ">"
      + (ICONS[name] || "") + "</svg>";
  }

  return { led: led, ledDots: ledDots, ledText: ledText, kit: kit, clubCode: clubCode, CLUBS: CLUBS, icon: icon, ICONS: ICONS };
});
