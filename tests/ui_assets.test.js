// assets/ui.js (read-outs, kits, icons) and how the pages link the shared files. Cloudflare caches
// /assets/ for a week while the pages revalidate on every load, so a changed stylesheet under the
// same URL would be paired with newer HTML. The links carry a content hash, checked here.

const { test } = require("node:test");
const assert = require("node:assert");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const ui = require("../assets/ui.js");

const ROOT = path.join(__dirname, "..");
const read = (f) => fs.readFileSync(path.join(ROOT, f), "utf8");

test("every page and the service worker link the current ui.css and ui.js", () => {
  for (const file of ["assets/ui.css", "assets/ui.js"]) {
    const v = crypto.createHash("sha256").update(read(file)).digest("hex").slice(0, 8);
    for (const page of ["index.html", "track-record.html", "landing.html", "sw.js"]) {
      assert.ok(read(page).includes(`${file}?v=${v}"`), `${file} changed: set its link in ${page} to ${file}?v=${v}, and bump CACHE_NAME in sw.js`);
    }
  }
});

test("the service worker precaches every font the stylesheet loads", () => {
  const fonts = [...read("assets/ui.css").matchAll(/url\("(fonts\/[^"]+)"\)/g)].map((m) => m[1]);
  assert.ok(fonts.length >= 2);
  for (const f of fonts) assert.ok(read("sw.js").includes(`"./assets/${f}"`), f);
});

test("ledText keeps what the panel can show and folds accents", () => {
  assert.strictEqual(ui.ledText("23h 42m"), "23H 42M");
  assert.strictEqual(ui.ledText("Ødegaard"), "ODEGAARD");
  assert.strictEqual(ui.ledText("Šeško \u{1F600}"), "SESKO ");
  assert.strictEqual(ui.ledText(null), "");
});

test("ledDots lays glyphs out left to right with a one-dot gap", () => {
  const one = ui.ledDots("1"), pair = ui.ledDots("17");
  assert.strictEqual(one.cols, 3);
  assert.strictEqual(pair.cols, 3 + 1 + 5);
  assert.ok(pair.on.every(([x, y]) => x < pair.cols && y < 7));
  assert.ok(!pair.on.some(([x]) => x === 3), "the gap column stays dark");
});

test("led labels itself for screen readers, or hides when the words are next to it", () => {
  assert.match(ui.led("17", { label: "Gameweek <17>" }), /role="img" aria-label="Gameweek &lt;17&gt;"/);
  assert.match(ui.led("17"), /aria-hidden="true"/);
  assert.ok(!ui.led("88", { blank: true }).includes("led-on"));
});

test("clubCode knows every spelling the feeds use", () => {
  for (const [name, code] of [["Ipswich Town", "IPS"], ["Ipswich", "IPS"], ["IPS", "IPS"], ["Hull", "HUL"], ["Coventry", "COV"], ["Nott'm Forest", "NFO"], ["Spurs", "TOT"], ["Man Utd", "MUN"]]) {
    assert.strictEqual(ui.clubCode(name), code, name);
  }
  assert.strictEqual(ui.clubCode("Real Madrid"), null);
  assert.match(ui.kit("Real Madrid", 28), /<svg class="kit"/, "an unknown club still gets a plain shirt");
});
