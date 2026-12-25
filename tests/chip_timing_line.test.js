// chipTimingLine(): when a chip is best played, as one sentence in the chip detail sheet. Reads a
// chip_evaluations[] entry of real_squad_<id>.json (engine feeds.Writer._chip()).

const { test } = require("node:test");
const assert = require("node:assert");
const { extractHtmlFn } = require("./_extract_html_fn");

function load() {
  const src = extractHtmlFn("chipTimingLine");
  const sandbox = {
    escapeHtml: (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])),
  };
  const keys = Object.keys(sandbox);
  return new Function(...keys, src + "\nreturn chipTimingLine;")(...keys.map((k) => sandbox[k]));
}

const chipTimingLine = load();

test("no timing block -> empty string", () => {
  assert.strictEqual(chipTimingLine({ chip_type: "wildcard" }), "");
  assert.strictEqual(chipTimingLine({ chip_type: "wildcard", timing: { available: false } }), "");
});

test("best week is now -> a clear go signal", () => {
  const out = chipTimingLine({ chip_type: "wildcard", timing: { available: true, is_best_week_now: true } });
  assert.match(out, /the week to play it/);
});

test("not the best week -> surfaces the hold detail", () => {
  const out = chipTimingLine({
    chip_type: "wildcard",
    detail_timing: "Hold: planned for GW12. It has to be used by GW19.",
    timing: { available: true, is_best_week_now: false, best_gameweek: 12 },
  });
  assert.match(out, /GW12/);
  assert.match(out, /Hold/);
});

test("falls back to best_gameweek when there is no detail string", () => {
  const out = chipTimingLine({ chip_type: "bench_boost", timing: { available: true, is_best_week_now: false, best_gameweek: 30 } });
  assert.match(out, /GW30/);
});

test("a chip already used says when, and when the next one arrives", () => {
  const out = chipTimingLine({ chip_type: "wildcard", detail_timing: "Played in GW4, back from GW20.", timing: { available: false } });
  assert.match(out, /Played in GW4, back from GW20/);
});
