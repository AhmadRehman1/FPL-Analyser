// The "Your moves this week" directives and the "Chip plan" card: DOM-free renderers in
// index.html, fed by real_squad_<id>.json (engine feeds.Writer.plan()).

const { test } = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { extractHtmlFn } = require("./_extract_html_fn");
const { icon } = require("../assets/ui.js");

const FNS = ["transferDirective", "chipPlanCard", "chipExpiryNote", "secHead"];

function harness(realSquad) {
  const sandbox = {
    icon,
    escapeHtml: (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])),
    estimateConfidence: () => "high",
    riskForPlayerName: () => null,
    explainLinesFallback: () => "",
    activeRealSquad: () => realSquad,
    CHIP_LABELS: { wildcard: "Wildcard", free_hit: "Free Hit", bench_boost: "Bench Boost", triple_captain: "Triple Captain" },
  };
  const keys = Object.keys(sandbox);
  const fn = new Function(...keys, FNS.map(extractHtmlFn).join("\n\n") + `\nreturn { ${FNS.join(", ")} };`);
  return fn(...keys.map((k) => sandbox[k]));
}

const move = (out, into, extra = {}) => ({ rank: 1, player_out: out, player_in: into, gain: 3, cost: 0, net: 3, in_plan: true, ...extra });
const NOW = { recommended_action: "transfer_now", transfer_now_value: 6, hold_value: 0 };

test("one planned transfer reads as that swap", () => {
  const recs = [move("Davis", "De Cuyper"), move("Justin", "Ajer", { in_plan: false })];
  const d = harness().transferDirective(NOW, recs[0], recs);
  assert.match(d.title, /Davis &rarr; De Cuyper/);
});

test("several planned transfers are shown together, with the total and any hit", () => {
  const recs = [move("Davis", "De Cuyper"), move("Palmer", "Ødegaard", { gain: 5, cost: 4, net: 1 }), move("Justin", "Ajer", { in_plan: false })];
  const d = harness().transferDirective(NOW, recs[0], recs);
  assert.strictEqual(d.title, "Make 2 transfers");
  assert.ok(d.sub.includes("Palmer &rarr; Ødegaard") && !d.sub.includes("Ajer"), "alternatives are not part of the plan");
  assert.match(d.explainHtml, /\+4\.0/);
  assert.match(d.explainHtml, /-4/);
});

test("a hold stays a hold however good the listed alternatives look", () => {
  const recs = [move("A", "B", { in_plan: false }), move("C", "D", { in_plan: false })];
  const d = harness().transferDirective({ recommended_action: "hold", transfer_now_value: -0.4, hold_value: 0 }, recs[0], recs);
  assert.match(d.title, /Hold/);
});

function chip(type, extra) {
  return { chip_type: type, recommended: false, score: 5, timing: { available: true }, ...extra };
}

test("chip plan: play now, planned later, held, and the expiry warning", () => {
  const rs = {
    chip_evaluations: [chip("bench_boost", { recommended: true, score: 11.8 }), chip("free_hit"), chip("wildcard"),
      chip("triple_captain", { timing: { available: false }, score: null })],
    chip_plan: [{ gameweek: 17, chip: "bench_boost" }, { gameweek: 18, chip: "free_hit" }],
    explain: {
      chips: { free_hit: { detail: { expires_after_gameweek: 19 } } },
      gw19_deadline: { urgent: true, unused_set1_chips: ["free_hit", "bench_boost"], gameweeks_until_gw19: 2 },
    },
  };
  const html = harness(rs).chipPlanCard();
  assert.match(html, /Play it now/);
  assert.match(html, /GW18/);
  assert.match(html, />Hold</);
  assert.ok(!html.includes("Triple Captain"), "a chip that is gone isn't listed");
  assert.match(html, /Free Hit and Bench Boost<\/b> expire after GW19\. 3 gameweeks left/);
});

test("chip plan: nothing left to play, no card", () => {
  assert.strictEqual(harness({ chip_evaluations: [chip("wildcard", { timing: { available: false } })] }).chipPlanCard(), "");
  assert.strictEqual(harness(null).chipPlanCard(), "");
});

test("the app has a label for every chip name the engine publishes", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const labels = html.match(/const CHIP_LABELS = \{[^}]*\}/)[0];
  for (const name of ["wildcard", "free_hit", "bench_boost", "triple_captain"]) assert.ok(labels.includes(name + ":"), name);
});
