// The two public pages, run on real and altered feeds: what they claim has to follow from the numbers,
// a missing feed has to be said out loud, and the replaced model's results must not count for the engine.

const { test } = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const read = (file) => fs.readFileSync(path.join(ROOT, file), "utf8");
const feed = (file) => JSON.parse(read(path.join("data", file)));
const FQUI = require(path.join(ROOT, "assets", "ui.js"));
const PAGES = { "track-record.html": read("track-record.html") };

/** The page's own script without the call that starts it, returning the functions under test. */
function scriptOf(page, names) {
  const src = PAGES[page].match(/<script>(?:(?!<\/script>)[\s\S])*\nload\(\);\s*<\/script>/)[0].replace(/<\/?script>/g, "").replace(/\nload\(\);\s*$/, "\n");
  return new Function("FQUI", "location", `${src}\nreturn { ${names.join(", ")} };`)(FQUI, { hostname: "localhost" });
}
const words = (html) => html.replace(/<style[\s\S]*?<\/style>/g, "").replace(/<[^>]+>/g, " ").replace(/&hellip;/g, "…").replace(/\s+/g, " ").trim();
const REAL = { team: feed("dashboard/app_model_team.json"), record: feed("dashboard/app_track_record.json"), backtest: feed("engine/backtest.json") };
const copy = (x) => JSON.parse(JSON.stringify(x));

const TR = scriptOf("track-record.html", ["page", "finish", "fullSeasons", "pastAnswer", "liveAnswer", "eras", "decision", "scoreText", "weeksTable", "newest", "signed"]);
const season = (points, median = 1900) => ({ points, real: { median, top_1m: median + 350, top_500k: median + 450, top_100k: median + 550 } });
const seasons = (...points) => TR.fullSeasons({ seasons: Object.fromEntries(points.map((p, i) => [`20${20 + i}-${21 + i}`, season(p)])) });
const week = (gameweek, engine, realized_points, field_average, extra = {}) => ({
  gameweek, engine, action: "transfer", action_detail: "A → B", projected_points: 55, realized_points, field_average,
  delta_vs_field: field_average == null ? null : realized_points - field_average, ...extra,
});

test("track record: the past-seasons answer follows the results", () => {
  assert.match(words(TR.pastAnswer(seasons(2300, 2400))), /Over past seasons, yes\. .*every one.* \+450 points a season/);
  assert.match(words(TR.pastAnswer(seasons(2300, 2400, 1800))), /Over past seasons, mostly\. .*in 2 of them/);
  assert.match(words(TR.pastAnswer(seasons(2300, 1800))), /Over past seasons, not reliably\. .*in 1 of them.* \u2212100 its worst season, 2021\u201322/);
  assert.match(words(TR.pastAnswer([])), /The replayed seasons didn't load/);
});

test("track record: where a season would have finished", () => {
  const at = (points) => TR.finish(season(points));
  assert.deepStrictEqual([2450, 2449, 2350, 2250, 2249, 1900, 1899].map(at), ["Top 100k", "Top 500k", "Top 500k", "Top 1m", "Top half", "Top half", "Bottom half"]);
});

test("track record: uses whichever copy of the backtest is newer", () => {
  const old = { generated_at: "2026-12-25T11:02:20+00:00" }, fresh = { generated_at: "2026-12-25T11:34:59+00:00" };
  assert.strictEqual(TR.newest(old, fresh), fresh);
  assert.strictEqual(TR.newest(fresh, old), fresh);
  assert.strictEqual(TR.newest(null, old), old);
  assert.strictEqual(TR.newest(old, null), old);
});

test("track record: the live answer waits for eight gameweeks of the current engine", () => {
  const live = (by_engine) => words(TR.liveAnswer({ ready: true, by_engine }));
  const v1 = { gameweeks: 16, vs_field: 24 };
  assert.match(live({ "engine-v1": v1 }), /too early to say\. .*hasn't been scored yet/);
  assert.match(live({ "engine-v1": v1, "engine-v2": { gameweeks: 1, vs_field: 1 } }), /too early to say\. .*1 point ahead of the average manager after 1 gameweek\./);
  assert.match(live({ "engine-v1": v1, "engine-v2": { gameweeks: 8, vs_field: -12 } }), /not so far\. .*12 points behind the average manager after 8 gameweeks/);
  assert.match(live({ "engine-v2": { gameweeks: 9, vs_field: 30 } }), /yes so far/);
});

test("track record: the original model's weeks never count for the current engine", () => {
  const team = { weeks: [week(15, "engine-v1", 64, 55), week(16, "engine-v1", 79, 68), week(17, "engine-v2", 50, 58)],
    by_engine: { "engine-v1": { gameweeks: 16, vs_field: 24 }, "engine-v2": { gameweeks: 1, vs_field: -8, vs_field_per_gw: -8 } } };
  const [was, now] = TR.eras(team);
  assert.deepStrictEqual([was.name, was.from, was.to, was.value], ["Original model", 1, 16, "+24"]);
  assert.deepStrictEqual([now.name, now.from, now.to, now.value], ["Current engine", 17, 38, "\u22128"]);
  const table = words(TR.weeksTable(team));
  assert.ok(table.indexOf("Current engine") < table.indexOf("GW17") && table.indexOf("GW17") < table.indexOf("Original model") && table.indexOf("Original model") < table.indexOf("GW16"));
});

test("track record: a hit explains why points and difference don't add up", () => {
  const text = TR.scoreText(week(18, "engine-v2", 41, 55, { delta_vs_field: -18 }));
  assert.match(text, /^41 points and a \u22124 hit, average 55/);
  assert.doesNotMatch(TR.scoreText(week(18, "engine-v2", 41, 55)), /hit/);
  assert.match(TR.scoreText(week(19, "engine-v2", 34, null)), /Being played\. 34 points so far/);
  assert.match(TR.scoreText(week(20, "engine-v2", null, null)), /Next up\. 55 points expected/);
});

test("track record: reads both generations of ledger wording", () => {
  const say = (action, action_detail) => TR.decision({ action, action_detail });
  assert.deepStrictEqual(say("transfer", "Lacroix -> Struijk (net +3.72)"), { what: "", moves: [["Lacroix", "Struijk"]], gain: 3.72 });
  assert.deepStrictEqual(say("bench_boost", "Bench Boost + Palmer → Ødegaard, Davis → De Cuyper"), { what: "Bench Boost", moves: [["Palmer", "Ødegaard"], ["Davis", "De Cuyper"]], gain: null });
  assert.deepStrictEqual(say("free_hit", ""), { what: "Free Hit", moves: [], gain: null });
  assert.match(say("hold", "no run before this deadline").what, /nothing ran before the deadline/);
  assert.match(say("hold", "Hold: save the free transfer").what, /Held its transfer/);
});

test("track record: names from the feed are escaped", () => {
  const team = copy(REAL.team);
  team.weeks[1].action_detail = "<img src=x> -> O'Shea (net +1.00)";
  const { evidence } = TR.page({ ...REAL, team });
  assert.ok(!evidence.includes("<img src=x>") && evidence.includes("&lt;img src=x&gt;"));
});

test("track record: every feed can go missing, and the page says so", () => {
  for (const [gone, said] of [["team", "The live team's results didn't load"], ["record", "The advice log didn't load"], ["backtest", null]]) {
    const { answer, evidence } = TR.page({ ...REAL, [gone]: null });
    assert.doesNotMatch(words(answer + evidence), /undefined|NaN|null|Infinity/, gone);
    if (said) assert.ok(words(evidence).includes(said), gone);
  }
  assert.doesNotMatch(words(Object.values(TR.page(REAL)).join("")), /undefined|NaN|null|Infinity/);
});

for (const [name, html] of Object.entries(PAGES)) {
  test(`${name}: loads nothing from another site`, () => {
    for (const [, url] of html.matchAll(/<(?:script|link|img)[^>]*?(?:src|href)="([^"]+)"/g)) assert.doesNotMatch(url, /^(https?:)?\/\//, url);
  });

  test(`${name}: no backtest figure is written into the page`, () => {
    const full = Object.values(REAL.backtest.seasons).filter(s => s.real && s.real.median), leads = full.map(s => s.points - s.real.median);
    const figures = new Set([...full.map(s => s.points), ...leads, Math.round(leads.reduce((a, b) => a + b, 0) / leads.length)].map(String));
    const still = words(html.replace(/<script[\s\S]*?<\/script>/g, "")) + [...html.matchAll(/content="([^"]*)"/g)].map(m => m[1]).join(" ");
    for (const [n] of still.matchAll(/\d{3,}/g)) assert.ok(!figures.has(n), n);
    assert.doesNotMatch(still, /\b(four|five|six|seven|eight) (replayed|past|full|last)?\s*seasons/i);
  });

  test(`${name}: has a title, a description and link previews`, () => {
    const head = html.slice(0, html.indexOf("</head>"));
    assert.ok(head.match(/<title>([^<]+)<\/title>/)[1].length <= 65);
    const description = head.match(/<meta name="description" content="([^"]+)"/)[1];
    assert.ok(description.length > 70 && description.length <= 165, String(description.length));
    for (const p of ["og:title", "og:description", "og:type"]) assert.match(head, new RegExp(`property="${p}" content="[^"]+"`));
  });
}
