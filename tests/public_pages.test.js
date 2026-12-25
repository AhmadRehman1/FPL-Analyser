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
const PAGES = { "landing.html": read("landing.html"), "track-record.html": read("track-record.html") }, APP = read("index.html");

/** The page's own script without the call that starts it, returning the functions under test. */
function scriptOf(page, names) {
  const src = PAGES[page].match(/<script>(?:(?!<\/script>)[\s\S])*\nload\(\);\s*<\/script>/)[0].replace(/<\/?script>/g, "").replace(/\nload\(\);\s*$/, "\n");
  return new Function("FQUI", "location", `${src}\nreturn { ${names.join(", ")} };`)(FQUI, { hostname: "localhost" });
}
const words = (html) => html.replace(/<style[\s\S]*?<\/style>/g, "").replace(/<[^>]+>/g, " ").replace(/&hellip;/g, "…").replace(/\s+/g, " ").trim();
const REAL = { team: feed("dashboard/app_model_team.json"), record: feed("dashboard/app_track_record.json"), backtest: feed("engine/backtest.json") };
const copy = (x) => JSON.parse(JSON.stringify(x));

const TR = scriptOf("track-record.html", ["page", "finish", "fullSeasons", "pastAnswer", "liveAnswer", "eras", "decision", "scoreText", "weeksTable", "liveSection", "newest", "signed"]);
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

test("track record: gameweeks filled in after their deadline are named", () => {
  const live = (simulated) => words(TR.liveSection({ ready: true, by_engine: {}, total_vs_field: 0, weeks: [week(1, "engine-v1", 54, 50, { simulated }), week(2, "engine-v1", 62, 81)] }));
  assert.match(live(true), /before its deadline \(GW1 was filled in afterwards\)/);
  assert.doesNotMatch(live(false), /filled in afterwards/i);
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

// ---- landing ---------------------------------------------------------------------------------
const LP = scriptOf("landing.html", ["boardHtml", "realMoves", "timeLeft", "deadlineHtml", "expectedHtml", "aheadHtml", "proofHtml", "proofChart", "fullSeasons"]);
const PLAN = feed("forward_plan/model_team.json");
const planWith = (first, rest = {}) => ({ chips_planned: [], ...rest, weeks: [{ gameweek: 18, transfers: [], chip: null, hit_cost: 0, projected_points: 57.3, band: [32.8, 81.9],
  squad: [["Haaland", "Man City", true, true], ["Rogers", "Chelsea", true], ["Hume", "Sunderland", false], ["Saka", "Arsenal", true, false, true]]
    .map(([player_name, club, in_xi, is_captain, is_vice]) => ({ player_name, club, in_xi, is_captain: !!is_captain, is_vice: !!is_vice })), ...first }] });
const moves = (...pairs) => pairs.map(([out, into]) => ({ out, in: into, net: 0 }));

test("landing: a player sold and bought straight back is not a change", () => {
  const joined = LP.realMoves(moves(["Ampadu", "B.Fernandes"], ["Rice", "O.Dango"], ["B.Fernandes", "Crooks"]));
  assert.deepStrictEqual(joined, [{ out: "Ampadu", in: "Crooks" }, { out: "Rice", in: "O.Dango" }]);
  assert.deepStrictEqual(LP.realMoves(moves(["Saka", "Saka"])), []);
  assert.deepStrictEqual(LP.realMoves(moves(["A", "B"], ["B", "C"], ["C", "A"])), []);
  assert.deepStrictEqual(LP.realMoves(undefined), []);
});

test("landing: the board leads with the armband and says how many changes it left out", () => {
  const many = words(LP.boardHtml(planWith({ chip: "wildcard", transfers: moves(["Leno", "Hume"], ["Palmer", "Rogers"], ["Rice", "Saka"], ["Evanilson", "Haaland"], ["Gabriel", "Hill"]) })));
  assert.match(many, /Out In Evanilson out, Haaland in Rice out, Saka in Palmer out, Rogers in and 2 more changes/);
  assert.match(many, /Captain Haaland Vice: Saka Chip Wildcard Play it this week/);
  const few = words(LP.boardHtml(planWith({ transfers: moves(["Leno", "Hume"], ["Palmer", "Rogers"]), hit_cost: 4 }, { chips_planned: [{ chip: "bench_boost", gameweek: 21 }] })));
  assert.match(few, /Palmer out, Rogers in Leno out, Hume in Includes a \u22124 point hit/);
  assert.match(few, /Chip None Bench Boost is planned for GW21/);
  assert.doesNotMatch(few, /more changes/);
});

test("landing: a week without a move says hold", () => {
  const html = LP.boardHtml(planWith({}));
  assert.match(html, /aria-label="Hold"/);
  assert.match(words(html), /Save the transfer\. .*Chip None Save them for now/);
});

test("landing: a Free Hit lists no moves, and is not a hold", () => {
  const html = LP.boardHtml(planWith({ chip: "free_hit" }));
  assert.doesNotMatch(html, /Hold|Save the transfer/);
  assert.match(words(html), /A new team, for one week Haaland, Rogers, Saka Captain Haaland .*Chip Free Hit Play it this week/);
});

test("landing: the countdown", () => {
  const left = (iso) => LP.timeLeft(iso, Date.parse("2026-12-25T11:41:00Z"));
  assert.deepStrictEqual(left("2026-12-26T11:00:00Z"), { text: "23H 19M", said: "23 hours 19 minutes to the deadline" });
  assert.deepStrictEqual(left("2026-12-29T18:00:00Z"), { text: "4D 6H", said: "4 days 6 hours to the deadline" });
  assert.deepStrictEqual(left("2026-12-25T11:42:00Z"), { text: "1M", said: "1 minute to the deadline" });
  assert.strictEqual(left("2026-12-25T11:00:00Z").text, "CLOSED");
  assert.strictEqual(LP.deadlineHtml(undefined), "");
});

test("landing: the proof follows the results and leaves the original model out", () => {
  const v1 = { by_engine: { "engine-v1": { gameweeks: 16, vs_field: 24 } } }, of = (points, team) => words(LP.proofHtml(seasons(...points), team));
  assert.match(of([2300, 2400], v1), /through 2 full seasons, the engine beat the median manager in every one , by 450 points a season on average\. Live, it is too early to say: its first gameweek hasn't been scored yet\./);
  assert.match(of([2300, 1700], v1), /in 1 of them/);
  assert.match(of([1800, 1700], v1), /in none of them , finishing 150 points behind on average/);
  assert.match(of([2300], { by_engine: { ...v1.by_engine, "engine-v2": { gameweeks: 2, vs_field: -5 } } }), /5 points behind the average manager after 2 gameweeks: too early to judge\./);
  assert.doesNotMatch(of([2300], v1), /24/);
});

test("landing: today's real feeds draw cleanly", () => {
  const s = LP.fullSeasons(REAL.backtest);
  const all = words([LP.boardHtml(PLAN), LP.expectedHtml(PLAN), LP.aheadHtml(PLAN), LP.proofHtml(s, REAL.team), LP.proofChart(s)].join(""));
  assert.doesNotMatch(all, /undefined|NaN|null|Infinity/);
});

test("landing: the key to the board, seen when the feed is missing, holds nothing that can go stale", () => {
  const html = PAGES["landing.html"], key = html.slice(html.indexOf('id="board">'), html.indexOf('class="small after"'));
  const text = words(key.replace(/^[^>]*>/, ""));
  assert.match(text, /Who to sell .*Who to buy .*Who gets the armband .*Play one, or save it .*Open the app/);
  assert.doesNotMatch(text.replace(/<.*$/, ""), /\d/);
});

// ---- both pages ------------------------------------------------------------------------------
const themeScript = (html) => html.match(/<script>\n\/\/ Theme before first paint[\s\S]*?<\/script>/)[0].replace(/^\/\/.*\n/gm, "");
const siteCss = (html) => html.match(/==== SITE[^\n]*\n([\s\S]*?)\n\s*\/\* ====/)[1].trim();

test("both pages share the app's theme script and each other's header and footer styles", () => {
  for (const html of Object.values(PAGES)) assert.strictEqual(themeScript(html), themeScript(APP));
  assert.strictEqual(siteCss(PAGES["landing.html"]), siteCss(PAGES["track-record.html"]));
});

test("every link between the pages and the app goes somewhere", () => {
  const routes = new Set([...APP.match(/const TABS = \[([^\]]+)\]/)[1].matchAll(/"([\w-]+)"/g)].map(m => m[1]));
  const sheets = APP.match(/const sheets = \{([\s\S]*?)\n  \};/)[1];
  for (const [name, html] of Object.entries(PAGES)) {
    for (const [, page, hash] of html.matchAll(/href="([\w-]+\.html)(?:#([\w-]+))?"/g)) {
      assert.ok(fs.existsSync(path.join(ROOT, page)), `${name} -> ${page}`);
      if (!hash) continue;
      if (page === "index.html") assert.ok(routes.has(hash) || new RegExp(`"${hash}"|\\b${hash}:`).test(sheets), `${name} -> #${hash}`);
      else assert.ok(PAGES[page].includes(`id="${hash}"`), `${name} -> ${page}#${hash}`);
    }
  }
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
    const share = head.match(/property="og:image" content="https:\/\/[^"]+?\/(assets\/[^"]+)"/)[1];
    assert.deepStrictEqual([16, 20].map(at => fs.readFileSync(path.join(ROOT, share)).readUInt32BE(at)), [1200, 630]);
    for (const p of ["og:title", "og:description", "og:type"]) assert.match(head, new RegExp(`property="${p}" content="[^"]+"`));
  });
}
