// The week's call on Home: which moves go on the board, what it says in a hold or rebuild week, and
// the small formatters around it. DOM-free functions from index.html's main <script>.

const { test } = require("node:test");
const assert = require("node:assert");
const { extractHtmlFn, extractHtmlConst } = require("./_extract_html_fn");
const ui = require("../assets/ui.js");
const PlannerFixtures = require("../planner/fixtures.js");

const FNS = ["movesNow", "movesThisWeekCard", "swapRows", "boardTop", "deadlineLed", "countdownText", "captainDirective", "chipDirective",
  "estimateConfidence", "chipTimingLine", "who", "signed", "dayName", "pointsNow", "escapeHtml", "newsChangedCall", "arrows"];
const CONSTS = ["plural", "nameFit", "liveNow", "listOf", "newsChance"];

function harness({ rs = null, team = null, live = null } = {}) {
  const state = { realSquad: rs, team, live, playersById: {}, fixtures: [] };
  const sandbox = {
    state, PlannerFixtures, led: ui.led, kit: ui.kit, icon: ui.icon,
    CHIP_LABELS: { wildcard: "Wildcard", free_hit: "Free Hit", bench_boost: "Bench Boost", triple_captain: "Triple Captain" },
    TRANSFER_SUPERSEDING_CHIPS: { wildcard: "Wildcard", free_hit: "Free Hit" },
    FPL_TRANSFERS_URL: "https://fpl/transfers", FPL_MY_TEAM_URL: "https://fpl/my-team",
    activeRealSquad: () => state.realSquad, tickerStartGw: () => 17, planThisWeek: () => null, playerIdByName: () => null, riskForPlayerName: () => null,
    deadlineCountdown: () => new Date(Date.now() + 23.5 * 3600e3).toISOString(), whyHref: (r) => `#why-swap-${r.player_out_id}-${r.player_in_id}`,
    fmtTime: (iso, opts) => new Date(iso).toLocaleString("en-GB", opts),
  };
  const keys = Object.keys(sandbox);
  const src = [...CONSTS.map(extractHtmlConst), ...FNS.map(extractHtmlFn)].join("\n");
  return new Function(...keys, `${src}\nreturn { ${FNS.join(", ")} };`)(...keys.map((k) => sandbox[k]));
}

const rec = (out, into, extra) => ({ player_out: out, player_in: into, player_out_id: 1, player_in_id: 2, player_out_club: "Ipswich", player_in_club: "Brighton", gain: 2, cost: 0, net: 2, in_plan: true, ...extra });
const plan = (extra) => ({
  plan_for_gameweek: 17, hold_vs_transfer_now: { recommended_action: "transfer_now", transfer_now_value: 2, hold_value: 0 },
  transfer_recommendations: [rec("Davis", "De Cuyper"), rec("Palmer", "Ødegaard"), rec("Justin", "Ajer", { in_plan: false })],
  chip_evaluations: [{ chip_type: "bench_boost", recommended: true, score: 11.8, timing: { available: true } }], chip_plan: [],
  captain_recommendation: { recommended_name: "Haaland", recommended_expected_points: 6.36, matches_current: true, potential_gain: 0 }, ...extra,
});

test("movesNow: the plan's own moves, never the alternatives, and nothing when it says hold", () => {
  const h = harness();
  assert.deepStrictEqual(h.movesNow(plan()).map((r) => r.player_in), ["De Cuyper", "Ødegaard"]);
  assert.deepStrictEqual(h.movesNow(plan({ hold_vs_transfer_now: { recommended_action: "hold" } })), []);
  assert.deepStrictEqual(h.movesNow(null), []);
  const old = plan({ transfer_recommendations: [rec("A", "B", { in_plan: undefined }), rec("C", "D", { in_plan: undefined })] });
  assert.deepStrictEqual(h.movesNow(old).map((r) => r.player_in), ["B"], "a feed without in_plan falls back to the top move");
});

test("the board names every move, the captain and the chip, and links to FPL", () => {
  const html = harness({ rs: plan() }).movesThisWeekCard();
  for (const s of ["Davis", "De Cuyper", "Palmer", "Ødegaard", "Haaland", "Bench Boost", "Make transfers", "https://fpl/transfers", "https://fpl/my-team", "Nothing is submitted for you"]) assert.ok(html.includes(s), s);
  assert.ok(!html.includes("Ajer"), "an alternative is not part of the call");
});

test("a hold week says hold", () => {
  const html = harness({ rs: plan({ hold_vs_transfer_now: { recommended_action: "hold", transfer_now_value: -0.4, hold_value: 0 }, chip_evaluations: [{ chip_type: "free_hit", recommended: false }], chip_plan: [{ gameweek: 18, chip: "free_hit" }] }) }).movesThisWeekCard();
  assert.match(html, /aria-label="Hold"/);
  assert.match(html, /Free Hit is planned for GW18/);
  assert.ok(!html.includes("Davis"));
});

test("a rebuild chip replaces the single moves", () => {
  const html = harness({ rs: plan({ chip_evaluations: [{ chip_type: "wildcard", recommended: true, score: 7.5, timing: { available: true } }] }) }).movesThisWeekCard();
  assert.match(html, /Rebuild your squad/);
  assert.match(html, /href="#chip-wildcard"/);
  assert.ok(!html.includes("De Cuyper"));
});

test("a hit is spelled out, and no plan says so", () => {
  assert.match(harness({ rs: plan({ transfer_recommendations: [rec("A", "B", { cost: 4 })] }) }).movesThisWeekCard(), /Includes a \u22124 point hit/);
  assert.match(harness().movesThisWeekCard(), /No call for this team yet/);
});

test("signed uses a real minus sign and leaves nothing unsigned", () => {
  const { signed } = harness();
  assert.deepStrictEqual([signed(2.73), signed(-8.7), signed(0.04), signed(-0.04), signed(24, 0)], ["+2.7", "\u22128.7", "0.0", "0.0", "+24"]);
});

test("dayName reads a plain date as a day in the reader's calendar", () => {
  const { dayName } = harness(), d = new Date(), iso = (x) => `${x.getFullYear()}-${String(x.getMonth() + 1).padStart(2, "0")}-${String(x.getDate()).padStart(2, "0")}`;
  assert.strictEqual(dayName(iso(d)), "today");
  assert.strictEqual(dayName(iso(new Date(d.getFullYear(), d.getMonth(), d.getDate() - 1))), "yesterday");
  assert.strictEqual(dayName("2020-03-05"), "5 Mar");
  assert.strictEqual(dayName("not a date"), "not a date");
});

test("pointsNow: the live feed for the same gameweek, else the squad feed; the armband doubles either", () => {
  const team = { gameweek: 17 }, cap = { player_id: 411, event_points: 2, multiplier: 2 };
  const live = { gameweek: 17, players: [{ player_id: 411, live_points: 13, provisional_bonus: 3 }] };
  assert.deepStrictEqual(harness({ team }).pointsNow(cap), { points: 4, bonus: 0 });
  assert.deepStrictEqual(harness({ team, live }).pointsNow(cap), { points: 26, bonus: 6 });
  assert.deepStrictEqual(harness({ team, live: { ...live, gameweek: 18 } }).pointsNow(cap), { points: 4, bonus: 0 }, "another gameweek's live feed is ignored");
  assert.deepStrictEqual(harness({ team, live: { gameweek: 17, players: [{ player_id: 411 }] } }).pointsNow(cap), { points: 4, bonus: 0 }, "a live row without points falls back");
});

test("the board says when team news changed the call, and only then", () => {
  const news = { gw: 17, player_id: 9, player_name: "O'Riley <b>", start_chance: 10, changed_call: true }, team_news = { changed_call: true, without: "Davis → O'Riley <b>, captain Saka", players: [news, { ...news, player_name: "Bystander", changed_call: false }] };
  const html = harness({ rs: plan({ team_news }) }).movesThisWeekCard();
  assert.ok(html.includes("Team news changed this call: O&#39;Riley &lt;b&gt; (10% to start). Without it: Davis → O&#39;Riley &lt;b&gt;, captain Saka."), html);
  assert.ok(!html.includes("Bystander"));
  for (const quiet of [plan(), plan({ team_news: { ...team_news, changed_call: false } })]) assert.ok(!/team news/i.test(harness({ rs: quiet }).movesThisWeekCard()));
});
