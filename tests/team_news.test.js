// What the app says when the engine was told team news (data/engine/news.csv, by way of
// projections_latest.json): on the player sheet, his flag, his row and the squad's list on Home.

const { test } = require("node:test");
const assert = require("node:assert");
const { extractHtmlFn, extractHtmlConst } = require("./_extract_html_fn");
const { icon, kit } = require("../assets/ui.js");

const FNS = ["projectionsByElementId", "newsFor", "newsText", "newsSource", "newsNote", "newsTag", "playerFlag", "playerTags", "flagRow",
  "flagStripBlock", "flaggedSquadRows", "squadPlayerIds", "newsBlock", "arrows", "dayName", "escapeHtml", "secHead"];
const CONSTS = ["newsNow", "newsChance", "inDoubt", "isFlagged", "isSevereFlag", "INJURY_STATUS_LABEL"];

const NEWS = { gw: 18, start_chance: 10, reason: "Benched in most line-ups", source: "BBC Sport https://www.bbc.co.uk/sport", added: "2026-01-05", ep_before: 5.23, ep: 1.4 };
const FIT = { id: 1, web_name: "Saka", team: "ARS", status: "a" }, HURT = { id: 2, web_name: "Rice", team: "ARS", status: "d", chance_of_playing_next_round: 75, news: "Knock" };

function app({ news, on = 1, projections = true, rs = null } = {}) {
  const players = [1, 2].map((id) => ({ fpl_element_id: id, ep_per_gw: [], ...(news && id === on ? { news: [news].flat() } : {}) }));
  const sandbox = {
    icon, kit, state: { playersById: { 1: FIT, 2: HURT }, projections: projections ? { players } : null, team: { squad: [{ player_id: 1 }] }, decision: null },
    tickerStartGw: () => 18, activePosture: () => "balanced", activeRealSquad: () => rs, signed: String,
    fmtTime: (iso, opts) => new Date(iso).toLocaleString("en-GB", opts),
  };
  const keys = Object.keys(sandbox), src = ["let _projMapCache = { src: undefined, map: new Map() };", ...CONSTS.map(extractHtmlConst), ...FNS.map(extractHtmlFn)].join("\n");
  return new Function(...keys, `${src}\nreturn { ${[...FNS, "newsNow"].join(", ")} };`)(...keys.map((k) => sandbox[k]));
}

test("the player sheet says what was heard, from whom, when, and what it did", () => {
  const html = app({ news: NEWS }).newsNote(NEWS);
  for (const s of ["Team news for GW18: 10% chance of starting", "Benched in most line-ups", ">BBC Sport</a>, 5 Jan", "from 5.2 to 1.4"]) assert.ok(html.includes(s), s);
  assert.match(html, /<a href="https:\/\/www\.bbc\.co\.uk\/sport" target="_blank" rel="noopener noreferrer">/);
});

test("only a web address becomes a link", () => {
  const { newsSource } = app();
  assert.deepStrictEqual(newsSource("https://www.bbc.co.uk/x"), { name: "bbc.co.uk", href: "https://www.bbc.co.uk/x" });
  for (const s of ["javascript:alert(1)", "data:text/html,x", "//evil.example", "Press conference", "https://", "Tip javascript:https://x"]) assert.strictEqual(newsSource(s).href, null, s);
  assert.deepStrictEqual(newsSource(null), { name: "", href: null });
});

test("nothing typed into the news reaches the page as markup", () => {
  const x = '"><img src=x onerror=alert(1)>', bad = { ...NEWS, gw: 18, start_chance: "10<img", reason: x, source: `${x} https://a.example/"onmouseover="x`, added: x };
  const h = app({ news: bad }), all = [h.newsNote(bad), h.newsTag(FIT), h.playerTags(FIT), h.flagRow(FIT), h.flagRow(HURT), h.newsBlock()].join("");
  assert.ok(!all.includes("<img") && !all.includes('"onmouseover'), all);
});

test("a doubt marks a fit player on the pitch, in lists and among the flags; a likely start doesn't", () => {
  const h = app({ news: NEWS });
  assert.deepStrictEqual(h.playerFlag(1), { text: "10%", doubt: true, title: "Team news: 10% chance of starting. Benched in most line-ups (BBC Sport)" });
  assert.match(h.playerTags(FIT), /10% to start/);
  assert.match(h.newsBlock(), /Flags and team news now[\s\S]*Saka[\s\S]*Benched in most line-ups/);
  const likely = app({ news: { ...NEWS, start_chance: 95 } });
  assert.strictEqual(likely.playerFlag(1), null);
  assert.strictEqual(likely.newsTag(FIT), "");
});

test("FPL's flag keeps its marker and the news is added to it", () => {
  const h = app({ news: NEWS, on: 2 }), flag = h.playerFlag(2);
  assert.strictEqual(flag.text, "75%");
  assert.match(flag.title, /^Knock\. Team news: 10%/);
  assert.match(h.flagRow(HURT), /Knock[\s\S]*Team news: 10% chance of starting[\s\S]*Doubtful/);
});

test("Home lists a player the call turned on even when he isn't in the squad, and says if the call stood", () => {
  const rs = { team_news: { changed_call: false, without: null, players: [{ player_id: 2 }] } };
  const html = app({ news: NEWS, on: 2, rs }).newsBlock();
  assert.match(html, /Rice[\s\S]*didn't change the call/);
});

test("no news, a gameweek that is over, or a feed from before the field existed: nothing", () => {
  for (const h of [app(), app({ projections: false }), app({ news: { ...NEWS, gw: 17 } })]) {
    assert.deepStrictEqual(h.newsFor(1), []);
    assert.strictEqual(h.playerFlag(1), null);
    assert.strictEqual(h.newsBlock(), "");
    assert.ok(!/team news/i.test(h.flagRow(HURT) + h.playerTags(HURT) + h.playerFlag(2).title));
  }
});
