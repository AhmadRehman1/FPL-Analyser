// The rules behind the Fixtures and Leagues screens, extracted from index.html: whose score to
// believe, whose points to show, which gameweek to open, and how a place in a league is put in words.

const { test } = require("node:test");
const assert = require("node:assert");
const { extractHtmlFn, extractHtmlConst } = require("./_extract_html_fn");

const FNS = ["escapeHtml", "liveBonusFor", "matchState", "pointsFrom", "matchesGw", "runEnds", "ordinal", "rankMove", "leagueGap"];
const CONSTS = ["MATCH_MS", "liveFor", "byShort"];

function load(state) {
  const src = `const icon = (name, size, label) => "[" + label + "]";\n${CONSTS.map(extractHtmlConst).join("\n")}\n${FNS.map(extractHtmlFn).join("\n")}`;
  return new Function("state", `${src}\nreturn { ${FNS.join(", ")} };`)(state);
}

const ago = (hours) => new Date(Date.now() - hours * 3600e3).toISOString();
const match = (hours, home, away, finished = false) => ({
  kickoff_time: hours == null ? null : ago(hours), finished,
  home: { short_name: "ARS", score: home }, away: { short_name: "CHE", score: away },
});
const liveRow = (home, away, extra) => ({ home: { short_name: "ARS", score: home }, away: { short_name: "CHE", score: away }, finished: false, minute: null, ...extra });

test("matchState: the live feed's score comes before the fixture list's", () => {
  const { matchState } = load({ live: { gameweek: 17, fixtures: [liveRow(2, 1, { minute: 67 })] } });
  assert.deepStrictEqual(matchState(match(1, 0, 0), 17), { score: [2, 1], started: true, playing: true, note: "67\u2032" });
  // the same clubs in another gameweek must not pick it up
  assert.deepStrictEqual(matchState(match(1, 0, 0), 18).score, [0, 0]);
});

test("matchState: before, during, after, and while the bonus is being settled", () => {
  const { matchState } = load({ live: null });
  assert.deepStrictEqual(matchState(match(-3, null, null), 17), { score: null, started: false, playing: false, note: "" });
  assert.strictEqual(matchState(match(1, 1, 0), 17).note, "In play");
  assert.strictEqual(matchState(match(3, 1, 0), 17).note, "Bonus due");
  assert.strictEqual(matchState(match(30, 1, 0, true), 17).note, "FT");
  // postponed, and an older snapshot with no score fields at all
  assert.strictEqual(matchState(match(null, null, null), 17).started, false);
  assert.strictEqual(matchState({ kickoff_time: ago(30), home: { short_name: "ARS" }, away: { short_name: "CHE" } }, 17).score, null);
});

test("pointsFrom: live points while matches are on, the team feed otherwise", () => {
  const captain = { player_id: 1, in_xi: true, multiplier: 2, event_points: 0 }, bench = { player_id: 2, in_xi: false, multiplier: 0, event_points: 6 };
  const team = { gameweek: 17 };
  const live = (rows) => load({ team, live: { gameweek: 17, players: rows } }).pointsFrom;
  assert.strictEqual(live([{ player_id: 1, live_points: 13, provisional_bonus: 3, contribution: 26 }])(captain, 17), 26);
  // an older snapshot without contribution: what the app always showed, bonus included and doubled
  assert.strictEqual(live([{ player_id: 1, provisional_bonus: 3 }])({ ...captain, event_points: 10 }, 17), 26);
  assert.strictEqual(live([])(bench, 17), null, "the team feed can be two hours behind");
  // a live feed for another gameweek is never applied
  assert.strictEqual(load({ team, live: { gameweek: 18, players: [{ player_id: 1, contribution: 99, provisional_bonus: 3 }] } }).pointsFrom({ ...captain, event_points: 5 }, 17), 10);
  assert.strictEqual(load({ team, live: null }).pointsFrom(bench, 17), 6);
  assert.strictEqual(load({ team, live: null }).pointsFrom(captain, 16), null);
});

test("matchesGw: your pick, else the live gameweek, else the first with a match to finish", () => {
  const fixtures = [{ gameweek: 16, fixtures: [match(100, 1, 0, true)] }, { gameweek: 17, fixtures: [match(20, 2, 2, true), match(-4, null, null)] }, { gameweek: 18, fixtures: [match(-90, null, null)] }];
  assert.strictEqual(load({ fixtures, live: null }).matchesGw(), 17, "still being played, although its deadline has gone");
  assert.strictEqual(load({ fixtures, live: { gameweek: 16 } }).matchesGw(), 16);
  assert.strictEqual(load({ fixtures, live: { gameweek: 16 }, fixturesGw: 18 }).matchesGw(), 18);
  assert.strictEqual(load({ fixtures: fixtures.slice(0, 1), live: null }).matchesGw(), 16, "season over: the last one");
});

test("runEnds never splits a tie", () => {
  const { runEnds } = load({});
  const rows = (scores) => scores.map((score, i) => ({ short: String.fromCharCode(65 + i), score }));
  const names = (scores, hard) => runEnds(rows(scores), hard).map((r) => r.short).join("");
  assert.strictEqual(names([1, 2, 3, 4, 5, 6, 7, 8]), "ABC");
  assert.strictEqual(names([1, 2, 3, 3, 5, 6, 7, 8]), "AB");
  assert.strictEqual(names([1, 2, 3, 4, 5, 6, 7, 8], true), "HGF");
  assert.strictEqual(names([1, 1, 1, 1, 1, 1, 1, 1]), "", "everyone level: no best run to name");
});

test("rankMove: a new joiner has no old place, so no arrow", () => {
  const { rankMove } = load({});
  assert.match(rankMove({ rank: 3, last_rank: 10 }), /up.*\[Up\]7/);
  assert.match(rankMove({ rank: 5, last_rank: 3 }), /down.*\[Down\]2/);
  for (const last_rank of [0, null, undefined, 5]) assert.strictEqual(rankMove({ rank: 5, last_rank }), "");
});

test("leagueGap: who is next either side, by how much", () => {
  const { leagueGap } = load({ profile: { total_points: 912 } });
  const r = (rank, player_name, total, extra) => ({ rank, player_name, entry_name: `${player_name} FC`, total, is_you: false, ...extra });
  const me = r(2, "Me", 912, { is_you: true });
  assert.strictEqual(leagueGap({ standings: [r(1, "Ann", 962), me, r(3, "Bob", 907)] }), "<b>50</b> behind Ann, <b>5</b> ahead of Bob");
  assert.strictEqual(leagueGap({ standings: [r(1, "Ann", 912), me] }), "Level with Ann");
  assert.strictEqual(leagueGap({ standings: [me] }), "Nobody else has joined yet");
  assert.strictEqual(leagueGap({ standings: [me, r(3, "Me", 872, { entry_name: "My other team" })] }), "<b>40</b> ahead of My other team");
  assert.strictEqual(leagueGap({ standings: [me, r(3, "<img src=x>", 900)] }), "<b>12</b> ahead of &lt;img src=x&gt;");
  // a big league sends its top 50 and you are not in it
  assert.strictEqual(leagueGap({ standings: [r(49, "Ann", 1104), r(50, "Bob", 1103)] }), "50th has 1,103 points, you have 912 this season");
});

test("ordinal", () => {
  const { ordinal } = load({});
  assert.deepStrictEqual([1, 2, 3, 4, 11, 12, 13, 21, 112, 5755].map(ordinal), ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "112th", "5,755th"]);
});
