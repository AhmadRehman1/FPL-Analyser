/* planner/solver.js
 *
 * Quick what-if suggestions for the Plan tab: the best one- and two-transfer moves for whatever
 * squad is on screen, valued by the points that squad would actually score. The week's real
 * recommendation comes from the engine (real_squad_<id>.json); this answers "what if I had
 * different players?" without a server.
 *
 * Pure and DOM-free: takes plain data in, returns plain data out, so it's testable without a
 * browser and swappable later for a wider search without touching any UI code.
 */
(function (root, factory) {
  if (typeof module !== "undefined" && module.exports) {
    module.exports = factory();
  } else {
    root.PlannerSolver = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var POINTS_PER_HIT = 4;

  /** Builds a lookup of playerUid/elementId -> { gw: ep } from projections_latest.json's own
   * `players` array (each row already carries per-gameweek EP bands -- see
   * scripts/export_projections.py's ProjectionRow.ep_per_gw). Keyed by `fpl_element_id` since
   * that's the id space app_players.json (and therefore this planner's squads) uses; a row
   * with no resolved element id is skipped (can't be joined to a squad player either way, same
   * "disclosed, not guessed" convention export_projections.py itself documents). */
  function projectionsByElementId(projectionsPayload) {
    var byElement = {};
    if (!projectionsPayload || !projectionsPayload.players) return byElement;
    projectionsPayload.players.forEach(function (row) {
      if (row.fpl_element_id == null) return;
      var byGw = {};
      (row.ep_per_gw || []).forEach(function (band) { byGw[band.gw] = band.ep; });
      byElement[row.fpl_element_id] = byGw;
    });
    return byElement;
  }

  /** Summed projected points for one player across `gameweeks` -- 0 for any gameweek with no
   * projection (e.g. a blank gameweek), never guessed. */
  function horizonEp(projByElement, elementId, gameweeks) {
    var byGw = projByElement[elementId];
    if (!byGw) return 0;
    return gameweeks.reduce(function (sum, gw) { return sum + (byGw[gw] || 0); }, 0);
  }

  var XI_MIN = { GKP: 1, DEF: 3, MID: 2, FWD: 1 };
  var XI_MAX = { GKP: 1, DEF: 5, MID: 5, FWD: 3 };
  var XI_SIZE = 11;
  var BENCH_RATE = 0.1; // how often a substitute's points end up counting

  /** Points these players would score over `gameweeks`: the best legal XI each week, the captain
   * twice, and the bench at the rate it gets used. This is what a transfer changes. Comparing two
   * players' own totals instead makes a dead bench spot look like the best thing to fix. */
  function squadPoints(playerIds, playersById, projByElement, gameweeks) {
    return gameweeks.reduce(function (total, gw) {
      var ranked = playerIds.map(function (id) {
        var p = playersById[id];
        return { pos: p ? p.position : null, ep: (projByElement[id] && projByElement[id][gw]) || 0, picked: false };
      }).filter(function (r) { return r.pos; }).sort(function (a, b) { return b.ep - a.ep; });
      var count = { GKP: 0, DEF: 0, MID: 0, FWD: 0 }, size = 0, points = 0, best = 0;
      function pick(r) {
        r.picked = true; count[r.pos]++; size++; points += r.ep;
        if (r.ep > best) best = r.ep;
      }
      ranked.forEach(function (r) { if (count[r.pos] < XI_MIN[r.pos]) pick(r); });
      ranked.forEach(function (r) { if (!r.picked && size < XI_SIZE && count[r.pos] < XI_MAX[r.pos]) pick(r); });
      ranked.forEach(function (r) { if (!r.picked) points += BENCH_RATE * r.ep; });
      return total + points + best;
    }, 0);
  }

  /** Whether real projection data actually covers this player pool at all -- lets the UI show
   * "no projections published yet" instead of a silently-zero suggestion list. */
  function hasProjections(projByElement) {
    return Object.keys(projByElement).length > 0;
  }

  /** Ranks every legal same-position replacement for one outgoing player by net horizon value
   * (EP gain minus this single transfer's own hit cost, i.e. treating it as the one extra
   * transfer beyond whatever's already free). `candidates` is the full player pool
   * (app_players.json rows); `ownedIds`/`ignoredIds` are Sets of player ids. */
  function candidatesForSlot(outPlayer, candidates, opts) {
    var ownedIds = opts.ownedIds || new Set();
    var ignoredIds = opts.ignoredIds || new Set();
    var bank = opts.bank || 0;
    var affordableUpTo = bank + outPlayer.price;
    return candidates.filter(function (p) {
      return p.position === outPlayer.position
        && p.id !== outPlayer.id
        && !ownedIds.has(p.id)
        && !ignoredIds.has(p.id)
        && p.price <= affordableUpTo + 1e-9;
    });
  }

  /** The best single replacement for each owned, unlocked player, ranked by how many more points
   * the squad would score over `opts.horizonGameweeks` (see squadPoints()), minus any hit. `state`
   * is a computeStateAtGameweek()-shaped object ({ squad, bank }); `opts.lockedIds`/`ignoredIds`
   * are Sets; `opts.freeTransfersAvailable` decides whether the move is free or a -4 hit. Moves
   * that don't come out ahead are dropped. At most `opts.maxSuggestions` (default 10). */
  function suggestTransfers(state, playersById, candidates, projByElement, opts) {
    opts = opts || {};
    var gameweeks = opts.horizonGameweeks || [];
    var lockedIds = opts.lockedIds || new Set();
    var ignoredIds = opts.ignoredIds || new Set();
    var maxClubCount = opts.maxClubCount || DEFAULT_MAX_CLUB_COUNT;
    var hitCost = (opts.freeTransfersAvailable || 0) >= 1 ? 0 : POINTS_PER_HIT;
    var owned = state.squad.map(function (h) { return h.playerId; });
    var ownedIds = new Set(owned);
    var clubs = clubCounts(owned, playersById);
    var before = squadPoints(owned, playersById, projByElement, gameweeks);
    var suggestions = [];

    owned.forEach(function (outId) {
      var outPlayer = playersById[outId];
      if (!outPlayer || lockedIds.has(outId)) return;
      var rest = owned.filter(function (id) { return id !== outId; });
      var best = null;
      candidatesForSlot(outPlayer, candidates, { ownedIds: ownedIds, ignoredIds: ignoredIds, bank: state.bank })
        .filter(function (p) { return p.team === outPlayer.team || (clubs[p.team] || 0) < maxClubCount; })
        .map(function (p) { return { player: p, ep: horizonEp(projByElement, p.id, gameweeks) }; })
        .sort(function (a, b) { return b.ep - a.ep; })
        .slice(0, SINGLE_SHORTLIST)
        .forEach(function (c) {
          var gain = squadPoints(rest.concat(c.player.id), playersById, projByElement, gameweeks) - before;
          if (best && gain <= best.gain) return;
          best = {
            outId: outPlayer.id, outName: outPlayer.web_name, inId: c.player.id, inName: c.player.web_name,
            gain: gain, cost: hitCost, net: gain - hitCost, priceDelta: c.player.price - outPlayer.price,
          };
        });
      if (best && best.net > 0) suggestions.push(best);
    });

    suggestions.sort(function (a, b) { return b.net - a.net; });
    return suggestions.slice(0, opts.maxSuggestions || 10);
  }

  function clubCounts(playerIds, playersById) {
    var counts = {};
    playerIds.forEach(function (id) {
      var p = playersById[id];
      if (p) counts[p.team] = (counts[p.team] || 0) + 1;
    });
    return counts;
  }

  // ==========================================================================================
  // Two transfers at once. Every pair of sales against every pair of buys is far too many to try on
  // a phone, so the buys are limited to the best few per position, all combinations are ranked by a
  // quick estimate, and the best of those are valued exactly with squadPoints(). Three or more at
  // once is the engine's job (src/fpl_quant/engine/planner.py), not this screen's.
  // ==========================================================================================

  var DEFAULT_CANDIDATE_POOL_LIMIT_PER_POSITION = 20;
  var DEFAULT_MAX_CLUB_COUNT = 3;
  var SINGLE_SHORTLIST = 12; // replacements valued in full for each player sold
  var PAIR_SHORTLIST = 300;  // two-for-two combinations valued in full

  /** Top-K candidates PER POSITION by horizon EP, among players not owned/locked/ignored --
   * the incoming side of a multi-transfer combo search. Exposed on its own (not just inlined
   * into suggestMultiTransfers) so its bounding behavior is directly testable. */
  function boundedIncomingPool(candidates, projByElement, horizonGameweeks, opts) {
    opts = opts || {};
    var excludeIds = opts.excludeIds || new Set();
    var limit = opts.candidatePoolLimitPerPosition || DEFAULT_CANDIDATE_POOL_LIMIT_PER_POSITION;
    var byPosition = {};
    candidates.forEach(function (p) {
      if (excludeIds.has(p.id)) return;
      var withEp = { player: p, ep: horizonEp(projByElement, p.id, horizonGameweeks) };
      (byPosition[p.position] = byPosition[p.position] || []).push(withEp);
    });
    var bounded = [];
    Object.keys(byPosition).forEach(function (pos) {
      byPosition[pos].sort(function (a, b) { return b.ep - a.ep; });
      bounded = bounded.concat(byPosition[pos].slice(0, limit));
    });
    return bounded;
  }

  /** All (i, j) pairs of a list with i < j -- the JS equivalent of Python's
   * itertools.combinations(list, 2), used both for the outgoing (owned) side and, when both
   * legs share a position, the incoming side too. */
  function pairs(list) {
    var out = [];
    for (var i = 0; i < list.length; i++) {
      for (var j = i + 1; j < list.length; j++) out.push([list[i], list[j]]);
    }
    return out;
  }

  /** Sell any 2 held, unlocked players and buy any 2 unignored ones in the same positions, ranked
   * by how many more points the squad would score over the horizon minus any hit. Arguments match
   * suggestTransfers(); `opts.candidatePoolLimitPerPosition` defaults to 20. */
  function suggestMultiTransfers(state, playersById, candidates, projByElement, opts) {
    opts = opts || {};
    var gameweeks = opts.horizonGameweeks || [];
    var lockedIds = opts.lockedIds || new Set();
    var ignoredIds = opts.ignoredIds || new Set();
    var maxClubCount = opts.maxClubCount || DEFAULT_MAX_CLUB_COUNT;
    var bank = state.bank || 0;
    var cost = Math.max(0, 2 - (opts.freeTransfersAvailable || 0)) * POINTS_PER_HIT;

    var owned = state.squad.map(function (h) { return h.playerId; });
    var clubs = clubCounts(owned, playersById);
    function value(ids) { return squadPoints(ids, playersById, projByElement, gameweeks); }
    var before = value(owned);

    // each player's worth to THIS squad: what selling him loses, what adding him would bring
    var sellable = owned.filter(function (id) { return playersById[id] && !lockedIds.has(id); }).map(function (id) {
      return { player: playersById[id], worth: before - value(owned.filter(function (x) { return x !== id; })) };
    });
    var incomingByPosition = {};
    boundedIncomingPool(candidates, projByElement, gameweeks, {
      excludeIds: new Set([...owned, ...ignoredIds]), candidatePoolLimitPerPosition: opts.candidatePoolLimitPerPosition,
    }).forEach(function (c) {
      c.worth = value(owned.concat(c.player.id)) - before;
      (incomingByPosition[c.player.position] = incomingByPosition[c.player.position] || []).push(c);
    });

    var combos = [];
    pairs(sellable).forEach(function (sold) {
      var a = sold[0], b = sold[1], posA = a.player.position, posB = b.player.position;
      var poolA = incomingByPosition[posA] || [], poolB = incomingByPosition[posB] || [], bought = [];
      if (posA === posB) bought = pairs(poolA);
      else poolA.forEach(function (x) { poolB.forEach(function (y) { bought.push([x, y]); }); });
      var money = a.player.price + b.player.price + bank;
      bought.forEach(function (pair) {
        var x = pair[0], y = pair[1];
        if (x.player.price + y.player.price > money + 1e-9) return;
        var change = {};
        [[a, -1], [b, -1], [x, 1], [y, 1]].forEach(function (m) { change[m[0].player.team] = (change[m[0].player.team] || 0) + m[1]; });
        if (Object.keys(change).some(function (club) { return change[club] > 0 && (clubs[club] || 0) + change[club] > maxClubCount; })) return;
        combos.push({ a: a, b: b, x: x, y: y, estimate: x.worth + y.worth - a.worth - b.worth });
      });
    });
    combos.sort(function (p, q) { return q.estimate - p.estimate; });

    var results = [];
    combos.slice(0, PAIR_SHORTLIST).forEach(function (c) {
      var sold = [c.a.player, c.b.player], bought = [c.x.player, c.y.player];
      var after = owned.filter(function (id) { return id !== sold[0].id && id !== sold[1].id; }).concat(bought[0].id, bought[1].id);
      var gain = value(after) - before;
      if (gain - cost <= 0) return;
      results.push({
        outIds: sold.map(function (p) { return p.id; }), outNames: sold.map(function (p) { return p.web_name; }),
        inIds: bought.map(function (p) { return p.id; }), inNames: bought.map(function (p) { return p.web_name; }),
        combinedPriceOut: sold[0].price + sold[1].price, combinedPriceIn: bought[0].price + bought[1].price,
        gain: gain, cost: cost, net: gain - cost,
      });
    });
    results.sort(function (a, b) { return b.net - a.net; });
    return results.slice(0, opts.maxSuggestions || 10);
  }

  return {
    POINTS_PER_HIT: POINTS_PER_HIT,
    projectionsByElementId: projectionsByElementId,
    horizonEp: horizonEp,
    squadPoints: squadPoints,
    hasProjections: hasProjections,
    candidatesForSlot: candidatesForSlot,
    suggestTransfers: suggestTransfers,
    boundedIncomingPool: boundedIncomingPool,
    suggestMultiTransfers: suggestMultiTransfers,
  };
});
