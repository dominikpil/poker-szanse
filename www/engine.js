/* Silnik pokerowy: ocena układów Texas Hold'em i liczenie szans. */
(function (root) {
  "use strict";
  var RANKS = "23456789TJQKA", SUITS = "shdc";
  var NAMES = ["Wysoka karta", "Para", "Dwie pary", "Trójka", "Strit", "Kolor", "Full", "Kareta", "Poker"];

  // Karta = liczba 0..51: rank = c >> 2 (0 = dwójka, 12 = as), kolor = c & 3.
  function parse(s) {
    if (typeof s !== "string") return null;
    s = s.trim().replace(/^10/, "T");
    if (s.length !== 2) return null;
    var r = RANKS.indexOf(s[0].toUpperCase()), u = SUITS.indexOf(s[1].toLowerCase());
    return r < 0 || u < 0 ? null : r * 4 + u;
  }
  function str(c) { return RANKS[c >> 2] + SUITS[c & 3]; }

  function straightHi(mask) {
    for (var hi = 12; hi >= 4; hi--) if (((mask >> (hi - 4)) & 31) === 31) return hi;
    return (mask & 0x100f) === 0x100f ? 3 : -1; // A-2-3-4-5
  }
  function pack(cat, a, b, c, d, e) {
    return ((((cat * 16 + (a > 0 ? a : 0)) * 16 + (b > 0 ? b : 0)) * 16 + (c > 0 ? c : 0)) * 16 + (d > 0 ? d : 0)) * 16 + (e > 0 ? e : 0);
  }

  var rc = new Int8Array(13);
  // Zwraca liczbę: większa = mocniejszy układ. Działa dla 2-7 kart.
  function evaluate(cards) {
    var i, r, mask = 0, s0 = 0, s1 = 0, s2 = 0, s3 = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    for (i = 0; i < 13; i++) rc[i] = 0;
    for (i = 0; i < cards.length; i++) {
      var c = cards[i], bit = 1 << (c >> 2);
      rc[c >> 2]++; mask |= bit;
      switch (c & 3) {
        case 0: s0 |= bit; n0++; break;
        case 1: s1 |= bit; n1++; break;
        case 2: s2 |= bit; n2++; break;
        default: s3 |= bit; n3++;
      }
    }
    var fm = n0 >= 5 ? s0 : n1 >= 5 ? s1 : n2 >= 5 ? s2 : n3 >= 5 ? s3 : 0;
    if (fm) {
      var sf = straightHi(fm);
      if (sf >= 0) return pack(8, sf);
    }
    var q = -1, t1 = -1, t2 = -1, p1 = -1, p2 = -1, p3 = -1, k = [], cnt;
    for (r = 12; r >= 0; r--) {
      cnt = rc[r];
      if (cnt === 4) q = r;
      else if (cnt === 3) { if (t1 < 0) t1 = r; else if (t2 < 0) t2 = r; }
      else if (cnt === 2) { if (p1 < 0) p1 = r; else if (p2 < 0) p2 = r; else if (p3 < 0) p3 = r; }
      else if (cnt === 1) k.push(r);
    }
    if (q >= 0) {
      var kq = -1;
      for (r = 12; r >= 0; r--) if (r !== q && rc[r]) { kq = r; break; }
      return pack(7, q, kq);
    }
    if (t1 >= 0 && (t2 >= 0 || p1 >= 0)) return pack(6, t1, Math.max(t2, p1));
    if (fm) {
      var f = [];
      for (r = 12; r >= 0 && f.length < 5; r--) if (fm & (1 << r)) f.push(r);
      return pack(5, f[0], f[1], f[2], f[3], f[4]);
    }
    var st = straightHi(mask);
    if (st >= 0) return pack(4, st);
    if (t1 >= 0) return pack(3, t1, k[0], k[1]);
    if (p2 >= 0) return pack(2, p1, p2, Math.max(p3, k.length ? k[0] : -1));
    if (p1 >= 0) return pack(1, p1, k[0], k[1], k[2]);
    return pack(0, k[0], k[1], k[2], k[3], k[4]);
  }

  function handName(cards) {
    var v = evaluate(cards), cat = Math.floor(v / 1048576);
    if (cat === 8 && ((v >> 16) & 15) === 12) return "Poker królewski";
    return NAMES[cat];
  }

  function choose(n, k) {
    var r = 1;
    for (var i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
    return Math.round(r);
  }

  // players: [[c, c], ...], board: [c, ...] (0-5 kart).
  // Zwraca dla każdego gracza: win (sam wygrywa), tie (dzieli pulę), equity (udział w puli).
  function equity(players, board, opts) {
    opts = opts || {};
    var samples = opts.samples || 30000, exactLimit = opts.exactLimit || 200000;
    var rnd = opts.random || Math.random;
    var np = players.length, need = 5 - board.length, i;
    var used = {}, deck = [];
    board.forEach(function (c) { used[c] = 1; });
    players.forEach(function (p) { used[p[0]] = 1; used[p[1]] = 1; });
    for (i = 0; i < 52; i++) if (!used[i]) deck.push(i);

    var win = new Float64Array(np), tie = new Float64Array(np), eq = new Float64Array(np);
    var total = 0, hand = new Array(7), sc = new Array(np);
    for (i = 0; i < board.length; i++) hand[2 + i] = board[i];
    var off = 2 + board.length;

    function showdown() {
      var best = -1, nb = 0, j;
      for (j = 0; j < np; j++) {
        hand[0] = players[j][0]; hand[1] = players[j][1];
        var s = evaluate(hand);
        sc[j] = s;
        if (s > best) { best = s; nb = 1; } else if (s === best) nb++;
      }
      for (j = 0; j < np; j++) if (sc[j] === best) {
        if (nb === 1) win[j]++; else tie[j]++;
        eq[j] += 1 / nb;
      }
      total++;
    }

    var combos = choose(deck.length, need), exact = combos <= exactLimit;
    if (exact) {
      (function rec(start, depth) {
        if (depth === need) return showdown();
        for (var a = start; a <= deck.length - (need - depth); a++) {
          hand[off + depth] = deck[a];
          rec(a + 1, depth + 1);
        }
      })(0, 0);
    } else {
      var n = deck.length;
      for (var t = 0; t < samples; t++) {
        for (i = 0; i < need; i++) {
          var j = i + Math.floor(rnd() * (n - i)), tmp = deck[i];
          deck[i] = deck[j]; deck[j] = tmp;
          hand[off + i] = deck[i];
        }
        showdown();
      }
    }
    var out = [];
    for (i = 0; i < np; i++) out.push({ win: win[i] / total, tie: tie[i] / total, equity: eq[i] / total });
    return { players: out, total: total, exact: exact };
  }

  var api = { RANKS: RANKS, SUITS: SUITS, parse: parse, str: str, evaluate: evaluate, handName: handName, equity: equity };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Poker = api;
})(typeof window !== "undefined" ? window : this);
