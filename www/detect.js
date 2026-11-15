/* Odczyt kart w telefonie: model wykrywa rogi kart (wartość + kolor) na powiększonych
   fragmentach zdjęcia, potem wykrycia są łączone w karty, a karty w graczy i karty wspólne. */
(function (root) {
  "use strict";
  var NAMES = ["10C","10D","10H","10S","2C","2D","2H","2S","3C","3D","3H","3S","4C","4D","4H","4S","5C","5D","5H","5S","6C","6D","6H","6S","7C","7D","7H","7S","8C","8D","8H","8S","9C","9D","9H","9S","AC","AD","AH","AS","JC","JD","JH","JS","KC","KD","KH","KS","QC","QD","QH","QS"];
  var SIZE = 640, session = null, loading = null;
  var CFG = { gpu: true, fracs: [0.5, 0.33, 0.25], overlap: 0.2, low: 0.3, accept: 0.5, acceptVoted: 0.35, bright: 0.015 };

  function code(n) { var r = n.slice(0, -1), s = n.slice(-1).toLowerCase(); return (r === "10" ? "T" : r) + s; }

  // Model liczymy na układzie graficznym (WebGPU), a gdy go nie ma albo liczy błędnie, na procesorze.
  var backend = null, modelBuf = null, gpuNote = "", GPU_KEY = "szanse.gpu.v1";
  function store(v) { try { if (v === undefined) return localStorage.getItem(GPU_KEY); localStorage.setItem(GPU_KEY, v); } catch (e) { return null; } }
  function make(ep) { return ort.InferenceSession.create(modelBuf, { executionProviders: [ep], graphOptimizationLevel: "all" }); }
  function load() {
    if (!loading) loading = (async function () {
      ort.env.wasm.wasmPaths = new URL("ort/", document.baseURI).href;
      ort.env.wasm.numThreads = 1;
      if (!modelBuf) modelBuf = new Uint8Array(await (await fetch("model.onnx")).arrayBuffer());
      if (CFG.gpu && navigator.gpu && store() !== "bad") {
        try { session = await make("webgpu"); backend = "webgpu"; return session; }
        catch (e) { gpuNote = String((e && e.message) || e).slice(0, 120); }
      }
      session = await make("wasm"); backend = "wasm";
      return session;
    })();
    return loading;
  }
  function reset() { loading = null; session = null; backend = null; }
  async function toCpu(why) {
    gpuNote = why; store("bad");
    session = await make("wasm"); backend = "wasm";
  }
  function feed(t) { var f = {}; f[session.inputNames[0]] = t; return f; }
  // Jednorazowe porównanie: ten sam fragment na układzie graficznym i na procesorze musi dać ten sam wynik.
  async function verifyGpu(tensorFactory) {
    if (backend !== "webgpu" || store() === "ok") return;
    var cpu = await make("wasm"), a, b;
    try {
      a = (await session.run(feed(tensorFactory())))[session.outputNames[0]].data;
      b = (await cpu.run(feed(tensorFactory())))[cpu.outputNames[0]].data;
    } catch (e) { session = cpu; backend = "wasm"; gpuNote = "błąd układu graficznego"; store("bad"); return; }
    var A = a.length / 56, worst = 0;
    for (var i = 4 * A; i < a.length; i++) { var d = Math.abs(a[i] - b[i]); if (!(d <= worst)) worst = d === d ? d : 1; }
    if (worst > 0.08) { session = cpu; backend = "wasm"; gpuNote = "układ graficzny liczył inaczej niż procesor"; store("bad"); }
    else { store("ok"); if (cpu.release) cpu.release(); }
  }

  // Mapa "jasnych" pikseli (karty są białe lub kremowe): pozwala pominąć fragmenty bez kart.
  function brightMap(src, W, H) {
    var k = 200 / Math.max(W, H), w = Math.max(1, Math.round(W * k)), h = Math.max(1, Math.round(H * k));
    var cv = document.createElement("canvas"); cv.width = w; cv.height = h;
    var x = cv.getContext("2d", { willReadFrequently: true }); x.drawImage(src, 0, 0, w, h);
    var d = x.getImageData(0, 0, w, h).data, m = new Uint8Array(w * h), hist = new Uint32Array(256), i;
    for (i = 0; i < w * h; i++) { var v = Math.min(d[i * 4], d[i * 4 + 1], d[i * 4 + 2]); m[i] = v; hist[v]++; }
    var need = w * h * 0.02, acc = 0, top = 255;
    for (i = 255; i >= 0; i--) { acc += hist[i]; if (acc >= need) { top = i; break; } }
    var thr = Math.max(110, top * 0.72);
    for (i = 0; i < w * h; i++) m[i] = m[i] >= thr ? 1 : 0;
    return { m: m, w: w, h: h, k: k };
  }
  function brightFrac(bm, x, y, s) {
    var x0 = Math.max(0, Math.floor(x * bm.k)), y0 = Math.max(0, Math.floor(y * bm.k)), x1 = Math.min(bm.w, Math.ceil((x + s) * bm.k)), y1 = Math.min(bm.h, Math.ceil((y + s) * bm.k)), n = 0, t = 0;
    for (var yy = y0; yy < y1; yy++) for (var xx = x0; xx < x1; xx++) { n += bm.m[yy * bm.w + xx]; t++; }
    return t ? n / t : 0;
  }

  function positions(len, s, overlap) {
    if (s >= len) return [0];
    var step = s * (1 - overlap), out = [], p = 0;
    while (p + s < len) { out.push(Math.round(p)); p += step; }
    out.push(len - s);
    return out;
  }
  function planTiles(W, H, bm) {
    var L = Math.max(W, H), tiles = [];
    CFG.fracs.forEach(function (f) {
      var s = Math.round(L * f);
      positions(H, s, CFG.overlap).forEach(function (y) {
        positions(W, s, CFG.overlap).forEach(function (x) {
          if (brightFrac(bm, x, y, s) >= CFG.bright) tiles.push({ x: x, y: y, s: s });
        });
      });
    });
    return tiles;
  }

  var tcv = null, tctx = null;
  function tileTensor(src, t, W, H) {
    if (!tcv) { tcv = document.createElement("canvas"); tcv.width = SIZE; tcv.height = SIZE; tctx = tcv.getContext("2d", { willReadFrequently: true }); }
    tctx.fillStyle = "rgb(114,114,114)"; tctx.fillRect(0, 0, SIZE, SIZE);
    var sw = Math.min(t.s, W - t.x), sh = Math.min(t.s, H - t.y), k = SIZE / t.s;
    tctx.imageSmoothingQuality = "high";
    tctx.drawImage(src, t.x, t.y, sw, sh, 0, 0, sw * k, sh * k);
    var d = tctx.getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE, a = new Float32Array(3 * n);
    for (var i = 0; i < n; i++) { a[i] = d[i * 4] / 255; a[n + i] = d[i * 4 + 1] / 255; a[2 * n + i] = d[i * 4 + 2] / 255; }
    return new ort.Tensor("float32", a, [1, 3, SIZE, SIZE]);
  }

  function iou(a, b) {
    var x0 = Math.max(a.x0, b.x0), y0 = Math.max(a.y0, b.y0), x1 = Math.min(a.x1, b.x1), y1 = Math.min(a.y1, b.y1);
    var i = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
    return i / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - i + 1e-9);
  }

  // Wykrycia tego samego rogu z różnych fragmentów głosują na wartość karty.
  function mergePips(dets) {
    dets.sort(function (a, b) { return b.conf - a.conf; });
    var groups = [];
    dets.forEach(function (d) {
      var dx = (d.x0 + d.x1) / 2, dy = (d.y0 + d.y1) / 2, ds = Math.max(d.x1 - d.x0, d.y1 - d.y0);
      for (var i = 0; i < groups.length; i++) {
        var b = groups[i].box, bs = Math.max(b.x1 - b.x0, b.y1 - b.y0);
        if (iou(b, d) > 0.35 || Math.hypot((b.x0 + b.x1) / 2 - dx, (b.y0 + b.y1) / 2 - dy) < 0.6 * Math.max(ds, bs)) { groups[i].items.push(d); return; }
      }
      groups.push({ box: d, items: [d] });
    });
    return groups.map(function (g) {
      var sum = {}, mx = {}, cnt = {};
      g.items.forEach(function (d) { sum[d.cls] = (sum[d.cls] || 0) + d.conf; mx[d.cls] = Math.max(mx[d.cls] || 0, d.conf); cnt[d.cls] = (cnt[d.cls] || 0) + 1; });
      var best = Object.keys(sum).sort(function (a, b) { return sum[b] - sum[a]; })[0];
      var b = g.box;
      return { cls: +best, conf: mx[best], votes: cnt[best], x: (b.x0 + b.x1) / 2, y: (b.y0 + b.y1) / 2, size: Math.max(b.x1 - b.x0, b.y1 - b.y0) };
    });
  }
  // Każda karta ma dwa rogi; w talii jest tylko jedna karta danej wartości i koloru.
  function pipsToCards(pips, bm) {
    var by = {};
    pips.forEach(function (p) { (by[p.cls] = by[p.cls] || []).push(p); });
    var cards = [];
    Object.keys(by).forEach(function (c) {
      var list = by[c].sort(function (a, b) { return (b.conf + 0.1 * b.votes) - (a.conf + 0.1 * a.votes); }), top = list[0];
      var near = list.filter(function (p) { return Math.hypot(p.x - top.x, p.y - top.y) < 12 * top.size; });
      var conf = top.conf, votes = near.reduce(function (s, p) { return s + p.votes; }, 0);
      if (!(conf >= CFG.accept || (votes >= 2 && conf >= CFG.acceptVoted))) return;
      cards.push({ code: code(NAMES[c]), conf: conf, votes: votes, px: top.x, py: top.y, size: top.size, near: near });
    });
    // ten sam róg odczytany jako dwie różne karty: zostaje mocniejszy odczyt
    cards.sort(function (a, b) { return b.votes * b.conf - a.votes * a.conf; });
    var kept = [];
    cards.forEach(function (c) {
      var red = function (k) { return k[1] === "h" || k[1] === "d"; };
      var clash = kept.some(function (k) {
        var d = Math.hypot(k.px - c.px, k.py - c.py), sz = Math.max(k.size, c.size);
        return d < 0.8 * sz || (k.code[0] === c.code[0] && red(k.code) === red(c.code) && d < 2.5 * sz && c.votes * c.conf < 0.7 * k.votes * k.conf);
      });
      if (!clash) kept.push(c);
    });
    // środek karty: z dwóch rogów albo szukany w jasnym obszarze obok pojedynczego rogu
    var diags = [];
    kept.forEach(function (c) {
      var far = null, fd = 0;
      c.near.forEach(function (p) { var d = Math.hypot(p.x - c.px, p.y - c.py); if (d > fd) { fd = d; far = p; } });
      if (far && fd > 3 * c.size) { c.x = (c.px + far.x) / 2; c.y = (c.py + far.y) / 2; c.two = true; diags.push(fd); }
    });
    diags.sort(function (a, b) { return a - b; });
    var sizes = kept.map(function (c) { return c.size; }).sort(function (a, b) { return a - b; });
    var diag = diags.length ? diags[diags.length >> 1] : 6.5 * (sizes[sizes.length >> 1] || 60);
    kept.forEach(function (c) {
      if (c.two) return;
      // z rogu karty jasno jest tylko w stronę jej środka: bierzemy średni kierunek jasnych próbek
      var vx = 0, vy = 0, r = 2.2 * c.size;
      for (var a = 0; a < 24; a++) {
        var ux = Math.cos(a * Math.PI / 12), uy = Math.sin(a * Math.PI / 12);
        var f = brightFrac(bm, c.px + ux * r - c.size, c.py + uy * r - c.size, 2 * c.size), w = f * f;
        vx += ux * w; vy += uy * w;
      }
      var n = Math.hypot(vx, vy);
      if (n > 0.6) { c.x = c.px + vx / n * r; c.y = c.py + vy / n * r; } else { c.x = c.px; c.y = c.py; }
    });
    kept.forEach(function (c) { c.pips = c.near.length; delete c.near; });
    return kept;
  }

  // Podział kart na grupy: szukamy takiego progu odległości, przy którym wychodzi
  // jedna grupa 3-5 kart (karty wspólne) i same pary (gracze).
  function groupCards(cards) {
    var n = cards.length;
    if (!n) return { board: [], players: [] };
    var parent = cards.map(function (_, i) { return i; });
    function find(a) { while (parent[a] !== a) a = parent[a] = parent[parent[a]]; return a; }
    var edges = [];
    for (var i = 0; i < n; i++) for (var j = i + 1; j < n; j++) edges.push([Math.hypot(cards[i].x - cards[j].x, cards[i].y - cards[j].y), i, j]);
    edges.sort(function (a, b) { return a[0] - b[0]; });
    function snapshot() {
      var g = {}; for (var i = 0; i < n; i++) (g[find(i)] = g[find(i)] || []).push(i);
      return Object.keys(g).map(function (k) { return g[k]; });
    }
    function score(groups) {
      var big = groups.filter(function (g) { return g.length >= 3; }), s = 0;
      if (big.length > 1) return -1e9;
      groups.forEach(function (g) {
        if (g.length > 5) s += 5 * 1.6 - (g.length - 5) * 2.5;
        else if (g.length >= 3) s += g.length * 1.6;
        else if (g.length === 2) s += 2;
        else s -= 0.6;
      });
      return s;
    }
    var best = snapshot(), bestScore = score(best);
    edges.forEach(function (e, idx) {
      var a = find(e[1]), b = find(e[2]);
      if (a === b) return;
      parent[a] = b;
      var next = edges[idx + 1] ? edges[idx + 1][0] : e[0] * 2, snap = snapshot(), sc = score(snap) + Math.min(0.5, (next - e[0]) / (e[0] + 1) * 0.25);
      if (sc > bestScore) { best = snap; bestScore = sc; }
    });
    // samotne karty leżące blisko siebie to najpewniej jedna ręka
    var singles = best.filter(function (g) { return g.length === 1; });
    singles.forEach(function (g) {
      if (g.length !== 1) return;
      var me = cards[g[0]], bestD = Infinity, mate = null;
      singles.forEach(function (o) { if (o === g || o.length !== 1) return; var c = cards[o[0]], dd = Math.hypot(c.x - me.x, c.y - me.y); if (dd < bestD) { bestD = dd; mate = o; } });
      if (mate && bestD < 5.5 * Math.max(me.size, cards[mate[0]].size)) { g.push(mate[0]); mate.length = 0; }
    });
    best = best.filter(function (g) { return g.length; });
    var board = [], players = [];
    best.forEach(function (g) {
      var cs = g.map(function (i) { return cards[i]; });
      if (g.length >= 3) board = orderRow(cs);
      else players.push({ cards: cs.map(function (c) { return c.code; }), x: avg(cs, "x"), y: avg(cs, "y") });
    });
    // gracze zgodnie z ruchem wskazówek zegara, zaczynając od lewego dolnego rogu
    var cx = avg(cards, "x"), cy = avg(cards, "y");
    players.sort(function (a, b) { return ang(a) - ang(b); });
    function ang(p) { var t = Math.atan2(p.y - cy, p.x - cx) - Math.PI * 0.75; return ((t % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI); }
    return { board: board.map(function (c) { return c.code; }), players: players };
  }
  function avg(a, f) { return a.reduce(function (s, c) { return s + c[f]; }, 0) / a.length; }
  // Kolejność w rzędzie: rzut na główny kierunek rzędu. Liczymy po wykrytych rogach kart,
  // bo w rzędzie zachodzących kart widać zwykle ten sam róg każdej z nich.
  function orderRow(cs) {
    var mx = avg(cs, "px"), my = avg(cs, "py"), sxx = 0, syy = 0, sxy = 0;
    cs.forEach(function (c) { var dx = c.px - mx, dy = c.py - my; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; });
    var th = 0.5 * Math.atan2(2 * sxy, sxx - syy), ux = Math.cos(th), uy = Math.sin(th);
    if (Math.abs(ux) >= Math.abs(uy) ? ux < 0 : uy < 0) { ux = -ux; uy = -uy; }   // od lewej albo od góry
    return cs.slice().sort(function (a, b) { return (a.px * ux + a.py * uy) - (b.px * ux + b.py * uy); });
  }

  // src: ImageBitmap / canvas / img. Zwraca {board, players, cards, tiles, ms}.
  async function detect(src, W, H, onProgress) {
    await load();
    var t0 = performance.now(), bm = brightMap(src, W, H), tiles = planTiles(W, H, bm), dets = [];
    if (tiles.length) await verifyGpu(function () { return tileTensor(src, tiles[0], W, H); });
    for (var ti = 0; ti < tiles.length; ti++) {
      var t = tiles[ti], res;
      try { res = await session.run(feed(tileTensor(src, t, W, H))); }
      catch (e) {
        if (backend !== "webgpu") throw e;
        await toCpu("błąd układu graficznego w trakcie odczytu");
        res = await session.run(feed(tileTensor(src, t, W, H)));
      }
      var out = session.outputNames[0], o = res[out].data, A = res[out].dims[2], k = t.s / SIZE;
      for (var a = 0; a < A; a++) {
        var best = 0, bc = -1;
        for (var c = 0; c < 52; c++) { var v = o[(4 + c) * A + a]; if (v > best) { best = v; bc = c; } }
        if (best < CFG.low) continue;
        var cx = o[a] * k + t.x, cy = o[A + a] * k + t.y, w = o[2 * A + a] * k, h = o[3 * A + a] * k;
        dets.push({ cls: bc, conf: best, x0: cx - w / 2, y0: cy - h / 2, x1: cx + w / 2, y1: cy + h / 2 });
      }
      if (onProgress) onProgress(ti + 1, tiles.length);
      await new Promise(function (r) { setTimeout(r, 0); });
    }
    var cards = pipsToCards(mergePips(dets), bm), g = groupCards(cards);
    return { board: g.board, players: g.players, cards: cards, tiles: tiles.length, ms: Math.round(performance.now() - t0), W: W, H: H, backend: backend, gpuNote: gpuNote };
  }

  root.Detector = { load: load, detect: detect, reset: reset, config: CFG, info: function () { return { backend: backend, gpuNote: gpuNote, hasGpu: !!navigator.gpu }; }, forgetGpuCheck: function () { try { localStorage.removeItem(GPU_KEY); } catch (e) {} } };
})(window);
