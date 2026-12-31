// Free-vertex zones: the exact integer model of the run-time opening walk (a port of freezoneint.py).
// render(L, z0, px, py, a, E) -> {img, side, zone}: img 1 = white; side/zone: who drew each pixel (-1 none).
(function (root) {
  const W = 96, H = 64, NA = 1024, NEAR = 16, FOC = 960, SB = 15;
  const SIN = Array.from({length: NA}, (_, k) => Math.round(16384 * Math.sin(2 * Math.PI * k / NA)));
  const fd = (a, b) => Math.floor(a / b);                       // Python's //
  function render(L, z0, px, py, a, E, outside) {
    if (!outside) outside = new Set();
    const sb = L.sb, verts = L.verts, hts = L.hts, zb = L.zb, offs = L.offs;
    const sn = SIN[((a % NA) + NA) % NA], cs = SIN[(((a + NA / 4) % NA) + NA) % NA];
    const img = new Uint8Array(W * H), side = new Int16Array(W * H).fill(-1), zone = new Int16Array(W * H).fill(-1);
    const lastrun = new Array(W).fill(null), span = Array.from({length: W}, () => [0, 0]), CR = [], vc = new Map();
    const fill = (k, a_, b_, g) => { for (let r = (a_ + 8) >> 4; r < (b_ + 8) >> 4; r++) if (r >= 0 && r < H) { img[r * W + k] = 1; side[r * W + k] = g; } };
    const own = (k, a_, b_, zi) => { for (let r = Math.max(0, (a_ + 8) >> 4); r < Math.min(H, (b_ + 8) >> 4); r++) { zone[r * W + k] = zi; side[r * W + k] = -1; } };
    function vert(k) {
      if (!vc.has(k)) { const dx = 16 * verts[k][0] - px, dy = 16 * verts[k][1] - py;
        vc.set(k, [fd(dx * cs - dy * sn, 16384), fd(dx * sn + dy * cs, 16384)]); }
      return vc.get(k);
    }
    function sideRec(g) {
      const o = SB * g;
      return [sb[o] | sb[o + 1] << 8, sb[o + 2] | sb[o + 3] << 8, sb[o + 4], sb[o + 5] | sb[o + 6] << 8,
              Array.from({length: 8}, (_, i) => hts[sb[o + 7 + i]])];
    }
    function project(g) {
      const [k0, k1, far, run, h] = sideRec(g);
      const [vx0, vy0] = verts[k0], [vx1, vy1] = verts[k1];
      if ((16 * (vx1 - vx0)) * (py - 16 * vy0) - (16 * (vy1 - vy0)) * (px - 16 * vx0) < 0) return null;
      let [c0, za] = vert(k0), [c1, zb_] = vert(k1);
      let h0 = h.slice(0, 4), h1 = h.slice(4, 8);
      if (za < NEAR && zb_ < NEAR) return null;
      if (za < NEAR) { const n = NEAR - za, d = zb_ - za;
        c0 = c0 + fd((c1 - c0) * n, d); h0 = h0.map((u, i) => 16 * u + fd((16 * h1[i] - 16 * u) * n, d)); za = NEAR; h1 = h1.map(v => 16 * v);
      } else if (zb_ < NEAR) { const n = NEAR - zb_, d = za - zb_;
        c1 = c1 + fd((c0 - c1) * n, d); h1 = h1.map((v, i) => 16 * v + fd((16 * h0[i] - 16 * v) * n, d)); zb_ = NEAR; h0 = h0.map(u => 16 * u);
      } else { h0 = h0.map(u => 16 * u); h1 = h1.map(v => 16 * v); }
      let X0 = 768 + fd(FOC * c0 + (za >> 1), za), X1 = 768 + fd(FOC * c1 + (zb_ >> 1), zb_);
      let Y0 = h0.map(u => 512 + fd(FOC * (E - u) + (za >> 1), za)), Y1 = h1.map(v => 512 + fd(FOC * (E - v) + (zb_ >> 1), zb_));
      if (X0 > X1) { [X0, X1] = [X1, X0]; [Y0, Y1] = [Y1, Y0]; }
      const klo = Math.max(0, fd(X0 - 8 + 15, 16)), khi = Math.min(W - 1, fd(X1 - 8 - 1, 16));
      if (X1 <= X0 || khi < klo) return null;
      const dX = X1 - X0, cols = new Map();
      for (let k = klo; k <= khi; k++) { const t = 16 * k + 8 - X0;
        cols.set(k, [0, 1, 2, 3].map(i => Y0[i] + fd((Y1[i] - Y0[i]) * t + (dX >> 1), dX))); }
      return [far, run, cols];
    }
    function walk(zi, win) {
      const inv = outside.has(zi);
      const o = offs[zi], n = zb[o];
      for (let i = 0; i < n; i++) {
        const g = zb[o + 1 + 2 * i] | zb[o + 2 + 2 * i] << 8, pr = project(g);
        if (!pr) continue;
        const [far, run, cols] = pr, nw = new Map();
        for (const [k, cy] of cols) {
          if (!win.has(k)) continue;
          const [top, bot] = win.get(k), [yf, yc, ybf, ybc] = cy;
          own(k, top, bot, zi);
          if (inv) {
            fill(k, top, Math.min(bot, yc), g);
            fill(k, Math.max(top, yf), bot, g);
            if (far === 0xFF) { lastrun[k] = run; span[k] = [(Math.max(top, yc) + 8) >> 4, (Math.min(bot, yf) + 8) >> 4]; continue; }
            const tp = Math.max(top, Math.max(yc, ybc)), bt = Math.min(bot, Math.min(yf, ybf));
            if (bt > tp) nw.set(k, [tp, bt]);
            continue;
          }
          if (far === 0xFF) { const a_ = Math.max(top, yc), b_ = Math.min(bot, yf); fill(k, a_, b_, g); lastrun[k] = run; span[k] = [(a_ + 8) >> 4, (b_ + 8) >> 4]; continue; }
          if (ybc > yc) { fill(k, Math.max(top, yc), Math.min(bot, Math.min(ybc, yf)), g);
            if (top <= ybc && ybc < bot && k % 2 === 0 && ybc < yf && ybc >= 512) CR.push([ybc, k]); }
          if (ybf < yf) fill(k, Math.max(top, Math.max(ybf, yc)), Math.min(bot, yf), g);
          else if (ybf > yf) { if (top <= yf && yf < bot && k % 2 === 0) CR.push([yf, k]); }
          if (ybf < yf && ybf > yc && ybf <= 512 && top <= ybf && ybf < bot && k % 2 === 0) CR.push([ybf, k]);
          if (ybc < yc && top <= yc && yc < bot && k % 2 === 0) CR.push([yc, k]);
          for (const [bit, y_] of [[1, yf], [2, yc]]) if ((run & bit) && top <= y_ && y_ < bot && k % 2 === 0) CR.push([y_, k]);
          const tp = Math.max(top, Math.max(yc, ybc)), bt = Math.min(bot, Math.min(yf, ybf));
          if (bt > tp) nw.set(k, [tp, bt]);
        }
        if (far !== 0xFF && nw.size) walk(far, nw);
      }
    }
    const w0 = new Map(); for (let k = 0; k < W; k++) w0.set(k, [0, 16 * H]);
    walk(z0, w0);
    for (const [y_, k] of CR) img[Math.min(H - 1, (y_ + 8) >> 4) * W + k] ^= 1;
    for (let k = 1; k < W; k++) {
      const r0 = lastrun[k], r1 = lastrun[k - 1];
      if (r0 !== null && r0 !== 0xFFFF && r1 !== null && r1 !== 0xFFFF && r0 !== r1)
        for (let r = Math.max(span[k][0], span[k - 1][0]); r < Math.min(span[k][1], span[k - 1][1]); r++) if (img[r * W + k] && img[r * W + k - 1]) img[r * W + k] = 0;
    }
    return {img, side, zone};
  }
  root.FZRender = {render, W, H};
  if (typeof module !== "undefined") module.exports = root.FZRender;
})(typeof window !== "undefined" ? window : globalThis);
