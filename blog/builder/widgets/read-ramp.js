/* read-ramp: the penumbra of K pencils, hard edges against ramps (v_k(x) = clamp(1/2 + s_k(x) / (d_b * Delta), 0, 1), s_k = x - e_k, e_k = e_0 + k * stagger),
   and a second panel: the share of a parallel pencil's footprint over a lit slit. Toy values. */
BOLT_W.define('read-ramp', function (root, W) {
  var T = W.T;
  var F = W.frame(root, T('The penumbra of K pencils: hard shadows against ramps', 'K 束 pencil 的半影:硬陰影對斜坡'));
  var dl = W.slider(T('node width', '節點的寬度'), 0.02, 0.3, 0.01, 0.1, function (v) { return v.toFixed(2) + ' rad'; }, draw);
  var db = W.slider(T('blocker distance', '遮擋物的距離'), 0.3, 3, 0.1, 1, function (v) { return v.toFixed(1) + ' m'; }, draw);
  var K = W.slider(T('nodes', '節點數'), 1, 8, 1, 4, null, draw);
  var st = W.slider(T('stagger', '錯開的量'), 0, 0.15, 0.01, 0.05, function (v) { return v.toFixed(2) + ' m'; }, draw);
  var xs = W.slider('x', -0.4, 0.6, 0.01, 0.03, function (v) { return v.toFixed(2) + ' m'; }, function (v) { draw(); });
  var sl = W.check(T('slit', '縫'), false, function () { ws.el.style.display = fp.el.style.display = sl.get() ? '' : 'none'; draw(); });
  var ws = W.slider(T('slit width', '縫的寬度'), 1, 14, 1, 1, null, draw), fp = W.slider(T('footprint position', '足跡的位置'), 0, 14, 0.1, 7, null, draw);
  ws.el.style.display = fp.el.style.display = 'none';
  [dl, db, K, st, xs, sl, ws, fp].forEach(function (c) { F.controls.appendChild(c.el); });
  var svg = W.svg(760, 296); F.view.appendChild(svg);
  function draw() {
    svg.textContent = '';
    if (!sl.get()) {
      var Delta = dl.get(), d = db.get(), n = K.get(), s = st.get(), x = xs.get(), wd = d * Delta;
      var X0 = 60, XW = 660, xa = -0.4, xb = 0.6, gx = function (v) { return X0 + (v - xa) / (xb - xa) * XW; }, gy = function (v) { return 230 - v * 190; };
      svg.appendChild(W.s('rect', { x: X0, y: 30, width: XW, height: 200, class: 'wax' }));
      [0, 0.5, 1].forEach(function (v) { svg.appendChild(W.s('line', { x1: X0, x2: X0 + XW, y1: gy(v), y2: gy(v), class: 'wgrid' })); svg.appendChild(W.text(X0 - 6, gy(v) + 4, v, 'wt-m', 'end')); });
      for (var m = -4; m <= 6; m += 2) svg.appendChild(W.text(gx(m / 10), 248, (m / 10).toFixed(1) + ' m', 'wt-m', 'middle'));
      var sumH = '', sumR = '', pts = 120, i, k;
      for (i = 0; i <= pts; i++) {
        var xx = xa + (xb - xa) * i / pts, h = 0, r = 0;
        for (k = 0; k < n; k++) { var e = k * s; h += xx > e ? 1 : 0; r += W.clamp(0.5 + (xx - e) / wd, 0, 1); }
        sumH += (i ? 'L' : 'M') + gx(xx).toFixed(1) + ',' + gy(h / n).toFixed(1); sumR += (i ? 'L' : 'M') + gx(xx).toFixed(1) + ',' + gy(r / n).toFixed(1);
      }
      for (k = 0; k < n; k++) {
        var e0 = k * s, p1 = '', p2 = '';
        for (i = 0; i <= pts; i++) { var x2 = xa + (xb - xa) * i / pts; p1 += (i ? 'L' : 'M') + gx(x2).toFixed(1) + ',' + gy(x2 > e0 ? 1 : 0).toFixed(1); p2 += (i ? 'L' : 'M') + gx(x2).toFixed(1) + ',' + gy(W.clamp(0.5 + (x2 - e0) / wd, 0, 1)).toFixed(1); }
        svg.appendChild(W.s('path', { d: p1, class: 'wln wa', 'stroke-width': 1, 'stroke-opacity': .5 }));
        svg.appendChild(W.s('path', { d: p2, class: 'wln wk', 'stroke-width': 1, 'stroke-opacity': .7 }));
      }
      svg.appendChild(W.s('path', { d: sumH, class: 'wln wa' })); svg.appendChild(W.s('path', { d: sumR, class: 'wln wb', 'stroke-width': 3.2 }));
      svg.appendChild(W.s('line', { x1: gx(-wd / 2), x2: gx(wd / 2), y1: 66, y2: 66, stroke: 'var(--fg)', 'stroke-width': 2 }));
      svg.appendChild(W.text(gx(wd / 2) + 8, 70, T('ramp width d_b · Δ = ' + wd.toFixed(2) + ' m', '斜坡的寬度 d_b · Δ = ' + wd.toFixed(2) + ' m'), 'wt-m'));
      svg.appendChild(W.s('line', { x1: gx(x), x2: gx(x), y1: 30, y2: 230, class: 'wmark' }));
      var one = W.clamp(0.5 + (x - 0) / wd, 0, 1), sr = 0, sh = 0; for (k = 0; k < n; k++) { sr += W.clamp(0.5 + (x - k * s) / wd, 0, 1); sh += x > k * s ? 1 : 0; }
      svg.appendChild(W.s('circle', { cx: gx(x), cy: gy(sr / n), r: 5, class: 'wdot' }));
      svg.appendChild(W.text(X0, 268, T('thin orange: the K hard shadows; thin grey: the K ramps', '細橘:K 個硬陰影;細灰:K 個斜坡'), 'wt-m')); svg.appendChild(W.text(X0, 284, T('thick orange: sum of the hard shadows; thick blue: sum of the ramps (both divided by K)', '粗橘:硬陰影的和;粗藍:斜坡的和(都除以 K)'), 'wt-m'));
      F.read.textContent = T('At x = ' + x.toFixed(2) + ' m: share of node 1 = ' + one.toFixed(2) + ', sum of the ramps = ' + (sr / n).toFixed(2) + ', sum of the hard shadows = ' + (sh / n).toFixed(2) + '. The hard sum is K steps; each ramp is as wide as the penumbra of its own node, so the ramps join into one continuous sum.', '在 x = ' + x.toFixed(2) + ' m:節點 1 的份額 = ' + one.toFixed(2) + ',斜坡的和 = ' + (sr / n).toFixed(2) + ',硬陰影的和 = ' + (sh / n).toFixed(2) + '。硬陰影的和是 K 階;每個斜坡和它自己節點的半影一樣寬,所以斜坡連成一條連續的和。');
      W.drag(svg, function (px) { var v = W.clamp(xa + (px - X0) / XW * (xb - xa), xa, xb); xs.set(Math.round(v * 100) / 100); draw(); });
    } else {
      var Wd = ws.get(), c = fp.get(), S = 5, cs = 40, ox = 60, oy = 24, lo = 7 - Wd / 2, hi = 7 + Wd / 2;
      for (var a = 0; a < 14; a++) for (var b = 0; b < 14; b++) svg.appendChild(W.s('rect', { x: ox + a * 17, y: oy + b * 17, width: 17, height: 17, class: 'wf ' + ((a + .5 >= lo && a + .5 <= hi) ? 'wa' : 'wk'), 'fill-opacity': (a + .5 >= lo && a + .5 <= hi) ? .55 : .15, stroke: 'var(--card)', 'stroke-width': .6 }));
      var fx0 = c - S / 2; fx0 = W.clamp(fx0, 0, 14 - S);
      svg.appendChild(W.s('rect', { x: ox + fx0 * 17, y: oy + 4.5 * 17, width: S * 17, height: S * 17, fill: 'none', stroke: 'var(--fg)', 'stroke-width': 2.2 }));
      var lit = Math.max(0, Math.min(fx0 + S, hi) - Math.max(fx0, lo)), share = lit / S;
      var sd = Math.min(fx0 + S / 2 - lo, hi - (fx0 + S / 2)), half = W.clamp(0.5 + sd / S, 0, 1);
      svg.appendChild(W.text(340, 60, T('footprint: 5 × 5 cells; lit slit: ' + Wd + ' cell(s) wide', '足跡:5 × 5 格;亮的縫:' + Wd + ' 格寬'), 'wt'));
      svg.appendChild(W.text(340, 90, T('share, overlap-weighted: ' + share.toFixed(2), '份額,依重疊面積:' + share.toFixed(2)), 'wt-b'));
      svg.appendChild(W.text(340, 118, T('share, one half-plane (the nearest edge): ' + half.toFixed(2), '份額,一個半平面(最近的邊):' + half.toFixed(2)), 'wt'));
      svg.appendChild(W.text(340, 150, T('The half-plane model is exact for one straight edge crossing the footprint; with a slit narrower than the footprint two edges cross it and the model errs.', '半平面的模型對一條穿過足跡的直邊是精確的;縫比足跡窄時,有兩條邊穿過它,模型就不準。'), 'wt-m'));
      F.read.textContent = T('Drag across the cells or use the position slider: a lattice cell is lit or not, and the share is the lit area over the footprint area.', '在格子上拖動,或用位置的拉桿:一個格不是亮就是暗,份額是亮的面積除以足跡的面積。');
      W.drag(svg, function (px) { fp.set(W.clamp(Math.round((px - ox) / 17 * 10) / 10, 0, 14)); draw(); });
      svg.setAttribute('viewBox', '0 0 760 ' + (oy + 14 * 17 + 14));
    }
    if (!sl.get()) svg.setAttribute('viewBox', '0 0 760 296');
  }
  draw();
});
