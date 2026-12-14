/* read-reconstruct: three ways to read the same six bin means at a position: one value a bin, convex weights, nodal with a monotone-limited slope. Toy fields. */
BOLT_W.define('read-reconstruct', function (root, W) {
  var T = W.T, NB = 6, field = 'linear';
  var F = W.frame(root, T('Three ways to read the same bin means (toy fields)', '用三種方式讀同一份面格的平均(玩具的場)'));
  var ch = W.choice([['linear', T('linear', '線性')], ['plateau', T('plateau', '高原')], ['peak', T('peak', '尖峰')], ['jump', T('jump', '跳變')]], 'linear', function (v) { field = v; draw(); });
  var xs = W.slider(T('reading position', '讀的位置'), 0, 6, 0.01, 2.2, function (v) { return v.toFixed(2); }, draw);
  var lm = W.check(T('limiter', '限制器'), true, draw);
  F.controls.appendChild(ch); F.controls.appendChild(xs.el); F.controls.appendChild(lm.el);
  var svg = W.svg(760, 300); F.view.appendChild(svg);
  function f(x) {
    if (field === 'linear') return 0.3 + 0.14 * x;
    if (field === 'plateau') return (x >= 2.5 && x <= 4) ? 1 : 0.1;
    if (field === 'peak') return (x >= 3.3 && x <= 3.7) ? 1 : 0.1;
    return x < 3 ? 0.1 : 1;
  }
  function means() { var m = [], q, i; for (q = 0; q < NB; q++) { var a = 0; for (i = 0; i < 400; i++) a += f(q + (i + .5) / 400); m.push(a / 400); } return m; }
  function slopes(m, limit) {
    return m.map(function (v, q) {
      var lo = q > 0 ? m[q - 1] : null, hi = q < NB - 1 ? m[q + 1] : null, g;
      if (lo === null) g = hi - v; else if (hi === null) g = v - lo; else g = (hi - lo) / 2;
      if (limit) {
        if (lo !== null && hi !== null) { var mono = (lo <= v && v <= hi) || (lo >= v && v >= hi); g = mono ? Math.sign(g) * Math.min(Math.abs(g), 2 * Math.min(Math.abs(hi - v), Math.abs(v - lo))) : 0; }
        else g = Math.sign(g) * Math.min(Math.abs(g), Math.abs(g));
      }
      return g;
    });
  }
  function read(m, g, x, kind) {
    if (kind === 'one') return m[Math.min(NB - 1, Math.max(0, Math.floor(x)))];
    var sp = 0, sv = 0, q;
    for (q = 0; q < NB; q++) { var dq = Math.max(0, Math.abs(x - (q + .5)) - .5), psi = Math.max(0, 1 - dq / .5); sp += psi; sv += psi * (kind === 'convex' ? m[q] : m[q] + g[q] * (x - (q + .5))); }
    return sv / sp;
  }
  function draw() {
    svg.textContent = '';
    var m = means(), g = slopes(m, lm.get()), x = xs.get();
    var X0 = 50, XW = 660, gx = function (v) { return X0 + v / 6 * XW; }, ymax = 1.15, gy = function (v) { return 250 - v / ymax * 220; };
    svg.appendChild(W.s('rect', { x: X0, y: 30, width: XW, height: 220, class: 'wax' }));
    for (var q = 0; q <= 6; q++) { svg.appendChild(W.s('line', { x1: gx(q), x2: gx(q), y1: 30, y2: 250, class: 'wgrid' })); }
    var st = ''; for (q = 0; q < NB; q++) st += (q ? 'L' : 'M') + gx(q) + ',' + gy(m[q]) + 'L' + gx(q + 1) + ',' + gy(m[q]);
    svg.appendChild(W.s('path', { d: st, class: 'wln wk', 'stroke-width': 1.6 }));
    var tp = '', cp = '', np = '', i, n = 240;
    for (i = 0; i <= n; i++) { var xx = 6 * i / n; tp += (i ? 'L' : 'M') + gx(xx).toFixed(1) + ',' + gy(f(xx)).toFixed(1); cp += (i ? 'L' : 'M') + gx(xx).toFixed(1) + ',' + gy(read(m, g, xx, 'convex')).toFixed(1); np += (i ? 'L' : 'M') + gx(xx).toFixed(1) + ',' + gy(read(m, g, xx, 'nodal')).toFixed(1); }
    svg.appendChild(W.s('path', { d: tp, class: 'wln wg', 'stroke-width': 2.4 }));
    svg.appendChild(W.s('path', { d: cp, class: 'wln wm', 'stroke-width': 1.3, 'stroke-opacity': .8 }));
    svg.appendChild(W.s('path', { d: np, class: 'wln wb', 'stroke-width': 1.3, 'stroke-opacity': .9 }));
    svg.appendChild(W.s('line', { x1: gx(x), x2: gx(x), y1: 30, y2: 250, class: 'wmark' }));
    var v1 = read(m, g, x, 'one'), v2 = read(m, g, x, 'convex'), v3 = read(m, g, x, 'nodal'), tv = f(x);
    [[v1, 'wk'], [v2, 'wm'], [v3, 'wb'], [tv, 'wg']].forEach(function (p) { svg.appendChild(W.s('circle', { cx: gx(x), cy: gy(p[0]), r: 5, class: 'wf ' + p[1], stroke: 'var(--card)', 'stroke-width': 1.5 })); });
    for (q = 0; q < NB; q++) svg.appendChild(W.text(gx(q + .5), 268, T('bin ', '面格 ') + q, 'wt-m', 'middle'));
    var lg = [[T('true light', '真實的光'), 'wg'], [T('one value a bin', '每個面格一個值'), 'wk'], [T('convex weights', '凸組合'), 'wm'], [T('nodal (default)', '節點形式(預設)'), 'wb']];
    lg.forEach(function (e, j) { svg.appendChild(W.s('rect', { x: X0 + j * 170, y: 8, width: 10, height: 10, class: 'wf ' + e[1] })); svg.appendChild(W.text(X0 + j * 170 + 15, 17, e[0], 'wt')); });
    F.read.textContent = T('At x = ' + x.toFixed(2) + ': true ' + tv.toFixed(3) + '; one value a bin ' + v1.toFixed(3) + ' (error ' + (v1 - tv).toFixed(3) + '); convex ' + v2.toFixed(3) + ' (' + (v2 - tv).toFixed(3) + '); nodal ' + v3.toFixed(3) + ' (' + (v3 - tv).toFixed(3) + '). Convex weights alone read a linear field with a ripple as long as the bins; the nodal form is exact for a linear field and the limiter keeps a plateau or a jump from overshooting.', '在 x = ' + x.toFixed(2) + ':真值 ' + tv.toFixed(3) + ';每個面格一個值 ' + v1.toFixed(3) + '(誤差 ' + (v1 - tv).toFixed(3) + ');凸組合 ' + v2.toFixed(3) + '(' + (v2 - tv).toFixed(3) + ');節點形式 ' + v3.toFixed(3) + '(' + (v3 - tv).toFixed(3) + ')。只用凸組合讀一個線性的場,會留下與面格一樣長的波紋;節點形式對線性的場是精確的,限制器使高原或跳變旁邊不會過衝。');
  }
  W.drag(svg, function (px) { xs.set(W.clamp(Math.round((px - 50) / 660 * 6 * 100) / 100, 0, 6)); draw(); });
  draw();
});
