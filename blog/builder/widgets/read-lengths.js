/* read-lengths: two lengths that do not know each other. A ball lens (radius R, index 1.5, paraxial focal length f = 1.5 R from the centre)
   turns a beam of half-width c into a band of half-width c |1 - z / f| on a floor at distance z below the centre; the face bin's width h is
   a choice of the solve. One-dimensional toy: the band's height is c / (half-width), so its flux does not change. Shown: the light, its
   mean a bin, and the local affine fit of the point samples at pitch h (quadratic B-spline nodes, as the spatial reconstruction). */
BOLT_W.define('read-lengths', function (root, W) {
  var T = W.T, R = 0.10, f = 0.15, c = 0.06, blur = 0.006, xa = -0.3, xb = 0.3, N = 1200;
  var F = W.frame(root, T('The band\'s width comes from the geometry; the bin\'s width from the solve', '亮帶的寬度來自幾何，面格的寬度來自求解'));
  var zs = W.slider(T('ball centre above the floor z', '球心離地板的距離 z'), 0.10, 0.30, 0.005, 0.10, function (v) { return (v * 100).toFixed(1) + ' cm'; }, draw);
  var hs = W.slider(T('bin width h', '面格寬度 h'), 0.03, 0.25, 0.005, 0.125, function (v) { return (v * 100).toFixed(1) + ' cm'; }, draw);
  F.controls.append(zs.el, hs.el);
  var svg = W.svg(760, 300); F.view.appendChild(svg);
  function light(x, half) { var a = Math.abs(x); return 0.3 + (a > R ? 1 : 0) + (a < half ? c / half : 0); }
  function draw() {
    var z = zs.get(), h = hs.get(), half = c * Math.abs(1 - z / f) + blur, i, j, k;
    var xs = [], v = [];
    for (i = 0; i < N; i++) { xs.push(xa + (xb - xa) * (i + 0.5) / N); v.push(light(xs[i], half)); }
    /* the mean of each bin (bins anchored at 0) */
    var mean = [], sum = {}, cnt = {};
    for (i = 0; i < N; i++) { k = Math.floor(xs[i] / h); sum[k] = (sum[k] || 0) + v[i]; cnt[k] = (cnt[k] || 0) + 1; }
    for (i = 0; i < N; i++) { k = Math.floor(xs[i] / h); mean.push(sum[k] / cnt[k]); }
    /* nodes at k h: weighted mean, least-squares slope about the weighted centre, slope shortened until no sample is predicted negative */
    var nodes = {};
    function each(x, fn) {
      var p = x / h, b = Math.floor(p + 0.5), d = p - b, w = [0.5 * (0.5 - d) * (0.5 - d), 0.75 - d * d, 0.5 * (0.5 + d) * (0.5 + d)];
      for (var q = 0; q < 3; q++) fn(b + q - 1, w[q]);
    }
    for (i = 0; i < N; i++) each(xs[i], function (n, w) { var o = nodes[n] || (nodes[n] = { m: 0, x: 0, v: 0, xx: 0, xv: 0, lim: 1 }); o.m += w; o.x += w * xs[i]; o.v += w * v[i]; o.xx += w * xs[i] * xs[i]; o.xv += w * xs[i] * v[i]; });
    for (k in nodes) { var o = nodes[k]; o.x /= o.m; o.v /= o.m; var vr = o.xx / o.m - o.x * o.x; o.g = vr > 1e-9 ? (o.xv / o.m - o.x * o.v) / vr : 0; }
    for (i = 0; i < N; i++) each(xs[i], function (n) { var o = nodes[n], d = o.g * (xs[i] - o.x); if (d < -o.v) o.lim = Math.min(o.lim, o.v / -d); });
    var fit = [];
    for (i = 0; i < N; i++) { var s = 0; each(xs[i], function (n, w) { var o = nodes[n]; s += w * (o.v + o.lim * o.g * (xs[i] - o.x)); }); fit.push(s); }
    /* the drawing: a side view at the left, the profile at the right */
    svg.textContent = '';
    var S = 400, cx = 110, fy = 250, by = fy - z * S;
    svg.appendChild(W.s('line', { x1: 14, x2: 206, y1: fy, y2: fy, stroke: 'var(--fg)', 'stroke-width': 2 }));
    [-1, 1].forEach(function (sg) {
      svg.appendChild(W.s('line', { x1: cx + sg * c * S, x2: cx + sg * c * S, y1: 22, y2: by, class: 'wln wa', 'stroke-width': 1.4 }));
      svg.appendChild(W.s('line', { x1: cx + sg * c * S, x2: cx + sg * c * S * (1 - z / f), y1: by, y2: fy, class: 'wln wa', 'stroke-width': 1.4 }));
    });
    svg.appendChild(W.s('circle', { cx: cx, cy: by, r: R * S, fill: 'var(--wb)', 'fill-opacity': .14, stroke: 'var(--wb)', 'stroke-width': 1.6 }));
    svg.appendChild(W.s('line', { x1: cx - half * S, x2: cx + half * S, y1: fy, y2: fy, stroke: 'var(--wa)', 'stroke-width': 5 }));
    svg.appendChild(W.text(cx, 16, T('light', '來光'), 'wt-m', 'middle'));
    svg.appendChild(W.text(cx, 272, T('band 2w = ', '亮帶寬 ') + (200 * half).toFixed(1) + ' cm', 'wt-b', 'middle'));
    svg.appendChild(W.text(cx, 290, T('focus at z = f = 15 cm', '焦點在 z = f = 15 cm'), 'wt-m', 'middle'));
    var X0 = 262, XW = 484, top = 12, ymax = 6, gx = function (x) { return X0 + (x - xa) / (xb - xa) * XW; }, gy = function (y) { return 250 - Math.min(y, ymax) / ymax * (250 - top); };
    svg.appendChild(W.s('rect', { x: X0, y: top, width: XW, height: 250 - top, class: 'wax' }));
    for (k = Math.ceil(xa / h); k * h < xb; k++) svg.appendChild(W.s('line', { x1: gx(k * h), x2: gx(k * h), y1: top, y2: 250, class: 'wgrid' }));
    [0, 2, 4, 6].forEach(function (y) { svg.appendChild(W.text(X0 - 6, gy(y) + 4, y, 'wt-m', 'end')); });
    [-0.2, 0, 0.2].forEach(function (x) { svg.appendChild(W.text(gx(x), 266, (x * 100).toFixed(0) + ' cm', 'wt-m', 'middle')); });
    function path(a) { var d = ''; for (var q = 0; q < N; q++) d += (q ? 'L' : 'M') + gx(xs[q]).toFixed(1) + ',' + gy(a[q]).toFixed(1); return d; }
    svg.appendChild(W.s('path', { d: path(v), class: 'wln', stroke: 'var(--fg)', 'stroke-width': 1.6 }));
    svg.appendChild(W.s('path', { d: path(mean), class: 'wln wa', 'stroke-width': 2.2 }));
    svg.appendChild(W.s('path', { d: path(fit), class: 'wln wb', 'stroke-width': 2.6 }));
    svg.appendChild(W.text(X0, 290, T('black: the light; orange: its mean a bin; blue: the fit of point samples at pitch h; dashed: bin borders', '黑：真實的光；橘：面格平均；藍：以 h 為節距對逐點樣本的擬合；虛線：面格邊界'), 'wt-m'));
    var peak = 0.3 + c / half, pm = 0, pf = 0;
    for (i = 0; i < N; i++) if (Math.abs(xs[i]) < R) { pm = Math.max(pm, mean[i]); pf = Math.max(pf, fit[i]); }
    F.read.textContent = T('Band width ' + (200 * half).toFixed(1) + ' cm, bin width ' + (100 * h).toFixed(1) + ' cm. The lit floor is 1.3, the dark under the ball 0.3, the band ' + peak.toFixed(1) + (peak > ymax ? ' (above the frame)' : '') + '. Under the ball the highest bin mean is ' + pm.toFixed(2) + ' and the highest fitted value ' + pf.toFixed(2) + '. Moving the ball changes the band and leaves the bins where they are.',
      '亮帶寬 ' + (200 * half).toFixed(1) + ' cm，面格寬 ' + (100 * h).toFixed(1) + ' cm。受光的地板是 1.3，球下的暗處 0.3，亮帶 ' + peak.toFixed(1) + (peak > ymax ? '（超出圖框）' : '') + '。球的下方，面格平均最高 ' + pm.toFixed(2) + '，擬合值最高 ' + pf.toFixed(2) + '。移動球會改變亮帶，面格留在原處。');
  }
  draw();
});
