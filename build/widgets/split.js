/* split: splitting a non-negative lobe into field + lines by the scale rule. 1D toy: g(t) = a normalised GGX-like lobe on t in [-1, 1], width ~ alpha; K direction bins of width 2/K;
   kappa = c / b with b = 2/K and c = 1; field part min(g, kappa), line part max(g - kappa, 0); both non-negative, their sum is g. Toy. */
BOLT_W.define('split', function (root, W) {
  var T = W.T, KS = [2, 3, 4, 6, 8], thr = false, tent = false;
  var F = W.frame(root, T('Splitting a lobe into field and lines (1D toy)', '把一個波瓣拆給場與線(一維的玩具)'));
  var al = W.slider(T('roughness α', '粗糙度 α'), 0.02, 1, 0.01, 0.3, function (v) { return v.toFixed(2); }, draw);
  var kk = W.slider('K', 0, 4, 1, 2, function (v) { return KS[v]; }, draw);
  var th = W.check(T('threshold instead (all or nothing)', '改用門檻(全有全無)'), false, function () { thr = th.get(); draw(); });
  var te = W.check(T('tent read of the field', '場用帳篷函數讀'), false, function () { tent = te.get(); draw(); });
  [al, kk, th, te].forEach(function (c) { F.controls.appendChild(c.el); });
  var svg = W.svg(760, 300); F.view.appendChild(svg);
  function draw() {
    svg.textContent = '';
    var a = al.get(), K = KS[kk.get()], b = 2 / K, M = 2000, i, t;
    var raw = function (x) { return Math.pow(1 + (x / a) * (x / a), -1.5); }, Z = 0;
    for (i = 0; i < M; i++) Z += raw(-1 + 2 * (i + .5) / M) * 2 / M;
    var g = function (x) { return raw(x) / Z; };
    var p2 = 0; for (i = 0; i < M; i++) { var v = g(-1 + 2 * (i + .5) / M); p2 += v * v * 2 / M; }
    var Wd = 1 / p2, kappa = 1 / b, fm = 0, lm = 0;
    var fpart = function (x) { return thr ? (Wd >= b ? g(x) : 0) : Math.min(g(x), kappa); };
    var lpart = function (x) { return thr ? (Wd >= b ? 0 : g(x)) : Math.max(g(x) - kappa, 0); };
    for (i = 0; i < M; i++) { var xx = -1 + 2 * (i + .5) / M; fm += fpart(xx) * 2 / M; lm += lpart(xx) * 2 / M; }
    var gmax = g(0), X0 = 50, XW = 660, gx = function (x) { return X0 + (x + 1) / 2 * XW; }, ymax = Math.max(gmax, kappa) * 1.1, gy = function (v) { return 250 - v / ymax * 215; };
    svg.appendChild(W.s('rect', { x: X0, y: 35, width: XW, height: 215, class: 'wax' }));
    var j;
    for (j = 1; j < K; j++) svg.appendChild(W.s('line', { x1: gx(-1 + j * b), x2: gx(-1 + j * b), y1: 35, y2: 250, class: 'wgrid' }));
    var means = []; for (j = 0; j < K; j++) { var s = 0, c = 0; for (i = 0; i < M; i++) { var x3 = -1 + 2 * (i + .5) / M; if (Math.floor((x3 + 1) / b) === j) { s += fpart(x3); c++; } } means.push(s / c); }
    if (!tent) means.forEach(function (m, q) { svg.appendChild(W.s('rect', { x: gx(-1 + q * b) + 0.5, y: gy(m), width: XW / K - 1, height: Math.max(0.5, 250 - gy(m)), class: 'wf wb', 'fill-opacity': .55 })); });
    else { var tp = 'M' + gx(-1) + ',' + gy(means[0]) + means.map(function (m, q) { return 'L' + gx(-1 + (q + .5) * b) + ',' + gy(m); }).join('') + 'L' + gx(1) + ',' + gy(means[K - 1]); svg.appendChild(W.s('path', { d: tp, class: 'wln wb' })); }
    var pg = '', pl = '';
    for (i = 0; i <= 400; i++) { var x4 = -1 + 2 * i / 400; pg += (i ? 'L' : 'M') + gx(x4).toFixed(1) + ',' + gy(g(x4)).toFixed(1); pl += (i ? 'L' : 'M') + gx(x4).toFixed(1) + ',' + gy(lpart(x4)).toFixed(1); }
    svg.appendChild(W.s('path', { d: pg, class: 'wln wk', 'stroke-width': 1.6 }));
    svg.appendChild(W.s('path', { d: pl, class: 'wln wa', 'stroke-width': 2.2 }));
    if (!thr) { svg.appendChild(W.s('line', { x1: X0, x2: X0 + XW, y1: gy(kappa), y2: gy(kappa), class: 'wmark' })); svg.appendChild(W.text(X0 + XW - 4, gy(kappa) - 4, 'κ', 'wt-m', 'end')); }
    var lg = [[T('the lobe g', '波瓣 g'), 'wk'], [T('field part (bin means)', '場的部分(面格的平均)'), 'wb'], [T('line part', '線的部分'), 'wa']];
    lg.forEach(function (e, q) { svg.appendChild(W.s('rect', { x: X0 + q * 200, y: 10, width: 10, height: 10, class: 'wf ' + e[1] })); svg.appendChild(W.text(X0 + q * 200 + 15, 19, e[0], 'wt')); });
    var verdict = lm < 1e-6 ? T('wide: field', '寬:場') : (fm < 1e-6 ? T('narrow: lines', '窄:線') : T('in between: split', '在中間:拆開'));
    svg.appendChild(W.text(X0, 278, T('width W = 1 / ∫ p² = ' + Wd.toFixed(2) + ' against the direction bin 2/K = ' + b.toFixed(2) + '   →   ' + verdict, '寬度 W = 1 / ∫ p² = ' + Wd.toFixed(2) + ',方向格 2/K = ' + b.toFixed(2) + '   →   ' + verdict), 'wt-b'));
    F.read.textContent = T('Field mass ' + fm.toFixed(3) + ' + line mass ' + lm.toFixed(3) + ' = ' + (fm + lm).toFixed(3) + ' = the lobe\'s mass. Both parts are non-negative, so the split creates no light and loses none; ' + (thr ? 'with the threshold the whole lobe jumps from one side to the other at W = 2/K.' : 'the share of the lines varies continuously with the roughness.'), '場的質量 ' + fm.toFixed(3) + ' + 線的質量 ' + lm.toFixed(3) + ' = ' + (fm + lm).toFixed(3) + ' = 波瓣的質量。兩部分都不是負的,所以拆分不造光也不失光;' + (thr ? '用門檻時,整個波瓣在 W = 2/K 處從一邊跳到另一邊。' : '線的份額隨粗糙度連續地變。'));
  }
  draw();
});
