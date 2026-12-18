/* read-calibrate: two answers for one broad light. The field C is smooth and off by a chosen factor; each pixel's line V is right on average and
   noisy. At every node the summed differences are compared with their own scatter (P against Q), and the share t = 1 - Q/P of the difference is
   applied as a relative correction. One-dimensional form of the read-out's calibration, synthetic data. */
BOLT_W.define('read-calibrate', function (root, W) {
  var T = W.T, N = 720, H = 1 / 6, GREEN = '#1baf7a', BLUE = '#3b82e0';
  var F = W.frame(root, T('When do the lines correct the field?', '線什麼時候會去修正場？'));
  var bs = W.slider(T('field\'s error', '場的偏差'), -0.5, 0.5, 0.05, -0.3, function (v) { return (v > 0 ? '+' : '') + Math.round(100 * v) + '%'; }, draw);
  var ns = W.slider(T('pixels on the wall', '牆上的像素數'), 0, 5, 1, 4, function (v) { return String(count(v)); }, draw);
  var ss = W.slider(T('scatter of one line', '單條線的起伏'), 0.1, 1.5, 0.1, 0.8, function (v) { return Math.round(100 * v) + '%'; }, draw);
  F.controls.append(bs.el, ns.el, ss.el);
  var svg = W.svg(760, 300); F.view.appendChild(svg);
  function count(v) { return [12, 24, 60, 150, 360, 720][v]; }
  function truth(x) { return 0.9 + 0.45 * Math.sin(Math.PI * x) * Math.exp(-x); }
  function draw() {
    var n = count(ns.get()), s = ss.get(), b = 1 + bs.get(), r = W.rng(7), i, j, pt = [], K = Math.round(1 / H) + 1, P = [], Q = [], S = [], t = [], c = [];
    for (j = 0; j < K; j++) { P.push(0); Q.push(0); S.push(0); }
    for (i = 0; i < n; i++) {
      var x = (i + r()) / n, sg = Math.sqrt(Math.log(1 + s * s)), z = Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
      var y = truth(x), v = y * Math.exp(sg * z - sg * sg / 2), f = y * b, q = x / H, k = Math.min(K - 2, Math.floor(q)), u = q - k;
      [[k, 1 - u], [k + 1, u]].forEach(function (e) { var d = e[1] * (v - f); P[e[0]] += d; Q[e[0]] += d * d; S[e[0]] += e[1] * f; });
      pt.push([x, v]);
    }
    for (j = 0; j < K; j++) { t.push(P[j] * P[j] > Q[j] ? 1 - Q[j] / (P[j] * P[j]) : 0); c.push(S[j] > 0 ? t[j] * P[j] / S[j] : 0); }
    svg.textContent = '';
    var X0 = 40, XW = 700, gx = function (x) { return X0 + x * XW; }, gy = function (y) { return 200 - W.clamp(y, 0, 2.4) / 2.4 * 188; };
    svg.appendChild(W.s('rect', { x: X0, y: 12, width: XW, height: 188, class: 'wax' }));
    [0, 1, 2].forEach(function (y) { svg.appendChild(W.text(X0 - 8, gy(y) + 4, y, 'wt-m', 'end')); });
    pt.forEach(function (p) { if (p[1] < 2.4) svg.appendChild(W.s('circle', { cx: gx(p[0]), cy: gy(p[1]), r: 2, fill: 'var(--mute)', 'fill-opacity': .5 })); });
    function path(fn) { var d = ''; for (i = 0; i <= 200; i++) d += (i ? 'L' : 'M') + gx(i / 200).toFixed(1) + ',' + gy(fn(i / 200)).toFixed(1); return d; }
    function fixed(x) { var q = x / H, k = Math.min(K - 2, Math.floor(q)), u = q - k; return truth(x) * b * (1 + (1 - u) * c[k] + u * c[k + 1]); }
    svg.appendChild(W.s('path', { d: path(function (x) { return truth(x) * b; }), class: 'wln', style: 'stroke:' + GREEN + ';stroke-width:2.6' }));
    svg.appendChild(W.s('path', { d: path(fixed), class: 'wln', style: 'stroke:' + BLUE + ';stroke-width:2.8' }));
    svg.appendChild(W.s('path', { d: path(truth), class: 'wln', style: 'stroke:var(--fg);stroke-width:1.6;stroke-dasharray:6 4' }));
    svg.appendChild(W.text(X0, 222, T('share t accepted at each node', '各節點採用的比例 t'), 'wt-m'));
    for (j = 0; j < K; j++) {
      svg.appendChild(W.s('rect', { x: gx(j * H) - 11, y: 270 - 38 * t[j], width: 22, height: 38 * t[j], fill: BLUE, 'fill-opacity': .85 }));
      svg.appendChild(W.text(gx(j * H), 286, t[j].toFixed(2), 'wt-m', 'middle'));
    }
    svg.appendChild(W.s('line', { x1: X0 - 12, x2: X0 + XW + 12, y1: 270, y2: 270, stroke: 'var(--mute)', 'stroke-width': 1 }));
    var e0 = 0, e1 = 0; for (i = 0; i < N; i++) { var q = (i + .5) / N; e0 += Math.abs(truth(q) * (b - 1)); e1 += Math.abs(fixed(q) - truth(q)); }
    F.read.textContent = T('Dots: V of each pixel. Green: the field. Blue: calibrated. Dashed: truth. Mean error of the field ' + (100 * e0 / N).toFixed(1) + '%, after calibration ' + (100 * e1 / N).toFixed(1) + '% (of 1).',
      '灰點：每個像素的 V。綠：場。藍：校準後。虛線：真值。平均誤差：場 ' + (100 * e0 / N).toFixed(1) + '%，校準後 ' + (100 * e1 / N).toFixed(1) + '%（以 1 為基準）。');
  }
  draw();
});
