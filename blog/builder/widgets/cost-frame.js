/* cost-frame: the cost of a frame made from nothing, every class of operation apart, the scene half against the pixel half, path tracing beside.
   TOY counts: the toy scene counted in section 5.1 (nothing here is a measurement): they only show the structure. The measured counts are in the results part. */
BOLT_W.define('cost-frame', function (root, W) {
  var T = W.T;
  var C = [ /* class, price in vector operations, scene count (once per frame), pixel count (per pixel), colour class: the toy scene of the blog's section 5.1 */
    { id: 'mat', n: T('matrix multiply-adds', '矩陣乘加'), pr: 0.05, sc: 1013760, px: 0, k: 'wm' },
    { id: 'idx', n: T('look-ups of the field (indexed vector work)', '場的查詢(索引式向量運算)'), pr: 0.5, sc: 0, px: 64, k: 'wb' },
    { id: 'vec', n: T('geometric units (vector operations)', '幾何單位(向量運算)'), pr: 1, sc: 737400, px: 2, k: 'wg' },
    { id: 'ras', n: T('raster cells', '光柵的格'), pr: 0.3, sc: 4096, px: 1, k: 'wk' },
    { id: 'seg', n: T('line segments', '線段'), pr: 20, sc: 51864, px: 4, k: 'wa' }
  ];
  var F = W.frame(root, T('The cost of a frame from nothing (toy counts)', '從頭算一幀的運算量(玩具數字)'));
  var lg = W.slider(T('pixels', '像素數'), 3, 7, 0.05, 6, function (v) { return W.num(Math.pow(10, v), 1); }, draw);
  var spp = W.slider(T('path tracing: samples a pixel', 'path tracing:每像素樣本數'), 0, 6, 1, 0, function (v) { return Math.pow(2, v); }, draw);
  var bn = W.slider(T('path tracing: bounces', 'path tracing:反彈次數'), 1, 6, 1, 2, null, draw);
  var lp = W.slider(T('price of a line segment', '一條線段的價格'), 1, 100, 1, 20, function (v) { return v + T(' vec. ops', ' 向量運算'); }, draw);
  [lg, spp, bn, lp].forEach(function (c) { F.controls.appendChild(c.el); });
  var tab = W.h('div', { class: 'wtab' });
  F.view.appendChild(W.h('div', { class: 'wsub' }, T('Panel 1: one frame at the chosen size; the pale part of each bar is paid once for the scene, the solid part grows with the pixels.', '圖 1:所選大小的一幀;每條的淺色是場景付一次的部分,深色隨像素增加。')));
  var svgA = W.svg(760, 206); F.view.appendChild(svgA);
  F.view.appendChild(W.h('div', { class: 'wsub' }, T('Panel 2: equivalent operations against the number of pixels (both axes logarithmic).', '圖 2:等價運算量對像素數(兩軸都是對數)。')));
  var svgB = W.svg(760, 250); F.view.appendChild(svgB); F.view.appendChild(tab);
  function price() { C[4].pr = lp.get(); }
  function bolt(N) { return C.map(function (c) { return { c: c, s: c.pr * c.sc, p: c.pr * c.px * N }; }); }
  function pt(N) { return Math.pow(2, spp.get()) * N * (2 * bn.get() + 1) * C[4].pr; }
  function draw() {
    price();
    var N = Math.pow(10, lg.get()), b = bolt(N), tot = b.reduce(function (a, x) { return a + x.s + x.p; }, 0), ptv = pt(N), mx = Math.max(tot, ptv) * 1.02;
    var X0 = 120, XW = 540;
    svgA.textContent = '';
    svgA.appendChild(W.text(0, 40, 'Pluma', 'wt-b')); svgA.appendChild(W.text(0, 138, 'path tracing', 'wt-b'));
    var x = X0;
    b.forEach(function (r) {
      var ws = r.s / mx * XW, wp = r.p / mx * XW;
      if (ws > 0) svgA.appendChild(W.s('rect', { x: x, y: 20, width: Math.max(ws, 0.5), height: 30, class: 'wf ' + r.c.k, 'fill-opacity': 0.4 })); x += ws;
      if (wp > 0) svgA.appendChild(W.s('rect', { x: x, y: 20, width: Math.max(wp, 0.5), height: 30, class: 'wf ' + r.c.k })); x += wp;
    });
    svgA.appendChild(W.text(X0 + tot / mx * XW + 6, 40, W.num(tot, 1), 'wt'));
    svgA.appendChild(W.s('rect', { x: X0, y: 118, width: Math.max(ptv / mx * XW, 0.5), height: 30, class: 'wf wa' }));
    svgA.appendChild(W.text(X0 + ptv / mx * XW + 6, 138, W.num(ptv, 1), 'wt'));
    svgA.appendChild(W.text(X0, 68, T('every class apart, then added at its price', '每一類各自算,再依價格相加'), 'wt-m'));
    svgA.appendChild(W.text(X0, 166, T('line segments only: samples × (2 × bounces + 1) a pixel', '只有線段:樣本數 × (2 × 反彈 + 1) 每像素'), 'wt-m'));
    var short = [T('matrix', '矩陣'), T('look-ups', '查詢'), T('vector ops', '向量運算'), T('raster', '光柵'), T('lines', '線段')];
    C.forEach(function (c, i) {
      var gx0 = X0 + i * 118;
      svgA.appendChild(W.s('rect', { x: gx0, y: 190, width: 9, height: 9, class: 'wf ' + c.k }));
      svgA.appendChild(W.text(gx0 + 13, 199, short[i], 'wt-m'));
    });
    /* panel 2 */
    svgB.textContent = '';
    var L = 70, R = 740, Tp = 14, Bt = 210, x0 = 3, x1 = 7, y0 = 5, y1 = 11;
    function gx(n) { return L + (Math.log10(n) - x0) / (x1 - x0) * (R - L); }
    function gy(v) { v = Math.max(v, 1e5); return Bt - (Math.log10(v) - y0) / (y1 - y0) * (Bt - Tp); }
    svgB.appendChild(W.s('rect', { x: L, y: Tp, width: R - L, height: Bt - Tp, class: 'wax' }));
    for (var e = x0; e <= x1; e++) { svgB.appendChild(W.text(gx(Math.pow(10, e)), Bt + 16, '10^' + e, 'wt-m', 'middle')); }
    for (e = y0 + 1; e <= y1; e += 2) { svgB.appendChild(W.s('line', { x1: L, x2: R, y1: gy(Math.pow(10, e)), y2: gy(Math.pow(10, e)), class: 'wgrid' })); svgB.appendChild(W.text(L - 6, gy(Math.pow(10, e)) + 4, '10^' + e, 'wt-m', 'end')); }
    var pb = '', pp = '';
    for (var q = x0; q <= x1 + 1e-9; q += 0.1) { var n = Math.pow(10, q), t2 = bolt(n).reduce(function (a, z) { return a + z.s + z.p; }, 0); pb += (q === x0 ? 'M' : 'L') + gx(n).toFixed(1) + ',' + gy(t2).toFixed(1); pp += (q === x0 ? 'M' : 'L') + gx(n).toFixed(1) + ',' + gy(pt(n)).toFixed(1); }
    svgB.appendChild(W.s('path', { d: pb, class: 'wln wb' })); svgB.appendChild(W.s('path', { d: pp, class: 'wln wa' }));
    svgB.appendChild(W.s('line', { x1: L + 12, x2: L + 36, y1: Tp + 16, y2: Tp + 16, class: 'wln wb' })); svgB.appendChild(W.text(L + 42, Tp + 20, 'Pluma', 'wt-b'));
    svgB.appendChild(W.s('line', { x1: L + 12, x2: L + 36, y1: Tp + 36, y2: Tp + 36, class: 'wln wa' })); svgB.appendChild(W.text(L + 42, Tp + 40, 'path tracing', 'wt-b'));
    svgB.appendChild(W.s('line', { x1: gx(N), x2: gx(N), y1: Tp, y2: Bt, class: 'wmark' }));
    svgB.appendChild(W.text((L + R) / 2, Bt + 36, T('pixels', '像素數'), 'wt-m', 'middle'));
    /* the crossing */
    var S = b.reduce(function (a, z) { return a + z.s; }, 0), pxc = C.reduce(function (a, c) { return a + c.pr * c.px; }, 0), q1 = Math.pow(2, spp.get()) * (2 * bn.get() + 1) * C[4].pr;
    var msg;
    if (q1 > pxc) { var nc = S / (q1 - pxc); msg = T('Above about ' + W.num(nc, 1) + ' pixels the frame of Pluma is cheaper than path tracing with these settings: the scene half is paid once, path tracing pays for every pixel.', '像素數超過約 ' + W.num(nc, 1) + ' 之後,在這組設定下 Pluma 的一幀比 path tracing 便宜:場景那一半只付一次,path tracing 每個像素都要付。'); if (nc >= 1e3 && nc <= 1e7) { svgB.appendChild(W.s('circle', { cx: gx(nc), cy: gy(S + pxc * nc), r: 5, class: 'wdot' })); } }
    else msg = T('With these settings path tracing is cheaper at every size: its cost per pixel is below the pixel half of Pluma.', '在這組設定下,path tracing 在任何大小都比較便宜:它每像素的成本低於 Pluma 的像素那一半。');
    F.read.textContent = msg + ' ' + T('(Toy counts; the measured ones are in the results part.)', '(玩具數字;量到的在結果部分。)');
    var rows = b.map(function (r) { return W.h('tr', null, W.h('td', null, W.h('span', { class: 'wsw wf ' + r.c.k }), r.c.n), W.h('td', null, W.num(r.c.sc, 1)), W.h('td', null, r.c.px), W.h('td', null, r.c.pr), W.h('td', null, W.num(r.s + r.p, 1))); });
    tab.textContent = '';
    tab.appendChild(W.h('table', null, W.h('tr', null, W.h('th', null, T('class', '類別')), W.h('th', null, T('scene count', '場景那一半')), W.h('th', null, T('per pixel', '每像素')), W.h('th', null, T('price', '價格')), W.h('th', null, T('equivalent ops', '等價運算量'))), rows));
  }
  draw();
});
