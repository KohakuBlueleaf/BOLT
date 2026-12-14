/* share: the "as needed" ray share from the covariance. b2 = u2 * s2_eff; A = n_eff * b2; C = s2_eff; A <= 1: r = 0; else d = A + C - A C, f = (C + sqrt(d)) / (A + C) (d >= 0) or C / (A + C), r = 1 - f.
   The curve f^2 A + (1 - f)^2 C against f, the level 1, the larger root. Toy values. */
BOLT_W.define('share', function (root, W) {
  var T = W.T;
  var F = W.frame(root, T('How much light must stay on rays (toy values)', '有多少光必須留在光線上(玩具數字)'));
  var ne = W.slider('n_eff', 4, 400, 1, 60, null, draw);
  var u2 = W.slider('u2', 0, 4, 0.05, 2.75, function (v) { return v.toFixed(2); }, draw);
  var s2 = W.slider('s2', 0, 2, 0.05, 0.3, function (v) { return v.toFixed(2); }, draw);
  var hh = W.check(T('hand on to the next receiver (w = 0.5, s2_next = 0.3)', '傳給下一個接收者(w = 0.5,s2_next = 0.3)'), false, draw);
  var dir = W.check(T('set A and C directly', '直接設 A 與 C'), false, function () { ad.el.style.display = cd.el.style.display = dir.get() ? '' : 'none'; draw(); });
  var ad = W.slider('A', -1, 3, 0.05, 1.7, function (v) { return W.num(Math.pow(10, v), 1); }, draw), cd = W.slider('C', 0, 2, 0.05, 0.3, function (v) { return v.toFixed(2); }, draw);
  ad.el.style.display = cd.el.style.display = 'none';
  [ne, u2, s2, hh, dir, ad, cd].forEach(function (c) { F.controls.appendChild(c.el); });
  var svg = W.svg(760, 290); F.view.appendChild(svg);
  function draw() {
    svg.textContent = '';
    var A, C;
    if (dir.get()) { A = Math.pow(10, ad.get()); C = cd.get(); }
    else { var s2e = s2.get() + (hh.get() ? 0.5 * 0.3 : 0); A = ne.get() * u2.get() * s2e; C = s2e; }
    var f, r;
    if (A <= 1) { f = 1; r = 0; } else { var d = A + C - A * C; f = d >= 0 ? (C + Math.sqrt(d)) / (A + C) : C / (A + C); r = 1 - f; }
    var X0 = 60, XW = 420, ymax = Math.max(1.6, Math.min(A, 6)), gx = function (v) { return X0 + v * XW; }, gy = function (v) { return 240 - Math.min(v, ymax) / ymax * 200; };
    svg.appendChild(W.s('rect', { x: X0, y: 40, width: XW, height: 200, class: 'wax' }));
    svg.appendChild(W.s('line', { x1: X0, x2: X0 + XW, y1: gy(1), y2: gy(1), class: 'wmark' })); svg.appendChild(W.text(X0 - 6, gy(1) + 4, '1', 'wt-m', 'end'));
    var p = '', i; for (i = 0; i <= 100; i++) { var x = i / 100; p += (i ? 'L' : 'M') + gx(x).toFixed(1) + ',' + gy(x * x * A + (1 - x) * (1 - x) * C).toFixed(1); }
    svg.appendChild(W.s('path', { d: p, class: 'wln wm' }));
    svg.appendChild(W.s('circle', { cx: gx(f), cy: gy(1), r: 6, class: 'wdot' }));
    svg.appendChild(W.text(gx(f), 262, 'f = ' + f.toFixed(3), 'wt-b', 'middle'));
    svg.appendChild(W.text(X0, 32, 'f² A + (1 - f)² C', 'wt-m')); svg.appendChild(W.text(X0 + XW / 2, 282, T('f: the fraction of the light the entry is allowed to read from the field', 'f:這個進入口可以從場讀的光的比例'), 'wt-m', 'middle'));
    var bx = 520, bw = 200;
    svg.appendChild(W.text(bx, 60, T('where the light goes', '光去哪裡'), 'wt-m'));
    svg.appendChild(W.s('rect', { x: bx, y: 72, width: bw * (1 - r), height: 30, class: 'wf wb' })); svg.appendChild(W.s('rect', { x: bx + bw * (1 - r), y: 72, width: bw * r, height: 30, class: 'wf wa' }));
    svg.appendChild(W.text(bx, 122, T('field ' + (100 * (1 - r)).toFixed(1) + ' %', '光場 ' + (100 * (1 - r)).toFixed(1) + ' %'), 'wt')); svg.appendChild(W.text(bx, 140, T('rays ' + (100 * r).toFixed(1) + ' %', '光線 ' + (100 * r).toFixed(1) + ' %'), 'wt'));
    svg.appendChild(W.text(bx, 178, 'A = ' + A.toFixed(1) + '   C = ' + C.toFixed(2), 'wt-b')); svg.appendChild(W.text(bx, 196, 'f = ' + f.toFixed(3) + '   r = ' + r.toFixed(3), 'wt-b'));
    F.read.textContent = T('A = n_eff · u2 · s2 (the bias against the noise), C = s2. When A ≤ 1 the field may carry all of it (r = 0); above that, the larger root of f² A + (1 - f)² C = 1 is the share the field may carry and the rest stays on rays: a cost, never a wrong picture. With the defaults A = 49.5, C = 0.3, f = 0.125, r = 0.875.', 'A = n_eff · u2 · s2(偏差對雜訊),C = s2。A ≤ 1 時光場可以承載全部(r = 0);超過時,f² A + (1 - f)² C = 1 較大的根是光場可以承載的份額,其餘留在光線上:是一個成本,不是錯的畫面。預設值 A = 49.5、C = 0.3、f = 0.125、r = 0.875。');
  }
  draw();
});
