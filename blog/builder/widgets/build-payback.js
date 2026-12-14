/* build-payback: when does making an operator pay back? Cumulative cost of tracing on demand every frame against building once and using the
   stored operator, with a share of the frames in which the cell's content changes and the operator is built again. TOY costs. */
BOLT_W.define('build-payback', function (root, W) {
  var T = W.T;
  var F = W.frame(root, T('When does a build pay back? (toy costs)', '什麼時候建算子划算?(玩具數字)'));
  var B = W.slider(T('cost of building the operator', '建算子的成本'), 10, 1000, 10, 100, null, draw);
  var cod = W.slider(T('a frame, evaluated on demand', '一幀,按需求值'), 1, 50, 1, 10, null, draw);
  var cst = W.slider(T('a frame, with the stored operator', '一幀,用存好的算子'), 0, 50, 1, 2, null, draw);
  var chg = W.slider(T('frames in which the cell changes', '這個 cell 有改變的幀'), 0, 50, 1, 2, function (v) { return v + ' %'; }, draw);
  var nn = W.slider(T('frames shown', '顯示的幀數'), 10, 1000, 10, 200, null, draw);
  [B, cod, cst, chg, nn].forEach(function (c) { F.controls.appendChild(c.el); });
  var svg = W.svg(760, 300); F.view.appendChild(svg);
  function draw() {
    var b = B.get(), a = cod.get(), s = cst.get(), f = chg.get() / 100, N = nn.get();
    var od = function (n) { return a * n; }, bt = function (n) { return b + (s + f * b) * n; };
    var ymax = Math.max(od(N), bt(N)) * 1.05, L = 70, R = 744, Tp = 16, Bm = 254;
    var gx = function (n) { return L + n / N * (R - L); }, gy = function (v) { return Bm - v / ymax * (Bm - Tp); };
    svg.textContent = '';
    svg.appendChild(W.s('rect', { x: L, y: Tp, width: R - L, height: Bm - Tp, class: 'wax' }));
    for (var i = 0; i <= 4; i++) { var v = ymax * i / 4; svg.appendChild(W.s('line', { x1: L, x2: R, y1: gy(v), y2: gy(v), class: 'wgrid' })); svg.appendChild(W.text(L - 6, gy(v) + 4, W.num(v, 1), 'wt-m', 'end')); }
    for (i = 0; i <= 4; i++) { svg.appendChild(W.text(gx(N * i / 4), Bm + 16, Math.round(N * i / 4), 'wt-m', 'middle')); }
    svg.appendChild(W.text((L + R) / 2, Bm + 36, T('frames', '幀數'), 'wt-m', 'middle'));
    svg.appendChild(W.text(L, Tp - 3, T('cumulative cost', '累積成本'), 'wt-m'));
    svg.appendChild(W.s('path', { d: 'M' + gx(0) + ',' + gy(od(0)) + ' L' + gx(N) + ',' + gy(od(N)), class: 'wln wa' }));
    svg.appendChild(W.s('path', { d: 'M' + gx(0) + ',' + gy(bt(0)) + ' L' + gx(N) + ',' + gy(bt(N)), class: 'wln wb' }));
    svg.appendChild(W.s('line', { x1: L + 12, x2: L + 36, y1: Tp + 16, y2: Tp + 16, class: 'wln wa' })); svg.appendChild(W.text(L + 42, Tp + 20, T('on demand every frame', '每幀按需求值'), 'wt-b'));
    svg.appendChild(W.s('line', { x1: L + 12, x2: L + 36, y1: Tp + 36, y2: Tp + 36, class: 'wln wb' })); svg.appendChild(W.text(L + 42, Tp + 40, T('build, then reuse (rebuilt when the cell changes)', '建一次再重用(cell 改變時重建)'), 'wt-b'));
    var d = a - s - f * b, msg;
    if (d > 0) { var nc = b / d; msg = T('The build pays back after about ' + Math.ceil(nc) + ' frames' + (nc <= N ? '.' : ', beyond the frames shown.') + ' Each frame saves ' + (a - s).toFixed(1) + ' and each change costs ' + b + '.', '建的成本在約 ' + Math.ceil(nc) + ' 幀之後回收' + (nc <= N ? '。' : ',超出顯示的幀數。') + '每一幀省 ' + (a - s).toFixed(1) + ',每次改變要花 ' + b + '。'); if (nc <= N) svg.appendChild(W.s('circle', { cx: gx(nc), cy: gy(od(nc)), r: 5, class: 'wdot' })); }
    else msg = T('It never pays back: the cell changes so often that rebuilding costs more than the frames save. Then on-demand evaluation is the better choice for this cell.', '永遠不會回收:這個 cell 改變得太頻繁,重建的成本比每一幀省下的多。這個 cell 就該按需求值。');
    F.read.textContent = msg;
  }
  draw();
});
