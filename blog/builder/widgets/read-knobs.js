/* read-knobs: the rank-1 lattice of the gather in the cell's sample square, and the three quality settings g, reps, lat. Toy counts only. */
BOLT_W.define('read-knobs', function (root, W) {
  var T = W.T, GS = [2, 4, 8, 16], seed = 1;
  var F = W.frame(root, T('The gather\'s lattice and the three read settings (toy counts)', '收集的格點與讀出的三個設定(玩具數字)'));
  var g = W.slider('g', 1, 4, 1, 3, function (v) { return GS[v - 1]; }, draw);
  var reps = W.slider('reps', 1, 4, 1, 1, null, draw);
  var lat = W.slider('lat', 1, 4, 1, 1, null, draw);
  var btn = W.h('button', { type: 'button', class: 'wbtn', onclick: function () { seed++; draw(); } }, T('new shift', '換一個位移'));
  [g, reps, lat].forEach(function (c) { F.controls.appendChild(c.el); }); F.controls.appendChild(btn);
  var svg = W.svg(760, 280); F.view.appendChild(svg);
  function draw() {
    var G = GS[g.get() - 1], N = G * G, a = G <= 4 ? 3 : 27, R = reps.get(), Lt = lat.get();
    svg.textContent = '';
    var S = 230, x0 = 10, y0 = 24, rg = W.rng(seed * 97 + 5);
    svg.appendChild(W.text(x0, 14, T('one event: N = g² points, one in every row and column', '一個事件:N = g² 個點,每列每行各一個'), 'wt-m'));
    svg.appendChild(W.s('rect', { x: x0, y: y0, width: S, height: S, class: 'wax' }));
    if (N <= 64) for (var i = 1; i < N; i++) { var p = x0 + i * S / N, q = y0 + i * S / N; svg.appendChild(W.s('line', { x1: p, x2: p, y1: y0, y2: y0 + S, class: 'wgrid', 'stroke-opacity': .5 })); svg.appendChild(W.s('line', { x1: x0, x2: x0 + S, y1: q, y2: q, class: 'wgrid', 'stroke-opacity': .5 })); }
    var cx = 500, cy = y0 + S / 2, rr = S / 2;
    svg.appendChild(W.text(cx - rr + 10, 14, T('the same points as directions (cosine law)', '同樣的點變成方向(餘弦律)'), 'wt-m'));
    svg.appendChild(W.s('circle', { cx: cx, cy: cy, r: rr, class: 'wax' }));
    var ks = ['wa', 'wb', 'wm', 'wg'];
    for (var r = 0; r < R; r++) {
      var sx = rg(), sy = rg();
      for (var j = 0; j < N; j++) {
        var u = ((j + .5) / N + sx) % 1, v = (((j * a) % N + .5) / N + sy) % 1;
        svg.appendChild(W.s('circle', { cx: x0 + u * S, cy: y0 + v * S, r: N > 64 ? 1.8 : 3, class: 'wf ' + ks[r], 'fill-opacity': .9 }));
        var rad = Math.sqrt(u), ph = 2 * Math.PI * v;
        svg.appendChild(W.s('circle', { cx: cx + rr * rad * Math.cos(ph), cy: cy + rr * rad * Math.sin(ph), r: N > 64 ? 1.8 : 3, class: 'wf ' + ks[r], 'fill-opacity': .9 }));
      }
    }
    /* the pixel with lat x lat camera lines */
    var px = 650, py = y0 + 20, ps = 90;
    svg.appendChild(W.text(px - 6, 14 + 0, '', 'wt-m'));
    svg.appendChild(W.text(px + ps / 2, py + ps + 20, T('a pixel: lat² lines', '一個像素:lat² 條線'), 'wt-m', 'middle'));
    svg.appendChild(W.s('rect', { x: px, y: py, width: ps, height: ps, class: 'wax' }));
    for (var m = 0; m < Lt; m++) for (var n = 0; n < Lt; n++) svg.appendChild(W.s('circle', { cx: px + (m + .5) * ps / Lt, cy: py + (n + .5) * ps / Lt, r: 3.2, class: 'wf wk' }));
    svg.appendChild(W.text(x0, y0 + S + 22, T('directions an event: ' + N + '   camera lines a pixel: ' + Lt * Lt + '   repetitions: ' + R, '一個事件的方向數:' + N + '   每個像素的相機線數:' + Lt * Lt + '   重複:' + R), 'wt-m'));
    svg.setAttribute('viewBox', '0 0 760 ' + (y0 + S + 34));
    F.read.textContent = T('Lines of the gather at one event for one pixel = lat² × reps × g² = ' + (Lt * Lt * R * N) + ' (a toy count of lines a pixel, one segment each). The points of one repetition are one rigid lattice: one new shift moves them all together.', '一個像素在一個事件上收集的線 = lat² × reps × g² = ' + (Lt * Lt * R * N) + '(每個像素的線數的玩具算法,每條一個線段)。一次重複的點是一個剛性的格點:換一個位移,它們一起移動。');
  }
  draw();
});
