/* lose: what a discretisation loses. The exact light L(x) on [0, 1], the field (bin means P L), and what the bins cannot hold (I - P) L, carried by lines; the sum never changes. Toy lights. */
BOLT_W.define('lose', function (root, W) {
  var T = W.T, NBS = [2, 3, 4, 6, 8, 12, 16, 32, 64], kind = 'jump';
  var F = W.frame(root, T('What the bins lose, and what the lines carry (toy light)', '面格損失什麼、線帶什麼(玩具的光)'));
  var nb = W.slider(T('position bins', '位置格數'), 0, 8, 1, 2, function (v) { return NBS[v]; }, draw);
  var x0 = W.slider(T('jump position', '跳變的位置'), 0.1, 0.9, 0.01, 0.4, function (v) { return v.toFixed(2); }, draw);
  var ch = W.choice([['jump', T('jump', '跳變')], ['lobe', T('narrow lobe', '窄的波瓣')], ['ramp', T('smooth ramp', '平滑的斜坡')]], 'jump', function (v) { kind = v; draw(); });
  F.controls.appendChild(nb.el); F.controls.appendChild(x0.el); F.controls.appendChild(ch);
  var svg = W.svg(760, 330); F.view.appendChild(svg);
  function L(x) { var c = x0.get(); if (kind === 'jump') return x < c ? 0.1 : 1; if (kind === 'lobe') return 0.15 + Math.exp(-(x - c) * (x - c) / (2 * 0.05 * 0.05)); return 0.1 + 0.9 * x; }
  function draw() {
    svg.textContent = '';
    var n = NBS[nb.get()], M = 2000, i, b, m = [];
    for (b = 0; b < n; b++) { var a = 0, cnt = 0; for (i = 0; i < M; i++) { var x = (i + .5) / M; if (Math.floor(x * n) === b) { a += L(x); cnt++; } } m.push(a / cnt); }
    var P = function (x) { return m[Math.min(n - 1, Math.floor(x * n))]; };
    var meanL = 0; for (i = 0; i < M; i++) meanL += L((i + .5) / M); meanL /= M;
    var num = 0, den = 0; for (i = 0; i < M; i++) { var xx = (i + .5) / M; num += Math.abs(L(xx) - P(xx)); den += Math.abs(L(xx) - meanL); }
    var share = den > 0 ? num / den : 0;
    var X0 = 80, XW = 620, panels = [[T('exact light L', '精確的光 L'), 30], [T('the field: bin means P L', '光場:面格的平均 P L'), 128], [T('the part the bins cannot hold (I - P) L: carried by lines', '面格裝不下的部分 (I - P) L:由線承載'), 226]];
    var gx = function (v) { return X0 + v * XW; };
    panels.forEach(function (p) { svg.appendChild(W.s('rect', { x: X0, y: p[1], width: XW, height: 80, class: 'wax' })); svg.appendChild(W.text(X0, p[1] - 5, p[0], 'wt-m')); });
    var gy1 = function (v) { return 30 + 80 - v / 1.15 * 76; }, gy2 = function (v) { return 128 + 80 - v / 1.15 * 76; }, gy3 = function (v) { return 266 - v * 38; };
    for (b = 1; b < n; b++) for (var pn = 0; pn < 3; pn++) svg.appendChild(W.s('line', { x1: gx(b / n), x2: gx(b / n), y1: panels[pn][1], y2: panels[pn][1] + 80, class: 'wgrid', 'stroke-opacity': .5 }));
    var pe = '', pf = '', pr = '', ps = '';
    for (i = 0; i <= M; i++) { var x2 = Math.min(i / M, 0.99999); pe += (i ? 'L' : 'M') + gx(x2).toFixed(1) + ',' + gy1(L(x2)).toFixed(1); ps += (i ? 'L' : 'M') + gx(x2).toFixed(1) + ',' + gy1(P(x2) + (L(x2) - P(x2))).toFixed(1); pr += (i ? 'L' : 'M') + gx(x2).toFixed(1) + ',' + gy3(L(x2) - P(x2)).toFixed(1); }
    for (b = 0; b < n; b++) svg.appendChild(W.s('rect', { x: gx(b / n) + 0.5, y: gy2(m[b]), width: XW / n - 1, height: Math.max(0.5, 208 - gy2(m[b])), class: 'wf wb', 'fill-opacity': .75 }));
    svg.appendChild(W.s('path', { d: pe, class: 'wln wk', 'stroke-width': 2 }));
    svg.appendChild(W.s('path', { d: ps, class: 'wln wa', 'stroke-width': 1.2, 'stroke-dasharray': '5 4' }));
    svg.appendChild(W.s('line', { x1: X0, x2: X0 + XW, y1: gy3(0), y2: gy3(0), class: 'wmark' }));
    svg.appendChild(W.s('path', { d: pr, class: 'wln wa', 'stroke-width': 1.8 }));
    F.read.textContent = T('Share of the light\'s variation that the lines carry: ' + (share * 100).toFixed(0) + ' %. Field + lines = the exact light, always (the dashed line lies on the exact curve). More bins make the share fall for a smooth light; a jump or a lobe inside one bin stays with the lines however fine the bins; the bins decide only where the boundary between field and lines lies, never the picture.', '線承載的部分佔光的變化的 ' + (share * 100).toFixed(0) + ' %。光場加光線永遠等於精確的光(虛線落在精確的曲線上)。面格變細,平滑的光的份額下降;一個落在一格之內的跳變或窄的波瓣,面格再細也留在線上;面格只決定場與線的分界在哪裡,從不決定畫面。');
  }
  draw();
});
