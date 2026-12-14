/* read-expansion: the expansion count k on the two-surface toy of the text. Albedo 0.5 each, L_e = (1, 0), true L = (4/3, 2/3), pixel weight W = (0, 1), true I = 2/3.
   I_k = sum_{j<k} <(T*)^j W, L_e> + <(T*)^k W, U>, with T* W = (0.5 W_2, 0.5 W_1). Second mode: a fixed lattice with a defect delta in the second component. Toy values. */
BOLT_W.define('read-expansion', function (root, W) {
  var T = W.T;
  var F = W.frame(root, T('The expansion count k on a two-surface toy', '兩個表面的玩具上的展開次數 k'));
  var kc = W.slider(T('expansion count k', '展開次數 k'), 0, 6, 1, 1, null, draw);
  var e1 = W.slider(T('error of the solution, surface 1', '解的誤差,表面 1'), -0.3, 0.3, 0.001, -0.133, function (v) { return v.toFixed(3); }, draw);
  var e2 = W.slider(T('error of the solution, surface 2', '解的誤差,表面 2'), -0.3, 0.3, 0.001, 0.033, function (v) { return v.toFixed(3); }, draw);
  var fx = W.check(T('fixed lattice', '固定的格點'), false, function () { dsl.el.style.display = fx.get() ? '' : 'none'; draw(); });
  var dsl = W.slider(T('defect', '缺口'), 0, 0.2, 0.01, 0.1, function (v) { return v.toFixed(2); }, draw); dsl.el.style.display = 'none';
  [kc, e1, e2, fx, dsl].forEach(function (c) { F.controls.appendChild(c.el); });
  var svg = W.svg(760, 300); F.view.appendChild(svg);
  var Le = [1, 0], L = [4 / 3, 2 / 3], Wt = [0, 1];
  function Ts(w) { return [0.5 * w[1], 0.5 * w[0]]; }       /* the adjoint of the toy T (T is symmetric here) */
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1]; }
  function draw() {
    var k = kc.get(), U = [L[0] + e1.get(), L[1] + e2.get()], I = 2 / 3;
    svg.textContent = '';
    if (!fx.get()) {
      var vecs = [Wt], j; for (j = 1; j <= 6; j++) vecs.push(Ts(vecs[j - 1]));
      var vals = [], acc = 0;
      for (j = 0; j <= 6; j++) { vals.push(acc + dot(vecs[j], U)); acc += dot(vecs[j], Le); }
      var X0 = 70, XW = 600, ymax = 0.9, gy = function (v) { return 230 - v / ymax * 200; };
      svg.appendChild(W.s('rect', { x: X0, y: 30, width: XW, height: 200, class: 'wax' }));
      svg.appendChild(W.s('line', { x1: X0, x2: X0 + XW, y1: gy(I), y2: gy(I), class: 'wmark' }));
      svg.appendChild(W.text(X0 + XW + 6, gy(I) + 4, T('true I = 0.667', '真值 I = 0.667'), 'wt-m'));
      svg.appendChild(W.text(X0 - 6, 24, 'I_k', 'wt-m', 'end'));
      for (j = 0; j <= 6; j++) {
        var bx = X0 + 20 + j * 84;
        svg.appendChild(W.s('rect', { x: bx, y: gy(vals[j]), width: 44, height: Math.max(0.5, 230 - gy(vals[j])), class: 'wf ' + (j === k ? 'wa' : 'wk'), 'fill-opacity': j === k ? 1 : .35 }));
        svg.appendChild(W.text(bx + 22, 248, 'k = ' + j, 'wt-m', 'middle'));
        svg.appendChild(W.text(bx + 22, gy(vals[j]) - 5, vals[j].toFixed(3), 'wt', 'middle'));
      }
      svg.appendChild(W.text(X0, 276, T('the weight pushed j times (T*)^j W:  ', '推 j 次的權重 (T*)^j W:  ') + vecs.slice(0, k + 1).map(function (v, i) { return '(' + v[0].toFixed(2) + ', ' + v[1].toFixed(2) + ')'; }).join('  '), 'wt-m'));
      var err = vals[k] - I;
      F.read.textContent = T('At k = ' + k + ' the pixel is ' + vals[k].toFixed(3) + ', its error ' + (err >= 0 ? '+' : '') + err.toFixed(3) + ' = <(T*)^k W, U - L>. Each push multiplies the error of the solution by the albedo: the error of the terminal value falls with k, and the first k terms use the exact emission.', 'k = ' + k + ' 時像素是 ' + vals[k].toFixed(3) + ',誤差 ' + (err >= 0 ? '+' : '') + err.toFixed(3) + ' = <(T*)^k W, U - L>。每推一次,解的誤差乘上一次反照率:終值的誤差隨 k 下降,前 k 項用的是精確的發光。');
    } else {
      var d = dsl.get(), dq = [0, -d], lim = [(4 / 3) * (0 * 1 + 0.5 * dq[1]), (4 / 3) * (0.5 * dq[0] + dq[1])];
      var T1 = function (v) { return [0.5 * v[1], 0.5 * v[0]]; }, out;
      out = []; var u0 = [U[0] - L[0], U[1] - L[1]], tj = u0, acc2 = [0, 0], pw = dq;
      for (j2 = 0; j2 <= 6; j2++) { out.push([tj[0] + acc2[0], tj[1] + acc2[1]]); acc2 = [acc2[0] + pw[0], acc2[1] + pw[1]]; pw = T1(pw); tj = T1(tj); }
      var X1 = 70, XW1 = 600, ys = 0.4, gy2 = function (v) { return 150 - v / ys * 110; };
      svg.appendChild(W.s('rect', { x: X1, y: 30, width: XW1, height: 240, class: 'wax' }));
      svg.appendChild(W.s('line', { x1: X1, x2: X1 + XW1, y1: gy2(0), y2: gy2(0), class: 'wmark' }));
      svg.appendChild(W.s('line', { x1: X1, x2: X1 + XW1, y1: gy2(lim[1]), y2: gy2(lim[1]), class: 'wln wa', 'stroke-dasharray': '5 4' }));
      svg.appendChild(W.text(X1 + XW1 + 6, gy2(lim[1]) + 4, T('limit', '極限'), 'wt-m'));
      svg.appendChild(W.text(X1 - 6, 24, T('L_k - L, surface 2', 'L_k - L,表面 2'), 'wt-m', 'end'));
      var pts = out.map(function (o, i) { return (i ? 'L' : 'M') + (X1 + 30 + i * 90) + ',' + gy2(o[1]); }).join('');
      svg.appendChild(W.s('path', { d: pts, class: 'wln wb' }));
      out.forEach(function (o, i) { svg.appendChild(W.s('circle', { cx: X1 + 30 + i * 90, cy: gy2(o[1]), r: i === k ? 6 : 3.5, class: 'wf ' + (i === k ? 'wa' : 'wb') })); svg.appendChild(W.text(X1 + 30 + i * 90, 290, 'k = ' + i, 'wt-m', 'middle')); });
      F.read.textContent = T('With a fixed lattice the nodes carry a defect δ = (0, -' + d.toFixed(2) + ') on the true light. L_k - L = T^k (U - L) + Σ_{j<k} T^j δ: the first term dies out, the second tends to (I - T)^-1 δ = (' + lim[0].toFixed(3) + ', ' + lim[1].toFixed(3) + '), not to 0: a small bright spot that falls between the nodes is not recovered however large k is.', '固定的格點在真實的光上有一個缺口 δ = (0, -' + d.toFixed(2) + ')。L_k - L = T^k (U - L) + Σ_{j<k} T^j δ:第一項消失,第二項趨近 (I - T)^-1 δ = (' + lim[0].toFixed(3) + ', ' + lim[1].toFixed(3) + '),不是 0:一個落在格點之間的小亮點,k 再大也讀不回來。');
    }
  }
  draw();
});
