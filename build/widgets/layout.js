/* layout: one matrix, different layouts, and the layout never changes the operator. Toy 8 x 8 operator: a diffuse surface (rank 1, rho = 0.6, every entry rho / 8)
   plus a mirror (the permutation k -> 7 - k, weight 0.4), so every column sums to 1 (the mirror weight is 0.4, not 0.8, to keep the columns at most 1). Toy. */
BOLT_W.define('layout', function (root, W) {
  var T = W.T, N = 8, BS = [1, 2, 4, 8], mode = 'sparse';
  var F = W.frame(root, T('One matrix, three layouts (toy 8 × 8 operator)', '一個矩陣,三種存法(8 × 8 的玩具算子)'));
  var ch = W.choice([['sparse', T('sparse triplets', '稀疏表')], ['dense', T('dense blocks', '依組稠密')], ['low', T('low rank by group', '依組低秩')]], 'sparse', function (v) { mode = v; draw(); });
  var bs = W.slider(T('group size', '每組的大小'), 0, 3, 1, 1, function (v) { return BS[v]; }, draw);
  var eps = W.slider(T('tolerance ε (low rank)', '容差 ε(低秩)'), 0, 0.3, 0.01, 0.05, function (v) { return v.toFixed(2); }, draw);
  F.controls.appendChild(ch); F.controls.appendChild(bs.el); F.controls.appendChild(eps.el);
  var svg = W.svg(760, 330); F.view.appendChild(svg);
  var A = []; (function () { for (var i = 0; i < N; i++) { A.push([]); for (var j = 0; j < N; j++) A[i].push(0.6 / 8 + (i === N - 1 - j ? 0.4 : 0)); } })();
  function jacobi(S, n) {
    var V = [], i, j, p, q, sweep; for (i = 0; i < n; i++) { V.push([]); for (j = 0; j < n; j++) V[i].push(i === j ? 1 : 0); }
    for (sweep = 0; sweep < 40; sweep++) {
      var off = 0; for (p = 0; p < n; p++) for (q = p + 1; q < n; q++) off += S[p][q] * S[p][q];
      if (off < 1e-22) break;
      for (p = 0; p < n; p++) for (q = p + 1; q < n; q++) {
        if (Math.abs(S[p][q]) < 1e-18) continue;
        var th = (S[q][q] - S[p][p]) / (2 * S[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c, k;
        for (k = 0; k < n; k++) { var a = S[k][p], b = S[k][q]; S[k][p] = c * a - s * b; S[k][q] = s * a + c * b; }
        for (k = 0; k < n; k++) { var a2 = S[p][k], b2 = S[q][k]; S[p][k] = c * a2 - s * b2; S[q][k] = s * a2 + c * b2; }
        for (k = 0; k < n; k++) { var a3 = V[k][p], b3 = V[k][q]; V[k][p] = c * a3 - s * b3; V[k][q] = s * a3 + c * b3; }
      }
    }
    var w = []; for (i = 0; i < n; i++) w.push(S[i][i]); return { w: w, V: V };
  }
  /* a pair of groups: rows r0..r0+R, columns c0..c0+C; returns {stored, rank, B} with B the stored (possibly truncated, column sums restored) block */
  function pair(r0, c0, R, C, e) {
    var B = [], i, j, k; for (i = 0; i < R; i++) { B.push([]); for (j = 0; j < C; j++) B[i].push(A[r0 + i][c0 + j]); }
    var fro = 0; B.forEach(function (r) { r.forEach(function (v) { fro += v * v; }); }); fro = Math.sqrt(fro);
    var AtA = []; for (i = 0; i < C; i++) { AtA.push([]); for (j = 0; j < C; j++) { var s = 0; for (k = 0; k < R; k++) s += B[k][i] * B[k][j]; AtA[i].push(s); } }
    var ev = jacobi(AtA, C), idx = ev.w.map(function (v, i2) { return i2; }).sort(function (a, b) { return ev.w[b] - ev.w[a]; });
    var sig = idx.map(function (i2) { return Math.sqrt(Math.max(0, ev.w[i2])); });
    var r = 0; while (r < Math.min(R, C)) { var tail = 0; for (k = r; k < sig.length; k++) tail += sig[k] * sig[k]; if (Math.sqrt(tail) <= e * fro + 1e-15) break; r++; }
    if (r * (R + C) >= R * C) return { stored: R * C, rank: Math.min(R, C), B: B, dense: true };
    var Br = []; for (i = 0; i < R; i++) { Br.push([]); for (j = 0; j < C; j++) Br[i].push(0); }
    for (k = 0; k < r; k++) { var v = ev.V.map(function (row) { return row[idx[k]]; }); for (i = 0; i < R; i++) { var u = 0; for (j = 0; j < C; j++) u += B[i][j] * v[j]; for (j = 0; j < C; j++) Br[i][j] += u * v[j]; } }
    for (j = 0; j < C; j++) { var s0 = 0, s1 = 0; for (i = 0; i < R; i++) { s0 += B[i][j]; s1 += Br[i][j]; } if (s1 > 1e-15) for (i = 0; i < R; i++) Br[i][j] *= s0 / s1; }
    return { stored: r * (R + C), rank: r, B: Br, dense: false };
  }
  function draw() {
    svg.textContent = '';
    var b = BS[bs.get()], e = eps.get(), cs = 36, ox = 20, oy = 24, g, h, i, j, stored = 0, maxd = 0, maxcol = 0, info = [];
    var M = []; for (i = 0; i < N; i++) { M.push(A[i].slice()); }
    var cols0 = []; for (j = 0; j < N; j++) { var s = 0; for (i = 0; i < N; i++) s += A[i][j]; cols0.push(s); }
    if (mode === 'low') {
      for (g = 0; g < N / b; g++) for (h = 0; h < N / b; h++) {
        var pr = pair(g * b, h * b, b, b, e); stored += pr.stored; info.push([g, h, pr]);
        for (i = 0; i < b; i++) for (j = 0; j < b; j++) { M[g * b + i][h * b + j] = pr.B[i][j]; maxd = Math.max(maxd, Math.abs(pr.B[i][j] - A[g * b + i][h * b + j])); }
      }
    } else stored = N * N;
    for (j = 0; j < N; j++) { var s2 = 0; for (i = 0; i < N; i++) s2 += M[i][j]; maxcol = Math.max(maxcol, Math.abs(s2 - cols0[j])); }
    svg.appendChild(W.text(ox, 14, T('the operator (colour = value)', '算子(顏色 = 數值)'), 'wt-m'));
    for (i = 0; i < N; i++) for (j = 0; j < N; j++) {
      svg.appendChild(W.s('rect', { x: ox + j * cs, y: oy + i * cs, width: cs - 1, height: cs - 1, class: 'wf wm', 'fill-opacity': Math.min(1, M[i][j] / 0.5) * .9 + .06 }));
      svg.appendChild(W.text(ox + j * cs + cs / 2, oy + i * cs + cs / 2 + 4, M[i][j].toFixed(2).replace(/^0/, ''), 'wt', 'middle'));
      if (mode === 'sparse') svg.appendChild(W.s('rect', { x: ox + j * cs + 1, y: oy + i * cs + 1, width: cs - 3, height: cs - 3, fill: 'none', stroke: 'var(--fg)', 'stroke-width': 1, 'stroke-opacity': .5 }));
    }
    if (mode !== 'sparse') for (g = 0; g < N / b; g++) for (h = 0; h < N / b; h++) {
      var dn = mode === 'dense' || (info.find && info.find(function (x) { return x[0] === g && x[1] === h; }).slice(2)[0].dense);
      svg.appendChild(W.s('rect', { x: ox + h * b * cs + 1, y: oy + g * b * cs + 1, width: b * cs - 3, height: b * cs - 3, fill: 'none', stroke: dn ? 'var(--wb)' : 'var(--wa)', 'stroke-width': 2.4 }));
      if (mode === 'low' && b > 1) { var pp = info[g * (N / b) + h][2]; svg.appendChild(W.text(ox + h * b * cs + 5, oy + g * b * cs + 13, pp.dense ? T('dense', '稠密') : 'r = ' + pp.rank, 'wt-b')); }
    }
    var tx = 340;
    svg.appendChild(W.text(tx, 40, T('stored values: ' + stored + ' of 64', '存的值:' + stored + ' / 64'), 'wt-b'));
    svg.appendChild(W.text(tx, 66, T('multiply-adds of one application: ' + stored + ' (the same number)', '一次作用的乘加:' + stored + '(同一個數)'), 'wt'));
    svg.appendChild(W.text(tx, 92, T('largest change of a column sum: ' + maxcol.toExponential(1) + (mode === 'low' ? ' (columns rescaled to keep their sums)' : ''), '一欄的和的最大改變:' + maxcol.toExponential(1) + (mode === 'low' ? '(每欄重新縮放,保持原來的和)' : '')), 'wt'));
    svg.appendChild(W.text(tx, 118, T('largest change of an entry: ' + maxd.toFixed(3), '一個元素的最大改變:' + maxd.toFixed(3)), 'wt'));
    svg.appendChild(W.text(tx, 160, T('blue frame: stored dense; orange frame: stored as factors', '藍框:存成稠密;橘框:存成因子'), 'wt-m'));
    svg.appendChild(W.text(tx, 180, T('a pair of R × C stores r (R + C) values as factors', '一對 R × C 存成因子要 r (R + C) 個值'), 'wt-m')); svg.appendChild(W.text(tx, 198, T('and pays only if r (R + C) < R C', '只有 r (R + C) < R C 才划算'), 'wt-m'));
    svg.setAttribute('viewBox', '0 0 760 ' + (oy + N * cs + 12));
    F.read.textContent = T('A layout changes how the operator is stored, not the operator: the sparse and the dense layouts hold the same values to rounding, and the low-rank layout holds them to the tolerance with every column sum kept, so energy is neither made nor lost by the layout. The diffuse part is rank 1 and the mirror a permutation of full rank.', '存法只改變算子怎麼存,不改變算子:稀疏與稠密存的是同樣的值(到捨入為止),低秩存到容差為止、而且每一欄的和不變,所以存法不會多出或少掉能量。漫射的部分是秩 1,鏡面是滿秩的置換。');
  }
  draw();
});
