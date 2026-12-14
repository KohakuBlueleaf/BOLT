/* balance: the damped symmetric scaling that makes the formula kind's tables reciprocal in the exact measure, then the hand-out. Three elements, toy numbers.
   per pass: r_a = sum_b J_ab + sigma_a; u_a = 1/2 log(e_a / r_a); log J_ab += u_a + u_b; log sigma_a += u_a.
   hand-out: D_ab = e_a J_ab / r_a, h_a = e_a sigma_a / r_a, H_ab = min(D_ab, D_ba), loss l_a = sum_b (D_ab - H_ab). */
BOLT_W.define('balance', function (root, W) {
  var T = W.T, timer = null, NM = ['a', 'b', 'c'];
  var F = W.frame(root, T('Making a table reciprocal in the exact measure (three elements, toy)', '把表變成對精確測度互易(三個元素;玩具)'));
  var E = [1, 1, 2], G0 = { ab: 0.3, ac: 0.5, bc: 0.6 }, S0 = [0.10, 0.05, 0.40];
  var G = { ab: G0.ab, ac: G0.ac, bc: G0.bc }, S = S0.slice();
  var ps = W.slider(T('scaling passes', '縮放的次數'), 0, 64, 1, 8, null, draw);
  var ho = W.check(T('show the hand-out', '顯示分配'), true, draw);
  var play = W.h('button', { type: 'button', class: 'wbtn', onclick: function () {
    if (timer) { clearInterval(timer); timer = null; play.textContent = T('play', '播放'); return; }
    ps.set(0); draw(); play.textContent = T('stop', '停止');
    timer = setInterval(function () { if (ps.get() >= 64) { clearInterval(timer); timer = null; play.textContent = T('play', '播放'); return; } ps.set(ps.get() + 1); draw(); }, 200); } }, T('play', '播放'));
  var inputs = {};
  function num(key, getv, setv) { var i = W.h('input', { type: 'number', step: '0.05', min: '0', value: getv(), class: 'wnum', 'aria-label': key }); i.addEventListener('input', function () { var v = parseFloat(i.value); if (v >= 0) { setv(v); draw(); } }); inputs[key] = i; return W.h('label', { class: 'wc wcell' }, W.h('span', { class: 'wl' }, key), i); }
  var edit = W.h('div', { class: 'wnums' }, num('G_ab', function () { return G.ab; }, function (v) { G.ab = v; }), num('G_ac', function () { return G.ac; }, function (v) { G.ac = v; }), num('G_bc', function () { return G.bc; }, function (v) { G.bc = v; }),
    num('σ_a', function () { return S[0]; }, function (v) { S[0] = v; }), num('σ_b', function () { return S[1]; }, function (v) { S[1] = v; }), num('σ_c', function () { return S[2]; }, function (v) { S[2] = v; }));
  var rst = W.h('button', { type: 'button', class: 'wbtn', onclick: function () { G = { ab: G0.ab, ac: G0.ac, bc: G0.bc }; S = S0.slice(); inputs['G_ab'].value = G.ab; inputs['G_ac'].value = G.ac; inputs['G_bc'].value = G.bc; inputs['σ_a'].value = S[0]; inputs['σ_b'].value = S[1]; inputs['σ_c'].value = S[2]; draw(); } }, T('reset', '重設'));
  F.controls.appendChild(ps.el); F.controls.appendChild(play); F.controls.appendChild(ho.el); F.controls.appendChild(rst); F.view.appendChild(edit);
  var svg = W.svg(760, 250); F.view.appendChild(svg);
  var tab = W.h('div', { class: 'wtab' }); F.view.appendChild(tab);
  function run(n) {
    var J = [[0, G.ab, G.ac], [G.ab, 0, G.bc], [G.ac, G.bc, 0]], sg = S.slice(), p, a, b, r, u;
    for (p = 0; p < n; p++) {
      r = [0, 1, 2].map(function (i) { return J[i][0] + J[i][1] + J[i][2] + sg[i]; });
      u = r.map(function (v, i) { return 0.5 * Math.log(E[i] / v); });
      for (a = 0; a < 3; a++) for (b = 0; b < 3; b++) if (a !== b) J[a][b] *= Math.exp(u[a] + u[b]);
      for (a = 0; a < 3; a++) sg[a] *= Math.exp(u[a]);
    }
    r = [0, 1, 2].map(function (i) { return J[i][0] + J[i][1] + J[i][2] + sg[i]; });
    return { J: J, sg: sg, r: r };
  }
  function draw() {
    var n = ps.get(), R = run(n), a, b;
    svg.textContent = '';
    var cs = 48, ox = 90, oy = 44, mx = 0.9;
    svg.appendChild(W.text(ox, 16, T('table J (after the passes) and the sink', '表 J(縮放之後)與沉降'), 'wt-m'));
    for (a = 0; a < 3; a++) { svg.appendChild(W.text(ox - 10, oy + a * cs + cs / 2 + 4, NM[a], 'wt-b', 'end')); svg.appendChild(W.text(ox + a * cs + cs / 2, oy - 6, NM[a], 'wt-b', 'middle')); }
    svg.appendChild(W.text(ox + 3 * cs + cs / 2 + 6, oy - 6, T('sink', '沉降'), 'wt-b', 'middle'));
    for (a = 0; a < 3; a++) for (b = 0; b < 4; b++) {
      var v = b < 3 ? R.J[a][b] : R.sg[a];
      svg.appendChild(W.s('rect', { x: ox + b * cs + (b === 3 ? 12 : 0), y: oy + a * cs, width: cs - 2, height: cs - 2, class: 'wf ' + (b === 3 ? 'wk' : 'wm'), 'fill-opacity': Math.min(1, v / mx) * .85 + .05 }));
      svg.appendChild(W.text(ox + b * cs + (b === 3 ? 12 : 0) + cs / 2 - 1, oy + a * cs + cs / 2 + 4, v.toFixed(2), 'wt', 'middle'));
    }
    var bx = 400, bw = 300;
    svg.appendChild(W.text(bx, 16, T('row sums r against the targets e (bars; the line is e)', '每列的和 r 對目標 e(長條;線是 e)'), 'wt-m'));
    var dev = 0;
    for (a = 0; a < 3; a++) {
      var y = oy + a * cs, sc = bw / 2.4;
      svg.appendChild(W.text(bx - 8, y + 26, NM[a], 'wt-b', 'end'));
      svg.appendChild(W.s('rect', { x: bx, y: y + 8, width: R.r[a] * sc, height: 22, class: 'wf wb' }));
      svg.appendChild(W.s('line', { x1: bx + E[a] * sc, x2: bx + E[a] * sc, y1: y + 2, y2: y + 36, stroke: 'var(--fg)', 'stroke-width': 2 }));
      svg.appendChild(W.text(bx + R.r[a] * sc + 6, y + 24, R.r[a].toFixed(3), 'wt'));
      dev = Math.max(dev, Math.abs(R.r[a] - E[a]) / E[a]);
    }
    svg.appendChild(W.text(bx, oy + 3 * cs + 14, T('largest |r - e| / e: ' + dev.toExponential(2), '最大的 |r - e| / e:' + dev.toExponential(2)), 'wt-b'));
    tab.textContent = '';
    if (ho.get()) {
      var D = [0, 1, 2].map(function (i) { return [0, 1, 2].map(function (j) { return E[i] * R.J[i][j] / R.r[i]; }); }), rows = [];
      for (a = 0; a < 3; a++) {
        var oth = 0, loss = 0; for (b = 0; b < 3; b++) if (a !== b) { oth += Math.min(D[a][b], D[b][a]); loss += D[a][b] - Math.min(D[a][b], D[b][a]); }
        var sink = E[a] * R.sg[a] / R.r[a], tot = (oth + sink + loss) / E[a];
        rows.push(W.h('tr', null, W.h('td', null, NM[a]), W.h('td', null, (oth / E[a]).toFixed(3)), W.h('td', null, (sink / E[a]).toFixed(3)), W.h('td', null, (loss / E[a]).toFixed(3)), W.h('td', null, tot.toFixed(3))));
      }
      tab.appendChild(W.h('table', null, W.h('tr', null, W.h('th', null, T('element', '元素')), W.h('th', null, T('to the others', '給其他元素')), W.h('th', null, T('to the sink', '給沉降')), W.h('th', null, T('loss', '損失')), W.h('th', null, T('sum', '和'))), rows));
    }
    F.read.textContent = T('Each pass multiplies J by exp(u_a + u_b) and the sink by exp(u_a), with u_a = ½ log(e_a / r_a): J stays symmetric, so the table is reciprocal in the exact measure, and the row sums approach e. The hand-out then gives each element the shares of what it sends to the others (the smaller of D_ab and D_ba), to the sink and as a small loss; they sum to 1.', '每次縮放把 J 乘上 exp(u_a + u_b)、沉降乘上 exp(u_a),u_a = ½ log(e_a / r_a):J 保持對稱,所以表對精確的測度是互易的,每列的和趨近 e。分配再給每個元素:送給其他元素的份(D_ab 與 D_ba 較小的那一個)、送給沉降的份與一小份損失;三者的和是 1。');
  }
  draw();
});
