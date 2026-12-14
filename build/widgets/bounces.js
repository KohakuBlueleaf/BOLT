/* bounces: how bounces accumulate into the global field. Two cells A (lamp, reflectance rho_A) and B (no lamp, rho_B) sharing one face bin:
   y_A = rho_A x_A + 1, y_B = rho_B x_B, x_A = y_B, x_B = y_A. The series y_A = sum_k (rho_A rho_B)^k, y_B = rho_B y_A; term j is the light that crossed the face j times. Toy values. */
BOLT_W.define('bounces', function (root, W) {
  var T = W.T, timer = null;
  var F = W.frame(root, T('How the bounces add up (two cells, one face bin; toy)', '反彈怎麼累加成全域的光(兩個 cell、一個面格;玩具)'));
  var ra = W.slider('ρ_A', 0, 0.95, 0.01, 0.5, function (v) { return v.toFixed(2); }, draw);
  var rb = W.slider('ρ_B', 0, 0.95, 0.01, 0.4, function (v) { return v.toFixed(2); }, draw);
  var jj = W.slider(T('crossings j', '穿過介面的次數 j'), 0, 12, 1, 0, null, draw);
  var play = W.h('button', { type: 'button', class: 'wbtn', onclick: function () {
    if (timer) { clearInterval(timer); timer = null; play.textContent = T('play', '播放'); return; }
    if (jj.get() >= 12) jj.set(0); draw(); play.textContent = T('stop', '停止');
    timer = setInterval(function () { if (jj.get() >= 12) { clearInterval(timer); timer = null; play.textContent = T('play', '播放'); return; } jj.set(jj.get() + 1); draw(); }, 450); } }, T('play', '播放'));
  [ra, rb, jj].forEach(function (c) { F.controls.appendChild(c.el); }); F.controls.appendChild(play);
  var svg = W.svg(760, 280); F.view.appendChild(svg);
  function draw() {
    var a = ra.get(), b = rb.get(), q = a * b, J = jj.get(), exA = 1 / (1 - q), exB = b * exA;
    svg.textContent = '';
    var terms = [], k; for (k = 0; k <= 12; k++) terms.push(k % 2 === 0 ? Math.pow(q, k / 2) : b * Math.pow(q, (k - 1) / 2));
    var sA = 0, sB = 0; for (k = 0; k <= J; k++) { if (k % 2 === 0) sA += terms[k]; else sB += terms[k]; }
    var X0 = 60, XW = 560, ymax = Math.max(exA, exB, 1) * 1.1, gy = function (v) { return 190 - v / ymax * 160; };
    svg.appendChild(W.s('rect', { x: X0, y: 30, width: XW, height: 160, class: 'wax' }));
    svg.appendChild(W.s('line', { x1: X0, x2: X0 + XW, y1: gy(exA), y2: gy(exA), class: 'wmark' }));
    svg.appendChild(W.text(X0 + XW + 6, gy(exA) + 4, 'y_A = ' + exA.toFixed(3), 'wt-m'));
    svg.appendChild(W.s('line', { x1: X0, x2: X0 + XW, y1: gy(exB), y2: gy(exB), class: 'wmark' }));
    svg.appendChild(W.text(X0 + XW + 6, gy(exB) + 4, 'y_B = ' + exB.toFixed(3), 'wt-m'));
    for (k = 0; k <= 12; k++) {
      var bx = X0 + 8 + k * 42, on = k <= J;
      svg.appendChild(W.s('rect', { x: bx, y: gy(terms[k]), width: 30, height: Math.max(0.5, 190 - gy(terms[k])), class: 'wf ' + (k % 2 === 0 ? 'wa' : 'wb'), 'fill-opacity': on ? 1 : .22 }));
      svg.appendChild(W.text(bx + 15, 206, k, 'wt-m', 'middle'));
      if (on && terms[k] > 0.02) svg.appendChild(W.text(bx + 15, gy(terms[k]) - 4, terms[k].toFixed(2), 'wt-m', 'middle'));
    }
    svg.appendChild(W.text(X0 + XW / 2, 224, T('crossings j of the face', '穿過面的次數 j'), 'wt-m', 'middle'));
    svg.appendChild(W.s('rect', { x: X0, y: 240, width: 10, height: 10, class: 'wf wa' })); svg.appendChild(W.text(X0 + 15, 249, T('a term of y_A (even j)', 'y_A 的一項(偶數 j)'), 'wt'));
    svg.appendChild(W.s('rect', { x: X0 + 220, y: 240, width: 10, height: 10, class: 'wf wb' })); svg.appendChild(W.text(X0 + 235, 249, T('a term of y_B (odd j)', 'y_B 的一項(奇數 j)'), 'wt'));
    var n1 = q > 0 ? Math.max(1, Math.ceil(Math.log(0.01) / Math.log(q))) : 1;
    F.read.textContent = T('After ' + J + ' crossings: y_A ≈ ' + sA.toFixed(3) + ', y_B ≈ ' + sB.toFixed(3) + '; the solution is y* = Σ_j (MH)^j s: y_A = 1/(1 - ρ_Aρ_B) = ' + exA.toFixed(3) + ', y_B = ρ_B y_A = ' + exB.toFixed(3) + '. Rounds needed to be within 1 %: about ' + n1 + ' round trips; they grow as 1/(1 - ρ_Aρ_B).', '穿過 ' + J + ' 次之後:y_A ≈ ' + sA.toFixed(3) + ',y_B ≈ ' + sB.toFixed(3) + ';解是 y* = Σ_j (MH)^j s:y_A = 1/(1 - ρ_Aρ_B) = ' + exA.toFixed(3) + ',y_B = ρ_B y_A = ' + exB.toFixed(3) + '。誤差進到 1 % 以內需要約 ' + n1 + ' 個來回,它隨 1/(1 - ρ_Aρ_B) 增加。');
  }
  draw();
});
