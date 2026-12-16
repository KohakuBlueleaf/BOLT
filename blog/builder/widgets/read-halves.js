/* Hold the stored mean fixed as the light and its observation change independently. */
BOLT_W.define('read-halves', function (root, W) {
  var T = W.T, F = W.frame(root, T('One bin, two halves', '同一個面格的左右兩半'));
  function fixed(x) { return x.toFixed(2); }
  var light = W.slider(T('Left radiance a', '左半亮度 a'), 0, 1, 0.01, 1, fixed, draw);
  var weight = W.slider(T('Left weight q', '左半權重 q'), 0, 1, 0.01, 0.75, fixed, draw);
  F.controls.append(light.el, weight.el);
  var svg = W.svg(320, 120);
  svg.style.minWidth = '0'; svg.style.maxWidth = '520px'; svg.style.margin = 'auto';
  F.view.appendChild(svg);
  function tile(x, width, v, label) {
    var grey = Math.round(255 * v);
    svg.append(W.s('rect', {x:x, y:6, width:width, height:56, stroke:'var(--mute)', fill:'rgb('+[grey,grey,grey].join(',')+')'}),
      W.text(x + width/2, 79, label + fixed(v), 'wt-b', 'middle'));
  }
  function draw() {
    var a = light.get(), q = weight.get(), y = q*a + (1-q)*(1-a);
    svg.textContent = '';
    tile(1, 78, a, 'a = '); tile(79, 78, 1-a, 'b = ');
    tile(219, 100, y, T('Pixel ', '像素 '));
    svg.append(W.text(188, 38, '→', 'wt-b', 'middle'));
    [q,1-q].forEach(function (v,i) {
      var x = 1 + i*78;
      svg.append(W.s('rect', {x:x, y:90, width:76*v, height:5, class:'wf wa'}),
        W.text(x+38,111,T('Weight ', '權重 ')+fixed(v),'wt-m','middle'));
    });
    F.read.textContent = T('Stored mean: 0.50. Pixel minus mean: ', '保留的平均值：0.50。像素讀值減去平均值：') + fixed(y-0.5);
  }
  draw();
});
