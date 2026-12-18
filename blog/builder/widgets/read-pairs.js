/* The two PNGs share a camera, display transform and pixel lattice. */
BOLT_W.define('read-pairs', function (root, W) {
  var T = W.T, frames = JSON.parse(root.dataset.frames);
  var scenes = [
    ['enclosure', T('Ball in a box', '箱中的球'), 1.15],
    ['blog_spheres', T('Four spheres', '四顆球'), 2.5],
    ['workshop', T('Workshop', '工作室'), 1.5],
    ['arcade', T('Arcade', '拱廊'), 1.01],
    ['reading_room', T('Reading room', '閱讀室'), 4.5]
  ];
  var names = {ray:'Ray', field:'Field', hybrid:'Hybrid', flight:T('Flight (default)', 'Flight（預設）'), flight16:'Flight, g = 4, reps = 4', pt1:'PT 1 spp', pt4:'PT 4 spp', reference:T('PT reference', 'PT 參考')};
  var F = W.frame(root, T('Move the divider to compare the same pixels', '移動分界線，比較同一位置的光'));
  var scene = scenes[0];
  var tabs = W.choice(scenes, scene[0], function (id) {
    scene = scenes.find(function (s) { return s[0] === id; });
    draw();
  });
  tabs.style.gridColumn = '1 / -1';
  F.controls.appendChild(tabs);
  var pane = W.h('div', {style:'position:relative;aspect-ratio:16/9;touch-action:pan-y;cursor:ew-resize'});
  function side(label, method) {
    var select = W.h('select', {class:'wbtn', style:'background:var(--card);min-width:0'});
    Object.keys(names).filter(function (key) { return frames[scene[0]][key]; }).forEach(function (key) { select.appendChild(W.h('option', {value:key}, names[key])); });
    select.value = method;
    select.addEventListener('change', draw);
    var link = W.h('a', {target:'_blank', rel:'noopener'}, T('PNG ↗', '原圖 ↗'));
    F.controls.appendChild(W.h('div', {class:'wch'}, W.h('label', {}, label+' ', select), link));
    var img = W.h('img', {width:960, height:540, draggable:'false', loading:'lazy', style:'position:absolute;inset:0;width:100%;height:100%;pointer-events:none'});
    pane.appendChild(img);
    return function () {
      var url = frames[scene[0]][select.value];
      img.alt = scene[1] + ' · ' + names[select.value];
      link.setAttribute('aria-label', img.alt + ' PNG');
      link.href = url;
      if (img.getAttribute('src') !== url) img.src = url;
    };
  }
  var left = side(T('Left', '左'), 'ray'), right = side(T('Right', '右'), 'flight');
  var overlay = pane.lastChild;
  var line = W.h('div', {style:'position:absolute;top:0;bottom:0;width:2px;transform:translateX(-1px);background:white;box-shadow:0 0 3px #111;pointer-events:none'});
  pane.appendChild(line);
  var split = W.slider(T('Divider', '分界線'), 0, 100, 1, 50, function (v) { return v+'%'; }, move);
  F.view.append(pane, split.el);
  function move(v) {
    overlay.style.clipPath = 'inset(0 0 0 '+v+'%)';
    line.style.left = v+'%';
    line.hidden = v === 0 || v === 100;
  }
  function drag(ev) {
    var box = pane.getBoundingClientRect();
    split.set(W.clamp(Math.round((ev.clientX - box.left) / box.width * 100), 0, 100));
    move(split.get());
  }
  pane.addEventListener('pointerdown', function (ev) { pane.setPointerCapture(ev.pointerId); drag(ev); });
  pane.addEventListener('pointermove', function (ev) { if (pane.hasPointerCapture(ev.pointerId)) drag(ev); });
  function draw() {
    left(); right();
    F.read.textContent = scene[1] + ' · 960 × 540 · ' + T('PT reference: 1920 × 1080 at 4096 spp, halved', 'PT 參考：1920 × 1080、4096 spp，縮小一半') + ' · ' +
      T('display gain ', '顯示增益 ') + scene[2] + ' · γ 2.2';
  }
  move(split.get()); draw();
});
