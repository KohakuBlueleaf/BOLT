/* The widget runtime: BOLT_W.define(name, function (root, W) {...}) registers an interactive piece; the page script starts every
   a div of class widget with data-widget="name" once the page is loaded. Self-contained: DOM and inline SVG only, colours from the page's own
   CSS variables (so the light and the dark theme work), labels from W.T(en, zh), layout from the widget's own width. */
(function () {
  var NS = 'http://www.w3.org/2000/svg';
  var W = window.BOLT_W = { reg: {} };
  W.define = function (name, fn) { W.reg[name] = fn; };
  var holder = document.querySelector('[data-lang]');
  W.lang = holder ? holder.getAttribute('data-lang') : 'en';
  W.T = function (en, zh) { return W.lang === 'zh' ? zh : en; };
  /* h('div', {class: 'x', onclick: f}, child, 'text', ...) */
  W.h = function (tag, attrs) {
    var e = document.createElement(tag), i, k;
    for (k in (attrs || {})) { if (k.slice(0, 2) === 'on') e.addEventListener(k.slice(2), attrs[k]); else if (attrs[k] !== null && attrs[k] !== undefined) e.setAttribute(k, attrs[k]); }
    for (i = 2; i < arguments.length; i++) W.add(e, arguments[i]);
    return e;
  };
  W.s = function (tag, attrs) {
    var e = document.createElementNS(NS, tag), i, k;
    for (k in (attrs || {})) { if (attrs[k] !== null && attrs[k] !== undefined) e.setAttribute(k, attrs[k]); }
    for (i = 2; i < arguments.length; i++) W.add(e, arguments[i]);
    return e;
  };
  W.add = function (e, c) {
    if (c === null || c === undefined || c === false) return;
    if (Array.isArray(c)) { c.forEach(function (x) { W.add(e, x); }); return; }
    e.appendChild(typeof c === 'object' ? c : document.createTextNode(String(c)));
  };
  /* a text in an SVG; cls is one of the classes of theme.css (wt, wt-m, wt-b) */
  W.text = function (x, y, str, cls, anchor) { var t = W.s('text', { x: x, y: y, class: 'wt ' + (cls || ''), 'text-anchor': anchor || 'start' }); t.textContent = str; return t; };
  /* a labelled range control: returns {el, get, set}; fmt turns the value into the text shown beside the label */
  W.slider = function (label, min, max, step, value, fmt, onchange) {
    var out = W.h('output', { class: 'wv' });
    var input = W.h('input', { type: 'range', min: min, max: max, step: step, value: value, 'aria-label': label });
    function upd() { out.textContent = fmt ? fmt(+input.value) : input.value; }
    input.addEventListener('input', function () { upd(); onchange(+input.value); });
    upd();
    return { el: W.h('label', { class: 'wc' }, W.h('span', { class: 'wl' }, label), input, out), get: function () { return +input.value; }, set: function (v) { input.value = v; upd(); } };
  };
  /* a row of buttons, one on: items = [[value, label], ...] */
  W.choice = function (items, value, onchange) {
    var box = W.h('div', { class: 'wch', role: 'group' }), bs = [];
    items.forEach(function (it) {
      var b = W.h('button', { type: 'button', class: 'wbtn', 'aria-pressed': it[0] === value ? 'true' : 'false', onclick: function () {
        bs.forEach(function (x, j) { x.setAttribute('aria-pressed', items[j][0] === it[0] ? 'true' : 'false'); }); onchange(it[0]); } }, it[1]);
      bs.push(b); box.appendChild(b);
    });
    return box;
  };
  /* a labelled check box */
  W.check = function (label, checked, onchange) {
    var input = W.h('input', { type: 'checkbox' }); input.checked = !!checked;
    input.addEventListener('change', function () { onchange(input.checked); });
    return { el: W.h('label', { class: 'wc wcheck' }, input, W.h('span', { class: 'wl' }, label)), get: function () { return input.checked; } };
  };
  /* drag in an svg: fn(x, y) in the svg's own coordinates, on press and while moving (mouse, touch, pen) */
  W.drag = function (svg, fn) {
    function pos(ev) { var r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal; return [(ev.clientX - r.left) / r.width * vb.width, (ev.clientY - r.top) / r.height * vb.height]; }
    var on = false;
    svg.style.touchAction = 'pan-y'; svg.style.cursor = 'ew-resize';
    svg.addEventListener('pointerdown', function (ev) { on = true; try { svg.setPointerCapture(ev.pointerId); } catch (e) {} var p = pos(ev); fn(p[0], p[1]); });
    svg.addEventListener('pointermove', function (ev) { if (!on) return; var p = pos(ev); fn(p[0], p[1]); });
    ['pointerup', 'pointercancel'].forEach(function (n) { svg.addEventListener(n, function () { on = false; }); });
  };
  /* a seeded generator (mulberry32) so that a drawn shift is reproducible */
  W.rng = function (seed) { var a = seed >>> 0; return function () { a += 0x6D2B79F5; var t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  W.clamp = function (v, a, b) { return Math.max(a, Math.min(b, v)); };
  /* numbers with thousands groups, and engineering-ish short forms */
  W.num = function (x, d) {
    var a = Math.abs(x);
    if (a >= 1e9) return (x / 1e9).toFixed(d === undefined ? 2 : d) + ' G';
    if (a >= 1e6) return (x / 1e6).toFixed(d === undefined ? 2 : d) + ' M';
    if (a >= 1e3) return (x / 1e3).toFixed(d === undefined ? 1 : d) + ' k';
    return x.toFixed(d === undefined ? 1 : d).replace(/\.0+$/, '');
  };
  /* the standard frame of a widget: a caption line, the controls, the drawing, a reading line. Returns {controls, view, read} */
  W.frame = function (root, title) {
    var controls = W.h('div', { class: 'wctl' }), view = W.h('div', { class: 'wview' }), read = W.h('p', { class: 'wread', 'aria-live': 'polite' });
    root.textContent = '';
    root.appendChild(W.h('div', { class: 'wbox' }, W.h('div', { class: 'wtitle' }, title), controls, view, read));
    return { controls: controls, view: view, read: read };
  };
  W.svg = function (w, h) { return W.s('svg', { viewBox: '0 0 ' + w + ' ' + h, class: 'wsvg', role: 'img', preserveAspectRatio: 'xMidYMid meet' }); };
  W.start = function () {
    document.querySelectorAll('.widget[data-widget]').forEach(function (root) {
      var f = W.reg[root.getAttribute('data-widget')];
      if (f && !root.getAttribute('data-ready')) { try { f(root, W); root.setAttribute('data-ready', '1'); } catch (e) { if (window.console) console.error(e); } }
    });
  };
})();
