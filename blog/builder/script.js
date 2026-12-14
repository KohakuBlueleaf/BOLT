(function () {
  var back = document.querySelector('.back'), saved = null, hold = 0;
  ['wheel', 'touchstart', 'keydown', 'mousedown'].forEach(function (n) { window.addEventListener(n, function () { hold++; }, { passive: true }); });
  function keep(el, offset) { var mine = hold; [250, 700, 1500, 3000].forEach(function (ms) { setTimeout(function () { if (hold === mine) window.scrollTo(0, window.scrollY + el.getBoundingClientRect().top - offset); }, ms); }); }
  function flash(el) { el.classList.remove('hl'); void el.offsetWidth; el.classList.add('hl'); setTimeout(function () { el.classList.remove('hl'); }, 3700); }
  function go(id, remember) {
    var el = document.getElementById(id);
    if (!el) return false;
    if (remember && back) { saved = window.scrollY; back.hidden = false; }
    var smooth = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    el.scrollIntoView({ behavior: smooth ? 'smooth' : 'auto', block: 'start' });
    flash(el);
    setTimeout(function () { keep(el, 24); }, smooth ? 600 : 0);
    try { history.replaceState(null, '', '#' + el.id); } catch (e) {}
    return true;
  }
  document.addEventListener('click', function (event) {
    var a = event.target.closest ? event.target.closest('a[href^="#"]') : null;
    if (!a) return;
    if (go(a.getAttribute('href').slice(1), a.classList.contains('ref') || a.classList.contains('figref') || a.classList.contains('tabref') || !!a.closest('.cite'))) event.preventDefault();
  });
  if (back) back.addEventListener('click', function () { if (saved !== null) window.scrollTo({ top: saved, behavior: 'smooth' }); back.hidden = true; saved = null; });

  // the contents list: open on a wide screen, folded on a phone
  var toc = document.querySelector('.side .toc, details.toc');
  if (toc && toc.tagName === 'DETAILS' && toc.closest('.side')) {
    var mq = window.matchMedia('(min-width: 1001px)');
    var set = function () { toc.open = mq.matches; };
    set(); if (mq.addEventListener) mq.addEventListener('change', set);
  }
  // the entry of the contents list that is on screen
  var links = document.querySelectorAll('.side .toc li a');
  if (links.length && 'IntersectionObserver' in window) {
    var byId = {}; links.forEach(function (a) { byId[a.getAttribute('href').slice(1)] = a.parentElement; });
    var seen = {}, io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { seen[e.target.id] = e.isIntersecting ? e.boundingClientRect.top : null; });
      var best = null; Object.keys(seen).forEach(function (k) { if (seen[k] !== null && (best === null || seen[k] < seen[best])) best = k; });
      if (best) { Object.keys(byId).forEach(function (k) { byId[k].classList.toggle('on', k === best); }); }
    }, { rootMargin: '0px 0px -65% 0px' });
    Object.keys(byId).forEach(function (k) { var t = document.getElementById(k); if (t) io.observe(t); });
  }
  // a figure wider than its frame: say so
  function frames() { document.querySelectorAll('.frame').forEach(function (f) { f.classList.toggle('scrolls', f.scrollWidth > f.clientWidth + 2); }); }
  frames(); window.addEventListener('resize', frames); window.addEventListener('load', frames);

  // the showcase (tabs, strip of thumbnails, previous / next, zoom on a click, save buttons)
  document.querySelectorAll('[data-show]').forEach(function (s) {
    var tabs = s.querySelectorAll('.tab'), panes = s.querySelectorAll('.pane');
    function quiet(el) { el.querySelectorAll('video').forEach(function (v) { v.pause(); }); }
    function pane(k) {
      tabs.forEach(function (t, i) { t.classList.toggle('on', i === k); t.setAttribute('aria-pressed', i === k ? 'true' : 'false'); });
      panes.forEach(function (p, i) { p.classList.toggle('off', i !== k); if (i !== k) quiet(p); });
    }
    tabs.forEach(function (t, i) { t.addEventListener('click', function () { pane(i); }); });
    panes.forEach(function (p) {
      var slides = p.querySelectorAll('.slide'), thumbs = p.querySelectorAll('.thumb'), strip = p.querySelector('.strip');
      var what = p.querySelector('.what'), count = p.querySelector('.count'), at = 0;
      function show(k) {
        at = (k + slides.length) % slides.length;
        slides.forEach(function (x, i) { x.classList.toggle('off', i !== at); if (i !== at) quiet(x); });
        thumbs.forEach(function (x, i) { x.classList.toggle('on', i === at); });
        what.textContent = slides[at].dataset.label; count.textContent = (at + 1) + ' / ' + slides.length;
        var t = thumbs[at]; if (t) strip.scrollLeft = t.offsetLeft - (strip.clientWidth - t.clientWidth) / 2;
      }
      thumbs.forEach(function (x, i) { x.addEventListener('click', function () { show(i); }); });
      slides.forEach(function (x) { x.querySelectorAll('img').forEach(function (im) { im.addEventListener('click', function () { x.classList.toggle('big'); }); }); });
      p.querySelector('.prev').addEventListener('click', function () { show(at - 1); });
      p.querySelector('.next').addEventListener('click', function () { show(at + 1); });
    });
  });
  (async function () {
    var d = null;
    try { d = window.claude && window.claude.use ? await window.claude.use('downloads') : null; } catch (e) {}
    if (!d) return;
    document.querySelectorAll('button.save').forEach(function (b) {
      b.hidden = false;
      b.addEventListener('click', async function () {
        var label = b.textContent; b.disabled = true;
        try { var r = await fetch(b.dataset.file); if (!r.ok) throw new Error('fetch'); await d.save({ filename: b.dataset.name, data: await r.blob() }); b.textContent = b.dataset.ok; }
        catch (e) { b.textContent = b.dataset.fail; }
        setTimeout(function () { b.textContent = label; b.disabled = false; }, 2500);
      });
    });
  })();
  var hash = location.hash.slice(1);
  if (hash) setTimeout(function () { go(hash, false); }, 60);
})();
if (window.BOLT_W) { if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', BOLT_W.start); else BOLT_W.start(); }
