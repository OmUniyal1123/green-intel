/* ===================================================================
   GREEN Intel — shared front-end behaviour.
   Loaded by every page through templates/_layout.html.
   =================================================================== */
'use strict';

const GI = (function () {

  /* ---------------- tiny helpers ---------------- */

  const $ = (id) => document.getElementById(id);

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const fmt = (n, d = 2) =>
    (n === null || n === undefined || isNaN(n)) ? '—' : Number(n).toFixed(d);

  /**
   * Format a probability for a human.
   *
   * Isotonic calibration makes a value of 1.0 statistically honest, but
   * printing a literal "100%" promises a certainty no soil model can offer.
   * Cap both ends of the DISPLAY; the API keeps returning the true number.
   */
  function fmtConf(pct) {
    if (pct === null || pct === undefined || isNaN(pct)) return 'N/A';
    if (pct >= 99.5) return '>99%';
    if (pct < 1) return '<1%';
    return Number(pct).toFixed(1) + '%';
  }

  /* ===================================================================
     Icons — inline SVG, never emoji.

     Emoji render differently on every platform, cannot inherit `color`,
     and are announced as prose by screen readers ("seedling") in the
     middle of a label. These are Lucide geometries drawn with
     currentColor, so they theme automatically and stay decorative.
     =================================================================== */
  const ICON_PATHS = {
    // elements / measurements
    thermometer: '<path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0z"/>',
    droplet: '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5S5 13 5 15a7 7 0 0 0 7 7z"/>',
    rain: '<path d="M20 16.2A4.5 4.5 0 0 0 17.5 8h-1.8A7 7 0 1 0 4 14.9"/><path d="M8 19v2"/><path d="M12 19v3"/><path d="M16 19v2"/>',
    flask: '<path d="M9 3h6"/><path d="M10 3v6.5L4.5 19A2 2 0 0 0 6.2 22h11.6a2 2 0 0 0 1.7-3L14 9.5V3"/>',
    atom: '<circle cx="12" cy="12" r="1.6"/><path d="M20.2 20.2c1.9-1.9-.6-7-5.5-11.9S4.7 1 2.8 2.8s.6 7 5.5 11.9 10 6.4 11.9 4.5z"/><path d="M3.8 20.2c-1.9-1.9.6-7 5.5-11.9S19.3 1 21.2 2.8s-.6 7-5.5 11.9-10 6.4-11.9 4.5z"/>',
    beaker: '<path d="M4.5 3h15"/><path d="M6 3v16a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2V3"/><path d="M6 14h12"/>',
    scale: '<path d="M12 3v18"/><path d="M5 7h14"/><path d="m5 7-3 7h6z"/><path d="m19 7-3 7h6z"/>',
    // crops / outcomes
    sprout: '<path d="M7 20h10"/><path d="M12 20c0-6 2-8 6-9-1 5-3 7-6 9z"/><path d="M12 20c0-4-1.5-6-5-7 .8 4 2.3 5.8 5 7z"/>',
    wheat: '<path d="M12 22V9"/><path d="M12 9c0-2 1.5-3.5 3.5-3.5S19 7 19 9s-1.5 3.5-3.5 3.5"/><path d="M12 9c0-2-1.5-3.5-3.5-3.5S5 7 5 9s1.5 3.5 3.5 3.5"/><path d="M12 15c0-2 1.5-3.5 3.5-3.5"/><path d="M12 15c0-2-1.5-3.5-3.5-3.5"/>',
    // status
    check: '<path d="m20 6-11 11-5-5"/>',
    alert: '<path d="M12 9v4"/><path d="M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    // navigation / objects
    chart: '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="m7 15 4-4 3 3 5-6"/>',
    microscope: '<path d="M6 18h8"/><path d="M3 22h18"/><path d="M14 22a7 7 0 1 0 0-14h-1"/><path d="M9 14h2"/><path d="M8 6h4"/><path d="M13 6V4a2 2 0 0 0-2-2h-1a2 2 0 0 0-2 2v12"/>',
    file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
    rupee: '<path d="M6 3h12"/><path d="M6 8h12"/><path d="M6 13h4a5 5 0 0 0 0-10"/><path d="m6 13 8 8"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.9 4.9 1.4 1.4"/><path d="m17.7 17.7 1.4 1.4"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.3 17.7-1.4 1.4"/><path d="m19.1 4.9-1.4 1.4"/>',
    moon: '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9z"/>',
    // lightbox controls
    close: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
    chevronLeft: '<path d="m15 18-6-6 6-6"/>',
    chevronRight: '<path d="m9 18 6-6-6-6"/>',
    external: '<path d="M15 3h6v6"/><path d="M10 14 21 3"/><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>',
    expand: '<path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/>'
  };

  /**
   * Build an inline SVG icon.
   * Decorative by default; pass a label to expose it to assistive tech.
   */
  function icon(name, { size = '', label = '' } = {}) {
    const path = ICON_PATHS[name] || ICON_PATHS.sprout;
    const cls = 'icon' + (size === 'lg' ? ' icon-lg' : '');
    const a11y = label
      ? `role="img" aria-label="${esc(label)}"`
      : 'aria-hidden="true" focusable="false"';
    return `<svg class="${cls}" viewBox="0 0 24 24" ${a11y}>${path}</svg>`;
  }

  function toast(msg) {
    let el = $('gi-toast');
    if (!el) {
      el = document.createElement('div');
      el.id = 'gi-toast';
      el.className = 'toast';
      el.setAttribute('role', 'status');
      el.innerHTML = '<span id="gi-toast-msg"></span>';
      document.body.appendChild(el);
    }
    $('gi-toast-msg').textContent = msg;
    el.classList.add('show');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove('show'), 6000);
  }

  /* ===================================================================
     Theme.

     Light is the default and is never inferred from the OS: the palette
     is designed for paper, and dark is an explicit opt-in that we only
     honour once the reader has asked for it. The choice persists in
     localStorage, which can throw in a private window, so every access
     is guarded.
     =================================================================== */
  const THEME_KEY = 'gi-theme';

  function readStoredTheme() {
    try { return localStorage.getItem(THEME_KEY); } catch (_) { return null; }
  }

  function applyTheme(theme) {
    const dark = theme === 'dark';
    document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
    const btn = $('theme-toggle');
    if (btn) {
      btn.innerHTML = icon(dark ? 'sun' : 'moon');
      btn.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
      btn.setAttribute('aria-pressed', String(dark));
      btn.title = dark ? 'Light theme' : 'Dark theme';
    }
  }

  function toggleTheme() {
    const next = document.documentElement.getAttribute('data-theme') === 'dark'
      ? 'light' : 'dark';
    try { localStorage.setItem(THEME_KEY, next); } catch (_) { /* private mode */ }
    applyTheme(next);
  }

  /* ===================================================================
     Pointer-driven 3D tilt.

     Deliberately shallow — 4 degrees, not 20. The effect should register
     as the card having thickness, not as the page moving. Skipped on
     coarse pointers (a tilt that can never fire is dead weight) and under
     prefers-reduced-motion.
     =================================================================== */
  const MAX_TILT = 4;

  function attachTilt(root) {
    if (!window.matchMedia('(pointer: fine)').matches) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    (root || document).querySelectorAll('.tilt').forEach((card) => {
      if (card.dataset.tilt === 'on') return;
      card.dataset.tilt = 'on';
      let frame = null;

      card.addEventListener('mousemove', (e) => {
        if (frame) return;                     // one update per frame, no more
        frame = requestAnimationFrame(() => {
          frame = null;
          const b = card.getBoundingClientRect();
          const px = (e.clientX - b.left) / b.width;
          const py = (e.clientY - b.top) / b.height;
          const rx = (0.5 - py) * 2 * MAX_TILT;   // pointer up   -> top tips back
          const ry = (px - 0.5) * 2 * MAX_TILT;   // pointer right-> right edge back
          card.style.transform =
            'perspective(1000px) rotateX(' + rx.toFixed(2) + 'deg) rotateY(' +
            ry.toFixed(2) + 'deg) translateZ(5px)';
          card.style.setProperty('--mx', (px * 100).toFixed(1) + '%');
          card.style.setProperty('--my', (py * 100).toFixed(1) + '%');
        });
      });

      card.addEventListener('mouseleave', () => {
        if (frame) { cancelAnimationFrame(frame); frame = null; }
        card.style.transform = 'perspective(1000px) rotateX(0deg) rotateY(0deg) translateZ(0)';
      });
    });
  }

  /* ===================================================================
     Shared metrics loader.

     Every page that shows a number reads the same artifacts/metrics.json,
     so it is fetched once per page load and handed to subscribers. Three
     states are reachable in practice and all three are handled: success,
     "not generated yet" (a fresh clone before train.py has run), and a
     network failure. The last two are recoverable, so they offer a retry
     instead of leaving a dead panel on the page.
     =================================================================== */

  let _metrics = null;
  let _pending = null;

  async function loadMetrics(url, { force = false } = {}) {
    if (_metrics && !force) return _metrics;
    if (_pending && !force) return _pending;

    _pending = (async () => {
      const res = await fetch(url + '?t=' + Date.now(), { cache: 'no-store' });
      if (res.status === 404) {
        const err = new Error('artifacts/metrics.json has not been generated yet');
        err.code = 'NOT_GENERATED';
        throw err;
      }
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const data = await res.json();
      if (!data || !Array.isArray(data.models) || !data.models.length) {
        throw new Error('metrics.json contains no models');
      }
      _metrics = data;
      return data;
    })();

    try {
      return await _pending;
    } finally {
      _pending = null;
    }
  }

  /** Render a standard empty/error state with a working Retry button. */
  function renderMetricsError(container, err, retryFn) {
    const notGenerated = err && err.code === 'NOT_GENERATED';
    container.innerHTML =
      '<div class="state">' +
      '<b>' + (notGenerated ? 'No benchmark results yet' : 'Could not load the benchmark') + '</b>' +
      (notGenerated
        ? 'Run <code>python train.py</code> (or restart with <code>python app.py --train</code>), then retry.'
        : esc(err.message) + '. The app may still be starting up.') +
      '<div style="margin-top:16px"><button type="button" class="btn-ghost" data-retry>' +
      icon('chart') + 'Retry</button></div>' +
      '</div>';
    const btn = container.querySelector('[data-retry]');
    if (btn && retryFn) btn.addEventListener('click', retryFn);
  }

  /* ===================================================================
     Reveal on scroll.

     Elements start VISIBLE in the markup and are only hidden once this
     function confirms it can animate them. A reveal library that ships
     opacity:0 in CSS leaves content permanently invisible if its script
     fails; this cannot.
     =================================================================== */
  function attachReveal(root) {
    const targets = Array.from((root || document).querySelectorAll('[data-reveal]'));
    if (!targets.length) return;

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches ||
      !('IntersectionObserver' in window)) {
      targets.forEach(el => el.classList.add('reveal-in'));
      return;
    }

    targets.forEach(el => el.classList.add('reveal-armed'));

    const io = new IntersectionObserver((entries, obs) => {
      entries.forEach(entry => {
        if (!entry.isIntersecting) return;
        const el = entry.target;
        // Stagger within a row, wrapped so a long grid does not crawl.
        const delay = (parseInt(el.dataset.revealIndex || '0', 10) % 6) * 55;
        setTimeout(() => {
          el.classList.remove('reveal-armed');
          el.classList.add('reveal-in');
        }, delay);
        obs.unobserve(el);
      });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.05 });

    targets.forEach(el => io.observe(el));
  }

  /* ===================================================================
     Lightbox.

     Binds to any [data-zoom] figure: click, Enter/Space, arrow keys and
     Escape. Restores focus to the trigger on close and locks body scroll
     while open.
     =================================================================== */
  const LB = { items: [], index: 0, opener: null, el: null };

  function buildLightbox() {
    if (LB.el) return LB.el;
    const el = document.createElement('div');
    el.className = 'lightbox';
    el.setAttribute('role', 'dialog');
    el.setAttribute('aria-modal', 'true');
    el.setAttribute('aria-label', 'Image viewer');
    el.innerHTML = [
      '<button type="button" class="lb-btn lightbox-nav prev" aria-label="Previous image">',
      icon('chevronLeft'), '</button>',
      '<div class="lightbox-stage">',
      '<button type="button" class="lb-btn lightbox-close" aria-label="Close viewer">',
      icon('close'), '</button>',
      '<img id="gi-lb-img" alt="">',
      '<div class="lightbox-bar">',
      '<span class="count" id="gi-lb-count"></span>',
      '<span class="title" id="gi-lb-title"></span>',
      '<span class="cap" id="gi-lb-cap"></span>',
      '<a class="lb-btn" id="gi-lb-open" target="_blank" rel="noopener" ',
      'aria-label="Open image in a new tab" title="Open full size">',
      icon('external'), '</a>',
      '</div></div>',
      '<button type="button" class="lb-btn lightbox-nav next" aria-label="Next image">',
      icon('chevronRight'), '</button>'
    ].join('');
    document.body.appendChild(el);

    el.querySelector('.lightbox-close').addEventListener('click', closeLightbox);
    el.querySelector('.prev').addEventListener('click', (e) => { e.stopPropagation(); step(-1); });
    el.querySelector('.next').addEventListener('click', (e) => { e.stopPropagation(); step(1); });

    // Backdrop click dismisses; image click toggles 2x zoom.
    el.addEventListener('click', (e) => { if (e.target === el) closeLightbox(); });
    const img = el.querySelector('#gi-lb-img');
    img.addEventListener('click', (e) => {
      e.stopPropagation();
      img.classList.toggle('zoomed');
    });

    LB.el = el;
    return el;
  }

  function showIndex(i) {
    if (!LB.items.length) return;
    LB.index = (i + LB.items.length) % LB.items.length;
    const item = LB.items[LB.index];
    const img = $('gi-lb-img');
    img.classList.remove('zoomed');
    img.src = item.src;
    img.alt = item.title;
    $('gi-lb-title').textContent = item.title;
    $('gi-lb-cap').textContent = item.caption || '';
    $('gi-lb-count').textContent = (LB.index + 1) + ' / ' + LB.items.length;
    $('gi-lb-open').href = item.src;
    const many = LB.items.length > 1;
    LB.el.querySelector('.prev').style.display = many ? '' : 'none';
    LB.el.querySelector('.next').style.display = many ? '' : 'none';
  }

  function step(delta) { showIndex(LB.index + delta); }

  function openLightbox(items, index, opener) {
    buildLightbox();
    LB.items = items;
    LB.opener = opener || null;
    showIndex(index);
    LB.el.classList.add('open');
    document.body.style.overflow = 'hidden';
    LB.el.querySelector('.lightbox-close').focus();
  }

  function closeLightbox() {
    if (!LB.el) return;
    LB.el.classList.remove('open');
    document.body.style.overflow = '';
    const img = $('gi-lb-img');
    if (img) img.classList.remove('zoomed');
    if (LB.opener && typeof LB.opener.focus === 'function') LB.opener.focus();
    LB.opener = null;
  }

  document.addEventListener('keydown', (e) => {
    if (!LB.el || !LB.el.classList.contains('open')) return;
    if (e.key === 'Escape') { e.preventDefault(); closeLightbox(); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); step(1); }
  });

  /**
   * Make every [data-zoom] figure open the lightbox. The gallery is
   * server-rendered, so this only adds behaviour -- the images are on
   * screen before any of it runs.
   */
  function attachZoom(root) {
    const figures = Array.from((root || document).querySelectorAll('[data-zoom]'));
    if (!figures.length) return;

    function collect() {
      // Rebuilt on each open so a filtered gallery pages through what is
      // actually visible rather than the whole set.
      return figures
        .filter(f => f.offsetParent !== null)
        .map(f => ({
          el: f,
          src: f.querySelector('img') ? f.querySelector('img').src : '',
          title: f.dataset.title || '',
          caption: f.dataset.caption || ''
        }));
    }

    figures.forEach((fig) => {
      if (fig.dataset.zoomBound === '1') return;
      fig.dataset.zoomBound = '1';
      fig.setAttribute('tabindex', '0');
      fig.setAttribute('role', 'button');
      fig.setAttribute('aria-label', 'Enlarge: ' + (fig.dataset.title || 'figure'));

      const open = () => {
        const items = collect();
        const idx = Math.max(0, items.findIndex(it => it.el === fig));
        openLightbox(items, idx, fig);
      };

      fig.addEventListener('click', open);
      fig.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); }
      });
    });
  }

  /* ---------------- nav status pip ---------------- */

  async function pollHealth(readyUrl) {
    const dot = $('nav-dot');
    const label = $('nav-status-label');
    if (!dot) return;
    try {
      const res = await fetch(readyUrl, { cache: 'no-store' });
      const body = await res.json();
      if (body.model_loaded) {
        dot.className = 'dot ok';
        if (label) label.textContent = body.degraded ? 'degraded model' : 'model ready';
      } else {
        dot.className = 'dot bad';
        if (label) label.textContent = 'no model';
      }
    } catch (_) {
      dot.className = 'dot warn';
      if (label) label.textContent = 'offline';
    }
  }

  /* ---------------- boot ---------------- */

  // Apply the stored theme before first paint where possible; _layout.html
  // also runs a tiny inline script so there is no flash of the wrong theme.
  applyTheme(readStoredTheme() === 'dark' ? 'dark' : 'light');

  document.addEventListener('DOMContentLoaded', () => {
    applyTheme(readStoredTheme() === 'dark' ? 'dark' : 'light');
    const btn = $('theme-toggle');
    if (btn) btn.addEventListener('click', toggleTheme);
    attachTilt();
    attachReveal();
    attachZoom();
    const cfg = window.GI_CONFIG || {};
    if (cfg.readyUrl) pollHealth(cfg.readyUrl);
  });

  return {
    $, esc, fmt, fmtConf, icon, toast, attachTilt, attachReveal, attachZoom,
    openLightbox, closeLightbox, loadMetrics, renderMetricsError, toggleTheme
  };
})();
