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

  function toast(msg) {
    let el = $('gi-toast');
    if (!el) {
      el = document.createElement('div');
      el.id = 'gi-toast';
      el.className = 'toast';
      el.innerHTML = '<span id="gi-toast-msg"></span>';
      document.body.appendChild(el);
    }
    $('gi-toast-msg').textContent = msg;
    el.classList.add('show');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove('show'), 6000);
  }

  /* ===================================================================
     Pointer-driven 3D tilt.

     Deliberately shallow — 5 degrees, not 20. The effect should register as
     the card having thickness, not as the page moving. Skipped entirely on
     coarse pointers (a tilt that can never fire is dead weight) and under
     prefers-reduced-motion.
     =================================================================== */
  const MAX_TILT = 5;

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
            ry.toFixed(2) + 'deg) translateZ(6px)';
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
      '<div style="margin-top:16px"><button type="button" class="btn-ghost" data-retry>Retry</button></div>' +
      '</div>';
    const btn = container.querySelector('[data-retry]');
    if (btn && retryFn) btn.addEventListener('click', retryFn);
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

  document.addEventListener('DOMContentLoaded', () => {
    attachTilt();
    const cfg = window.GI_CONFIG || {};
    if (cfg.readyUrl) pollHealth(cfg.readyUrl);
  });

  return { $, esc, fmt, fmtConf, toast, attachTilt, loadMetrics, renderMetricsError };
})();
