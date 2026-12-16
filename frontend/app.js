/**
 * ScarcityLab interactive frontend controller.
 * Uses violet-free Okabe-Ito colorblind-safe encodings paired with distinct
 * stroke patterns and geometric markers.
 */

const SERIES_STYLE = {
  real_only: { label: 'Real-only', color: '#141619', dash: '5 4', shape: 'square' },
  gaussian_copula: { label: 'Gaussian Copula', color: '#0072B2', dash: '', shape: 'circle' },
  ctgan: { label: 'CTGAN', color: '#E69F00', dash: '', shape: 'triangle' },
  tvae: { label: 'TVAE', color: '#009E73', dash: '', shape: 'diamond' },
};

const state = {
  utility: [],
  fidelity: [],
  privacy: [],
  summary: null,
};

function fmt(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return Number(val).toFixed(digits);
}

function markerSvg(shape, x, y, color) {
  if (shape === 'circle') {
    return `<circle cx="${x}" cy="${y}" r="4.5" fill="${color}" stroke="#FFFFFF" stroke-width="1.2"/>`;
  }
  if (shape === 'triangle') {
    return `<polygon points="${x},${y - 5} ${x + 5},${y + 4} ${x - 5},${y + 4}" fill="${color}" stroke="#FFFFFF" stroke-width="1"/>`;
  }
  if (shape === 'diamond') {
    return `<polygon points="${x},${y - 5.5} ${x + 5.5},${y} ${x},${y + 5.5} ${x - 5.5},${y}" fill="${color}" stroke="#FFFFFF" stroke-width="1"/>`;
  }
  return `<rect x="${x - 4}" y="${y - 4}" width="8" height="8" fill="${color}" stroke="#FFFFFF" stroke-width="1"/>`;
}

function renderScarcityChart(containerId, classifier, ratio, metric) {
  const el = document.getElementById(containerId);
  if (!el) return;

  const scarcities = [0.1, 0.25, 0.5, 0.75];
  const generators = ['real_only', 'gaussian_copula', 'ctgan', 'tvae'];

  const rows = state.utility.filter(
    (r) => r.classifier === classifier && (r.generator === 'real_only' || Number(r.synthetic_ratio) === Number(ratio))
  );
  if (!rows.length) {
    el.innerHTML = '<p class="t-small" style="color:var(--p-muted)">No utility records found.</p>';
    return;
  }

  const values = rows.map((r) => Number(r[metric])).filter((v) => !Number.isNaN(v));
  const minVal = Math.max(0, Math.floor((Math.min(...values) - 0.05) * 10) / 10);
  const maxVal = Math.min(1, Math.ceil((Math.max(...values) + 0.05) * 10) / 10);

  const W = 540, H = 280, padL = 48, padR = 24, padT = 18, padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const xPos = (idx) => padL + (idx / (scarcities.length - 1)) * plotW;
  const yPos = (val) => padT + (1 - (val - minVal) / (maxVal - minVal || 1)) * plotH;

  let svg = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${metric} across scarcity levels">`;

  // Horizontal grid lines
  for (let i = 0; i <= 4; i++) {
    const v = minVal + ((maxVal - minVal) * i) / 4;
    const y = yPos(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(20,22,25,0.10)" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#525B66">${v.toFixed(2)}</text>`;
  }

  // X-axis labels
  scarcities.forEach((s, idx) => {
    const x = xPos(idx);
    svg += `<text x="${x}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#525B66">${Math.round(s * 100)}%</text>`;
  });

  // Series lines + markers
  generators.forEach((gen) => {
    const style = SERIES_STYLE[gen];
    const pts = scarcities
      .map((s, idx) => {
        const match = rows.find((r) => r.generator === gen && Math.abs(Number(r.scarcity_level) - s) < 1e-4);
        return match ? { x: xPos(idx), y: yPos(Number(match[metric])), val: Number(match[metric]), s } : null;
      })
      .filter(Boolean);

    if (pts.length >= 2) {
      const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
      svg += `<path d="${d}" fill="none" stroke="${style.color}" stroke-width="2.3" ${style.dash ? `stroke-dasharray="${style.dash}"` : ''}/>`;
    }
    pts.forEach((p) => {
      svg += `<g><title>${style.label} (${Math.round(p.s * 100)}%): ${p.val.toFixed(4)}</title>${markerSvg(style.shape, p.x, p.y, style.color)}</g>`;
    });
  });

  svg += '</svg>';
  el.innerHTML = svg;
}

function renderRatioDeltaChart(classifier) {
  const el = document.getElementById('chart-ratio-delta');
  if (!el) return;

  const aug = state.utility.filter((r) => r.classifier === classifier && r.generator !== 'real_only');
  if (!aug.length) return;

  const ratios = [0.5, 1.0, 2.0];
  const gens = ['gaussian_copula', 'ctgan', 'tvae'];

  // Mean f1_delta across scarcity levels for each (ratio, generator)
  const bars = [];
  ratios.forEach((ratio) => {
    gens.forEach((gen) => {
      const sub = aug.filter((r) => Number(r.synthetic_ratio) === ratio && r.generator === gen);
      const meanDelta = sub.reduce((acc, r) => acc + Number(r.f1_delta || 0), 0) / (sub.length || 1);
      bars.push({ ratio, gen, meanDelta });
    });
  });

  const maxAbs = Math.max(0.05, ...bars.map((b) => Math.abs(b.meanDelta)));
  const W = 540, H = 280, padL = 52, padR = 20, padT = 20, padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const yZero = padT + plotH / 2;
  const yScale = (val) => yZero - (val / maxAbs) * (plotH / 2 - 8);

  let svg = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="F1 delta by synthetic ratio">`;
  svg += `<line x1="${padL}" y1="${yZero}" x2="${W - padR}" y2="${yZero}" stroke="#141619" stroke-width="1.2"/>`;
  svg += `<text x="${padL - 8}" y="${yZero + 4}" text-anchor="end" font-size="11" fill="#525B66">0.00</text>`;
  svg += `<text x="${padL - 8}" y="${padT + 8}" text-anchor="end" font-size="11" fill="#525B66">+${maxAbs.toFixed(2)}</text>`;
  svg += `<text x="${padL - 8}" y="${H - padB}" text-anchor="end" font-size="11" fill="#525B66">-${maxAbs.toFixed(2)}</text>`;

  const groupW = plotW / ratios.length;
  const barW = 32;
  ratios.forEach((ratio, gIdx) => {
    const gx = padL + gIdx * groupW + groupW / 2;
    svg += `<text x="${gx}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#525B66">${ratio.toFixed(1)}x</text>`;
    gens.forEach((gen, bIdx) => {
      const item = bars.find((b) => b.ratio === ratio && b.gen === gen);
      const val = item ? item.meanDelta : 0;
      const bx = gx + (bIdx - 1) * (barW + 6) - barW / 2;
      const yTop = val >= 0 ? yScale(val) : yZero;
      const h = Math.max(2, Math.abs(yScale(val) - yZero));
      const fill = val >= 0 ? '#009E73' : '#D55E00';
      svg += `<g><title>${SERIES_STYLE[gen].label} @ ${ratio}x: ${val >= 0 ? '+' : ''}${val.toFixed(4)}</title>`;
      svg += `<rect x="${bx}" y="${yTop}" width="${barW}" height="${h}" fill="${fill}"/>`;
      svg += `<text x="${bx + barW / 2}" y="${val >= 0 ? yTop - 4 : yTop + h + 11}" text-anchor="middle" font-size="10" fill="#525B66">${SERIES_STYLE[gen].label.split(' ')[0].slice(0, 4)}</text>`;
      svg += `</g>`;
    });
  });

  svg += '</svg>';
  el.innerHTML = svg;
}

function renderFidelityScatter() {
  const el = document.getElementById('chart-fidelity-scatter');
  if (!el || !state.fidelity.length || !state.utility.length) return;

  const points = [];
  state.utility
    .filter((u) => u.generator !== 'real_only')
    .forEach((u) => {
      const f = state.fidelity.find(
        (x) =>
          x.generator === u.generator &&
          Math.abs(Number(x.scarcity_level) - Number(u.scarcity_level)) < 1e-4 &&
          Number(x.synthetic_ratio) === Number(u.synthetic_ratio)
      );
      if (f) {
        points.push({
          ks: Number(f.mean_ks_stat),
          delta: Number(u.f1_delta),
          gen: u.generator,
          clf: u.classifier,
        });
      }
    });

  const W = 540, H = 260, padL = 50, padR = 20, padT = 18, padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxKs = Math.max(0.4, ...points.map((p) => p.ks));
  const maxAbsD = Math.max(0.12, ...points.map((p) => Math.abs(p.delta)));

  const xPos = (ks) => padL + (ks / maxKs) * plotW;
  const yPos = (d) => padT + (1 - (d + maxAbsD) / (2 * maxAbsD)) * plotH;
  const yZero = yPos(0);

  let svg = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Statistical fidelity vs F1 delta">`;
  svg += `<line x1="${padL}" y1="${yZero}" x2="${W - padR}" y2="${yZero}" stroke="#141619" stroke-dasharray="4 3" stroke-width="1"/>`;
  svg += `<text x="${padL - 8}" y="${yZero + 4}" text-anchor="end" font-size="11" fill="#525B66">0.00</text>`;
  svg += `<text x="${padL}" y="${H - 10}" font-size="11" fill="#525B66">0.00 KS</text>`;
  svg += `<text x="${W - padR}" y="${H - 10}" text-anchor="end" font-size="11" fill="#525B66">${maxKs.toFixed(2)} KS</text>`;

  points.forEach((p) => {
    const st = SERIES_STYLE[p.gen];
    svg += `<g><title>${st.label} (${p.clf}): KS=${p.ks.toFixed(3)}, F1 delta=${p.delta.toFixed(4)}</title>${markerSvg(st.shape, xPos(p.ks), yPos(p.delta), st.color)}</g>`;
  });
  svg += '</svg>';
  el.innerHTML = svg;
}

function renderHeroPreview() {
  const el = document.getElementById('hero-preview-chart');
  if (!el || !state.utility.length) return;
  renderScarcityChart('hero-preview-chart', 'random_forest', 1.0, 'f1');
}

function renderPrivacyTable() {
  const tbody = document.querySelector('#privacy-table tbody');
  if (!tbody || !state.summary) return;
  const fidMap = Object.fromEntries((state.summary.fidelity_by_generator || []).map((r) => [r.generator, r]));
  const privRows = state.summary.privacy_by_generator || [];

  tbody.innerHTML = privRows
    .map((p) => {
      const f = fidMap[p.generator] || {};
      return `<tr>
        <td><strong>${SERIES_STYLE[p.generator]?.label || p.generator}</strong></td>
        <td>${fmt(f.mean_ks_stat)}</td>
        <td>${fmt(f.corr_matrix_mae)}</td>
        <td>${fmt(p.invalid_record_rate)}</td>
        <td>${fmt(p.exact_real_match_rate)}</td>
        <td>${fmt(p.dcr_train_to_test_ratio)}</td>
      </tr>`;
    })
    .join('');
}

async function loadSyntheticPreview() {
  const gen = document.getElementById('preview-generator').value;
  const scarcity = document.getElementById('preview-scarcity').value;
  const ratio = document.getElementById('preview-ratio').value;
  const thead = document.querySelector('#synthetic-preview-table thead');
  const tbody = document.querySelector('#synthetic-preview-table tbody');

  const res = await fetch(`/api/synthetic/preview?generator=${gen}&scarcity_level=${scarcity}&synthetic_ratio=${ratio}&limit=8`);
  if (!res.ok) {
    thead.innerHTML = '';
    tbody.innerHTML = '<tr><td>Synthetic sample file not found for this configuration.</td></tr>';
    return;
  }
  const data = await res.json();
  const cols = data.columns.slice(0, 8);
  thead.innerHTML = `<tr>${cols.map((c) => `<th>${c}</th>`).join('')}</tr>`;
  tbody.innerHTML = data.rows
    .map((row) => `<tr>${cols.map((c) => `<td>${row[c] ?? '—'}</td>`).join('')}</tr>`)
    .join('');
}

function updateWorkbench() {
  const clf = document.getElementById('filter-classifier').value;
  const ratio = document.getElementById('filter-ratio').value;
  const metric = document.getElementById('filter-metric').value;
  document.getElementById('scarcity-chart-meta').textContent = `${clf.replace('_', ' ')} · ${ratio}x`;
  renderScarcityChart('chart-scarcity', clf, ratio, metric);
  renderRatioDeltaChart(clf);
}

function setupTabsAndRunner() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.setAttribute('aria-selected', 'false'));
      btn.setAttribute('aria-selected', 'true');
      document.getElementById('shap-figure-img').src = `/api/figures/${btn.dataset.fig}`;
    });
  });

  const form = document.getElementById('experiment-form');
  const statusEl = document.getElementById('runner-status');
  const submitBtn = document.getElementById('run-submit-btn');

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    submitBtn.disabled = true;
    statusEl.textContent = 'Starting experiment job...';

    const fd = new FormData(form);
    const payload = {
      dataset: fd.get('dataset'),
      generator: fd.get('generator'),
      classifier: fd.get('classifier'),
      scarcity_level: Number(fd.get('scarcity_level')),
      synthetic_ratio: Number(fd.get('synthetic_ratio')),
      epochs: Number(fd.get('epochs')),
    };

    const res = await fetch('/api/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const init = await res.json();
    if (!res.ok) {
      statusEl.textContent = `Error: ${init.error || 'Request failed'}`;
      submitBtn.disabled = false;
      return;
    }

    const poll = setInterval(async () => {
      const sRes = await fetch(`/api/experiments/status/${init.job_id}`);
      const job = await sRes.json();
      if (job.status === 'running') {
        statusEl.textContent = `Running ${payload.generator} on ${payload.dataset} (${Math.round(payload.scarcity_level * 100)}% scarcity)...`;
        return;
      }
      clearInterval(poll);
      submitBtn.disabled = false;
      if (job.status === 'failed') {
        statusEl.textContent = `Failed: ${job.error}`;
        return;
      }
      const d = job.augmented.f1_delta;
      const cls = d >= 0 ? 'delta-pos' : 'delta-neg';
      statusEl.innerHTML = `
        <strong>Completed</strong> (${job.n_real} real + ${job.n_synth} synthetic rows):
        Real-Only F1 = <strong>${fmt(job.baseline.f1)}</strong> ·
        Augmented F1 = <strong>${fmt(job.augmented.f1)}</strong> ·
        Delta = <span class="${cls}">${d >= 0 ? '+' : ''}${fmt(d)}</span> ·
        KS Stat = ${fmt(job.fidelity.mean_ks_stat)} ·
        DCR Ratio = ${fmt(job.privacy.dcr_train_to_test_ratio)}
      `;
    }, 1000);
  });
}

async function init() {
  const [sumRes, utilRes, fidRes, privRes] = await Promise.all([
    fetch('/api/results/summary'),
    fetch('/api/results/utility'),
    fetch('/api/results/fidelity'),
    fetch('/api/results/privacy'),
  ]);

  state.summary = await sumRes.json();
  state.utility = (await utilRes.json()).records || [];
  state.fidelity = (await fidRes.json()).records || [];
  state.privacy = (await privRes.json()).records || [];

  if (state.summary && state.summary.results_ready && state.summary.best_overall?.f1_delta !== undefined) {
    const b = state.summary.best_overall;
    document.getElementById('kpi-peak-gain').textContent = `+${fmt(b.f1_delta)}`;
    document.getElementById('kpi-peak-sub').textContent = `${b.classifier.replace('_', ' ')} · ${SERIES_STYLE[b.generator]?.label || b.generator} (${b.synthetic_ratio}x)`;
  }

  renderHeroPreview();
  updateWorkbench();
  renderFidelityScatter();
  renderPrivacyTable();
  loadSyntheticPreview();
  setupTabsAndRunner();

  ['filter-classifier', 'filter-ratio', 'filter-metric'].forEach((id) => {
    document.getElementById(id).addEventListener('change', updateWorkbench);
  });
  ['preview-generator', 'preview-scarcity', 'preview-ratio'].forEach((id) => {
    document.getElementById(id).addEventListener('change', loadSyntheticPreview);
  });
}

init();
