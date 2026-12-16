// HMWK 11 - Ex.1 Geometric Brownian motion and Ornstein–Uhlenbeck; Ex.2 Poisson as the limit of the
//           multinomial; Ex.3 Markov and Chebyshev inequalities.
// Pure JavaScript, seeded PRNG, reproducible.

/* ---------- random numbers and statistics ---------- */

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const normal = rng => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());

export function mean(a) {
  let s = 0;
  for (const x of a) s += x;
  return s / a.length;
}

export function variance(a) {
  const mu = mean(a);
  let s = 0;
  for (const x of a) s += (x - mu) ** 2;
  return s / (a.length - 1);
}

export function poissonPmf(j, x) {
  let p = Math.exp(-x);
  for (let i = 1; i <= j; i++) p *= x / i;
  return p;
}

/* =====================================================================
   Ex.1: GBM and Ornstein–Uhlenbeck
   ===================================================================== */

// dS = μS dt + σS dW  →  S_t = S0 exp((μ − σ²/2)t + σW_t)     (exact one-step update)
// dX = θ(m − X) dt + σ dW  →  exact Gaussian update over dt
export const GBM = { S0: 100, mu: 0.1, sigma: 0.3 };
export const OU = { x0: 2, m: 1, theta: 2, sigma: 0.5 };
export const T_HORIZON = 1, STEPS = 200, PATHS = 5000, KEEP = 8;

// Generic simulation: step(x, dt, rng) gives the next value. Returns the mean and sd of the m paths at
// every time (running sums), the first `keep` paths for plotting, and the final values of all paths.
export function simulate({ x0, N, T, m, keep, seed, step }) {
  const rng = mulberry32(seed), dt = T / N;
  const sum = new Float64Array(N + 1), sum2 = new Float64Array(N + 1);
  const paths = [], last = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    const path = j < keep ? new Float64Array(N + 1) : null;
    let x = x0;
    if (path) path[0] = x;
    sum[0] += x; sum2[0] += x * x;
    for (let i = 1; i <= N; i++) {
      x = step(x, dt, rng);
      sum[i] += x; sum2[i] += x * x;
      if (path) path[i] = x;
    }
    if (path) paths.push(path);
    last[j] = x;
  }
  const meanSim = Array.from(sum, s => s / m);
  const sdSim = Array.from(sum2, (s2, i) => Math.sqrt(Math.max(0, (s2 - sum[i] ** 2 / m) / (m - 1))));
  return { dt, meanSim, sdSim, paths, last };
}

export function simulateGBM(o) {
  return simulate({ x0: o.S0, N: STEPS, T: T_HORIZON, m: PATHS, keep: KEEP, seed: 201,
    step: (S, dt, rng) => S * Math.exp((o.mu - o.sigma ** 2 / 2) * dt + o.sigma * Math.sqrt(dt) * normal(rng)) });
}

export function simulateOU(o) {
  return simulate({ x0: o.x0, N: STEPS, T: T_HORIZON, m: PATHS, keep: KEEP, seed: 202,
    step: (x, dt, rng) => {
      const e = Math.exp(-o.theta * dt);
      const sd = o.sigma * Math.sqrt((1 - e * e) / (2 * o.theta));
      return o.m + (x - o.m) * e + sd * normal(rng);
    } });
}

// Theory. GBM: E S_t = S0 e^{μt}, Var S_t = S0² e^{2μt}(e^{σ²t} − 1).
// OU: E X_t = m + (x0 − m)e^{−θt}, Var X_t = σ²(1 − e^{−2θt})/(2θ).
export const gbmMean = (o, t) => o.S0 * Math.exp(o.mu * t);
export const gbmSd = (o, t) => Math.sqrt(o.S0 ** 2 * Math.exp(2 * o.mu * t) * (Math.exp(o.sigma ** 2 * t) - 1));
export const ouMean = (o, t) => o.m + (o.x0 - o.m) * Math.exp(-o.theta * t);
export const ouSd = (o, t) => Math.sqrt(o.sigma ** 2 * (1 - Math.exp(-2 * o.theta * t)) / (2 * o.theta));

/* =====================================================================
   Ex.2: Poisson as the limit of the multinomial
   ===================================================================== */

// Log-factorials up to 2000, to compute multinomial pmfs without overflow.
const LNF = [0];
for (let i = 1; i <= 2000; i++) LNF[i] = LNF[i - 1] + Math.log(i);

// Multinomial(n; p1, p2, p3) with p3 = 1 − p1 − p2, pmf at (x1, x2), x3 = n − x1 − x2.
export function multinomialPmf(n, p1, p2, x1, x2) {
  const x3 = n - x1 - x2;
  if (x1 < 0 || x2 < 0 || x3 < 0) return 0;
  const p3 = 1 - p1 - p2;
  return Math.exp(LNF[n] - LNF[x1] - LNF[x2] - LNF[x3]
    + x1 * Math.log(p1) + x2 * Math.log(p2) + x3 * Math.log(p3));
}

// Monte Carlo: n trials, each falls in category 1 (prob p1), 2 (prob p2) or 3.
export function sampleMultinomial(n, p1, p2, rng) {
  let c1 = 0, c2 = 0;
  for (let i = 0; i < n; i++) {
    const u = rng();
    if (u < p1) c1++;
    else if (u < p1 + p2) c2++;
  }
  return [c1, c2];
}

// Categories 1 and 2 have p_i = λ_i / n, so n p_i = λ_i stays fixed. Exact total variation distance
// between the joint pmf and the product of Poisson(λ1) and Poisson(λ2) on {0..J}², and a Monte Carlo check.
export function multinomialLimit({ lam1, lam2, J, n, m, seed }) {
  const p1 = lam1 / n, p2 = lam2 / n;
  let tv = 0;
  for (let x1 = 0; x1 <= J; x1++)
    for (let x2 = 0; x2 <= J; x2++)
      tv += Math.abs(multinomialPmf(n, p1, p2, x1, x2) - poissonPmf(x1, lam1) * poissonPmf(x2, lam2));
  tv /= 2;
  const marg0 = Math.pow(1 - p1, n);                     // exact P(X1 = 0) = (1 − p1)^n
  const rng = mulberry32(seed);
  let hits2 = 0, hits1 = 0;
  for (let j = 0; j < m; j++) {
    const [c1, c2] = sampleMultinomial(n, p1, p2, rng);
    if (c1 === 2) hits2++;
    if (c2 === 1) hits1++;
  }
  return {
    n, p1, tv,
    marg0, err0: Math.abs(marg0 - Math.exp(-lam1)),
    mc2: hits2 / m, th2: poissonPmf(2, lam1),
    mc1: hits1 / m, th1: poissonPmf(1, lam2),
  };
}

/* =====================================================================
   Ex.3: Markov and Chebyshev
   ===================================================================== */

export function poissonSample(lambda, rng) {
  const L = Math.exp(-lambda);
  let k = 0, p = 1;
  do { k++; p *= rng(); } while (p > L);
  return k - 1;
}

// Empirical and exact tails for a distribution with mean mu and sd sigma.
// markovA: thresholds a for P(X ≥ a) ≤ μ/a (X ≥ 0).  cheb: k for P(|X − μ| ≥ kσ) ≤ 1/k².
export function inequalities({ sampler, mu, sigma, exactTail, exactTwo, markovA, cheb, m, seed }) {
  const rng = mulberry32(seed);
  const xs = Float64Array.from({ length: m }, () => sampler(rng));
  const rowsM = markovA.map(a => {
    let c = 0;
    for (const x of xs) if (x >= a) c++;
    return { a, bound: mu / a, emp: c / m, exact: exactTail(a) };
  });
  const rowsC = cheb.map(k => {
    let c = 0;
    for (const x of xs) if (Math.abs(x - mu) >= k * sigma) c++;
    return { k, bound: 1 / (k * k), emp: c / m, exact: exactTwo(k) };
  });
  return { rowsM, rowsC };
}

// Exp(1): P(X ≥ a) = e^{−a};  P(|X − 1| ≥ k) = e^{−(1+k)} + [k < 1](1 − e^{−(1−k)}).
export const expTail = a => Math.exp(-a);
export const expTwo = k => Math.exp(-(1 + k)) + (k < 1 ? 1 - Math.exp(-(1 - k)) : 0);

// Poisson(3): exact tails from the pmf.
export const poisTail = (lam, a) => {
  let s = 0;
  for (let j = a; j < 120; j++) s += poissonPmf(j, lam);
  return s;
};
export const poisTwo = (lam, sigma, k) => {
  let s = 0;
  for (let j = 0; j < 120; j++) if (Math.abs(j - lam) >= k * sigma) s += poissonPmf(j, lam);
  return s;
};

/* =====================================================================
   Page (browser only)
   ===================================================================== */

const $ = id => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function table(headers, rows) {
  const wrap = el('div');
  wrap.style.overflowX = 'auto';
  const t = el('table');
  t.style.fontSize = '0.8rem';
  const head = el('tr');
  headers.forEach(h => { const th = el('th'); th.innerHTML = h; head.appendChild(th); });
  t.appendChild(head);
  rows.forEach(r => {
    const tr = el('tr');
    r.forEach(c => tr.appendChild(el('td', String(c))));
    t.appendChild(tr);
  });
  t.querySelectorAll('th, td').forEach(c => { c.style.whiteSpace = 'nowrap'; c.style.padding = '6px 8px'; });
  wrap.appendChild(t);
  return wrap;
}

const f3 = x => x.toFixed(3);
const f4 = x => x.toFixed(4);
const sci = x => (x === 0 ? '0' : x.toExponential(2));

// Generic SVG plot. series: [{ pts, color, dash, width, op, label, dots }]
export function svgPlot({ series, xr, yr, title, xlabel, ylabel }) {
  const W = 480, H = 300, pad = 44;
  const all = series.flatMap(s => s.pts);
  let X0, X1, Y0, Y1;
  if (xr) [X0, X1] = xr;
  else {
    X0 = Math.min(...all.map(p => p[0])); X1 = Math.max(...all.map(p => p[0]));
  }
  if (yr) [Y0, Y1] = yr;
  else {
    Y0 = Math.min(...all.map(p => p[1])); Y1 = Math.max(...all.map(p => p[1]));
    const d = Y1 - Y0 || 1; Y0 -= 0.05 * d; Y1 += 0.05 * d;
  }
  const sx = x => pad + ((x - X0) / (X1 - X0 || 1)) * (W - 2 * pad);
  const sy = y => H - pad - ((y - Y0) / (Y1 - Y0 || 1)) * (H - 2 * pad);

  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('width', '100%');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', title);
  svg.style.overflow = 'hidden';
  svg.style.maxWidth = `${W}px`;
  const add = (tag, attrs) => {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => { if (v !== undefined && v !== null) node.setAttribute(k, String(v)); });
    svg.appendChild(node);
    return node;
  };
  const txt = (x, y, s, anchor) => {
    const node = add('text', { x, y, 'font-size': 12, fill: 'currentColor', 'text-anchor': anchor || 'start' });
    node.textContent = s;
  };

  add('line', { x1: pad, y1: H - pad, x2: W - pad, y2: H - pad, stroke: 'currentColor' });
  add('line', { x1: pad, y1: pad, x2: pad, y2: H - pad, stroke: 'currentColor' });
  txt(W - pad, H - pad + 24, xlabel || '', 'end');
  txt(pad - 34, pad - 10, ylabel || '');
  txt(pad, H - pad + 14, X0.toFixed(2), 'start');
  txt(W - pad, H - pad + 14, X1.toFixed(2), 'end');
  txt(pad - 4, H - pad, Y0.toFixed(2), 'end');
  txt(pad - 4, pad + 4, Y1.toFixed(2), 'end');

  series.forEach(s => {
    if (s.dots) {
      s.pts.forEach(([x, y]) => add('circle', { cx: sx(x), cy: sy(y), r: 2.5, fill: s.color, opacity: 0.55 }));
    } else {
      add('polyline', {
        points: s.pts.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' '),
        fill: 'none', stroke: s.color, 'stroke-width': s.width || 2,
        'stroke-dasharray': s.dash, 'stroke-opacity': s.op,
      });
    }
  });

  const legend = el('p');
  legend.innerHTML = series.filter(s => s.label)
    .map(s => `<span style="color:${s.color}">${s.dots ? '●' : s.dash ? '┅' : '━'} ${s.label}</span>`)
    .join(' &emsp; ');
  const wrap = el('div', undefined, 'output');
  wrap.appendChild(el('h3', title));
  wrap.appendChild(svg);
  wrap.appendChild(legend);
  return wrap;
}

const BLUE = '#1f5fa8', ORANGE = '#c0722b', INK = '#202b33', DOTS = '#547f98';

function renderEx1(out) {
  out.appendChild(el('h3', `1. GBM and OU: ${PATHS} paths, ${STEPS} steps on [0, ${T_HORIZON}], exact one-step updates`));
  const G = simulateGBM(GBM), U = simulateOU(OU);
  const times = Array.from({ length: STEPS + 1 }, (_, i) => i * G.dt);

  const plots = el('div');
  plots.style.display = 'grid';
  plots.style.gridTemplateColumns = 'repeat(auto-fit, minmax(300px, 1fr))';
  plots.style.gap = '12px';

  // A. GBM paths with simulated and theoretical mean
  const gSeries = G.paths.map(p => ({ pts: Array.from(p, (v, i) => [times[i], v]), color: DOTS, op: 0.5, width: 1 }));
  gSeries[0].label = 'sample paths';
  gSeries.push({ pts: times.map(t => [t, G.meanSim[Math.round(t / G.dt)]]), color: BLUE, label: 'simulated mean' });
  gSeries.push({ pts: times.map(t => [t, gbmMean(GBM, t)]), color: ORANGE, dash: '6 4', label: 'theory E[S_t]' });
  plots.appendChild(svgPlot({ series: gSeries, xr: [0, T_HORIZON], title: 'A. Geometric Brownian motion', xlabel: 't', ylabel: 'S_t' }));

  // B. OU paths with simulated mean and stationary band m ± 2 σ/√(2θ)
  const uSeries = U.paths.map(p => ({ pts: Array.from(p, (v, i) => [times[i], v]), color: DOTS, op: 0.5, width: 1 }));
  uSeries[0].label = 'sample paths';
  const sdStat = OU.sigma / Math.sqrt(2 * OU.theta);
  uSeries.push({ pts: times.map(t => [t, U.meanSim[Math.round(t / U.dt)]]), color: BLUE, label: 'simulated mean' });
  uSeries.push({ pts: times.map(t => [t, ouMean(OU, t)]), color: ORANGE, dash: '6 4', label: 'theory E[X_t]' });
  uSeries.push({ pts: times.map(t => [t, OU.m + 2 * sdStat]), color: INK, dash: '2 3', width: 1, label: 'm ± 2 stationary sd' });
  uSeries.push({ pts: times.map(t => [t, OU.m - 2 * sdStat]), color: INK, dash: '2 3', width: 1 });
  plots.appendChild(svgPlot({ series: uSeries, xr: [0, T_HORIZON], title: 'B. Ornstein–Uhlenbeck (mean-reverting)', xlabel: 't', ylabel: 'X_t' }));

  // C. Standard deviation across paths over time: GBM normalised by S0, OU as is
  const gSd = times.map((t, i) => [t, G.sdSim[i] / GBM.S0]);
  const gTh = times.map(t => [t, gbmSd(GBM, t) / GBM.S0]);
  const uSd = times.map((t, i) => [t, U.sdSim[i]]);
  const uTh = times.map(t => [t, ouSd(OU, t)]);
  plots.appendChild(svgPlot({
    series: [
      { pts: gSd, color: BLUE, label: 'GBM sd / S0' },
      { pts: gTh, color: BLUE, dash: '6 4', width: 1.5, label: 'theory' },
      { pts: uSd, color: ORANGE, label: 'OU sd' },
      { pts: uTh, color: ORANGE, dash: '6 4', width: 1.5, label: 'theory' },
    ],
    xr: [0, T_HORIZON], yr: [0, Math.max(gSd[gSd.length - 1][1], 0.35)],
    title: 'C. Spread across paths: growing vs bounded', xlabel: 't', ylabel: 'sd',
  }));
  out.appendChild(plots);

  // Tables at t = 0.25, 0.5, 1
  const idx = [STEPS / 4, STEPS / 2, STEPS];
  out.appendChild(el('h3', 'Table A. GBM: simulated against theory'));
  out.appendChild(table(['t', 'E[S_t] sim', 'E[S_t] theory', 'sd sim', 'sd theory'],
    idx.map(i => { const t = times[i]; return [t.toFixed(2), f3(G.meanSim[i]), f3(gbmMean(GBM, t)), f3(G.sdSim[i]), f3(gbmSd(GBM, t))]; })));
  const lr = G.last.map(v => Math.log(v / GBM.S0));
  out.appendChild(el('p',
    `Log-return at t = ${T_HORIZON}: sample mean ${f4(mean(lr))} against (μ − σ²/2)T = ${f4((GBM.mu - GBM.sigma ** 2 / 2) * T_HORIZON)}; ` +
    `sample sd ${f4(Math.sqrt(variance(lr)))} against σ√T = ${f4(GBM.sigma * Math.sqrt(T_HORIZON))}.`));

  out.appendChild(el('h3', 'Table B. OU: simulated against theory'));
  out.appendChild(table(['t', 'E[X_t] sim', 'E[X_t] theory', 'sd sim', 'sd theory'],
    idx.map(i => { const t = times[i]; return [t.toFixed(2), f3(U.meanSim[i]), f3(ouMean(OU, t)), f3(U.sdSim[i]), f3(ouSd(OU, t))]; })));
  out.appendChild(el('p', `Stationary sd σ/√(2θ) = ${f4(sdStat)}: the OU spread stops growing at this value, while the GBM spread keeps growing.`));
}

function renderEx2(out) {
  out.appendChild(el('h3', '2. Multinomial with n trials, λ₁ = 2 and λ₂ = 1 fixed (p₁ = 2/n, p₂ = 1/n)'));
  const rows = [5, 20, 100, 1000].map(n => {
    const r = multinomialLimit({ lam1: 2, lam2: 1, J: 20, n, m: 5000, seed: 300 + n });
    return [n, f4(r.p1), sci(r.tv), sci(r.err0), f4(r.mc2), f4(r.th2), f4(r.mc1), f4(r.th1)];
  });
  out.appendChild(table(
    ['n', 'p₁ = λ₁/n', 'TV(joint, Poisson × Poisson)', '|P(X₁ = 0) − e^(−λ₁)|', 'MC P̂(X₁ = 2)', 'Poisson(2)', 'MC P̂(X₂ = 1)', 'Poisson(1)'],
    rows));
  out.appendChild(el('p',
    'The total variation distance is computed exactly on {0,…,20}². It goes to 0 as n grows: the multinomial counts of the two categories become independent Poisson variables with rates λ₁ and λ₂. ' +
    'The Monte Carlo columns use 5000 simulated multinomial samples each (standard error about 0.006).'));
}

function renderEx3(out) {
  out.appendChild(el('h3', '3. Markov and Chebyshev: bounds against empirical and exact tails (200 000 draws)'));
  const E = inequalities({ sampler: rng => -Math.log(1 - rng()), mu: 1, sigma: 1,
    exactTail: expTail, exactTwo: expTwo, markovA: [1, 2, 4], cheb: [1, 2, 3], m: 200000, seed: 401 });
  const P = inequalities({ sampler: rng => poissonSample(3, rng), mu: 3, sigma: Math.sqrt(3),
    exactTail: a => poisTail(3, a), exactTwo: k => poisTwo(3, Math.sqrt(3), k), markovA: [3, 6, 9], cheb: [1, 2, 3],
    m: 200000, seed: 402 });

  const rowsOf = (R, label) => [
    ...R.rowsM.map(r => [label, `Markov, a = ${r.a}`, f4(r.bound), f4(r.emp), f4(r.exact)]),
    ...R.rowsC.map(r => [label, `Chebyshev, k = ${r.k}`, f4(r.bound), f4(r.emp), f4(r.exact)]),
  ];
  out.appendChild(table(['Distribution', 'Inequality', 'Bound', 'Empirical', 'Exact'],
    [...rowsOf(E, 'Exp(1), μ = σ = 1'), ...rowsOf(P, 'Poisson(3), μ = 3, σ² = 3')]));
  out.appendChild(el('p',
    'Every bound holds. Markov is loose for smooth tails; Chebyshev is loose because it uses only the variance. Both are tight for specially designed distributions (Section 3 of the page).'));
}

// Each exercise renders in its own try/catch, so an error in one does not hide the others.
function safe(out, fn) {
  out.textContent = '';
  try {
    fn(out);
  } catch (err) {
    out.appendChild(el('p', `Error while rendering: ${err.message}`, undefined));
    out.lastChild.style.color = '#a33';
    console.error(err);
  }
}

export function runAll() {
  safe($('ex1'), renderEx1);
  safe($('ex2'), renderEx2);
  safe($('ex3'), renderEx3);
}

export function init() {
  if (!$('run')) return;
  $('run').addEventListener('click', runAll);   // results are generated on clicks
}

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', init);
}