// HMWK 9 - Correlation and regression: the two regression lines, r as the geometric mean of the slopes,
// and independence implies uncorrelation. Pure JavaScript, seeded PRNG, reproducible.

/* ---------- random numbers ---------- */

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const normal = rng => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng()); // Box-Muller

/* ---------- datasets: each generator returns one pair (x, y) ---------- */

export const DATA = {
  linear: { name: 'Linear with noise: Y = 2 + 1.5 X + ε', n: 200, seed: 3,
    gen: rng => { const x = normal(rng); return [x, 2 + 1.5 * x + normal(rng)]; } },
  indep: { name: 'Independent: X and Y drawn separately', n: 200, seed: 5,
    gen: rng => [normal(rng), normal(rng)] },
  parab: { name: 'Nonlinear: Y = X² + 0.3 ε, X ~ Uniform(−2, 2)', n: 200, seed: 9,
    gen: rng => { const x = -2 + 4 * rng(); return [x, x * x + 0.3 * normal(rng)]; } },
};

export function sample(key) {
  const D = DATA[key];
  const rng = mulberry32(D.seed);
  return Array.from({ length: D.n }, () => D.gen(rng));
}

/* ---------- sums of squares and cross-products ---------- */

// S_xx = Σ(x−x̄)², S_yy = Σ(y−ȳ)², S_xy = Σ(x−x̄)(y−ȳ). Divisors cancel in every ratio used here.
export function sums(P) {
  const n = P.length;
  let mx = 0, my = 0;
  for (const [x, y] of P) { mx += x; my += y; }
  mx /= n; my /= n;
  let Sxx = 0, Syy = 0, Sxy = 0;
  for (const [x, y] of P) {
    Sxx += (x - mx) ** 2;
    Syy += (y - my) ** 2;
    Sxy += (x - mx) * (y - my);
  }
  return { n, mx, my, Sxx, Syy, Sxy };
}

/* ---------- the two regression lines and r ---------- */

// Least squares. Y on X: y = a + b x, minimising Σ(y − a − bx)².   b = Sxy/Sxx,  a = ȳ − b x̄.
// X on Y: x = c + d y, minimising Σ(x − c − dy)².                  d = Sxy/Syy,  c = x̄ − d ȳ.
// r = Sxy / √(Sxx Syy). Then b·d = Sxy²/(Sxx Syy) = r², so r = sign(Sxy) √(b d).
export function regress(P) {
  const s = sums(P);
  const b = s.Sxy / s.Sxx, a = s.my - b * s.mx;
  const d = s.Sxy / s.Syy, c = s.mx - d * s.my;
  const r = s.Sxy / Math.sqrt(s.Sxx * s.Syy);
  const gm = Math.sign(s.Sxy) * Math.sqrt(b * d);      // geometric mean of the two slopes, with sign
  return { ...s, a, b, c, d, r, gm, gap: Math.abs(r - gm), bd: b * d };
}

/* ---------- checks ---------- */

// The identity r = sign·√(bd) on many random datasets with random correlation.
export function identityCheck({ reps, seed }) {
  const rng = mulberry32(seed);
  let maxGap = 0, signAgree = 0;
  for (let k = 0; k < reps; k++) {
    const n = 5 + Math.floor(rng() * 300);
    const rho = 2 * rng() - 1;
    const P = Array.from({ length: n }, () => {
      const x = normal(rng);
      return [x, rho * x + Math.sqrt(1 - rho * rho) * normal(rng)];
    });
    const R = regress(P);
    maxGap = Math.max(maxGap, R.gap);
    if (Math.sign(R.r) === Math.sign(R.gm)) signAgree++;
  }
  return { reps, maxGap, signAgree };
}

// Sampling distribution of r for the independent and nonlinear datasets.
export function rDistribution(key, reps, seed) {
  const D = DATA[key];
  const rng = mulberry32(seed);
  const rs = [];
  for (let k = 0; k < reps; k++) {
    const P = Array.from({ length: D.n }, () => D.gen(rng));
    rs.push(regress(P).r);
  }
  const m = rs.reduce((a, b) => a + b, 0) / reps;
  const sd = Math.sqrt(rs.reduce((a, b) => a + (b - m) ** 2, 0) / (reps - 1));
  return { m, sd, frac: rs.filter(v => Math.abs(v) > 0.2).length / reps };
}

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
const sci = x => (Math.abs(x) < 1e-3 && x !== 0 ? x.toExponential(2) : x.toFixed(4));

// Scatter plot with both regression lines (blue: Y on X, orange: X on Y) and the mean point.
export function plot(P, R, title) {
  const W = 480, H = 320, pad = 36;
  const xs = P.map(p => p[0]), ys = P.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const X0 = x0 - 0.05 * (x1 - x0), X1 = x1 + 0.05 * (x1 - x0);
  const Y0 = y0 - 0.05 * (y1 - y0), Y1 = y1 + 0.05 * (y1 - y0);
  const sx = x => pad + ((x - X0) / (X1 - X0)) * (W - 2 * pad);
  const sy = y => H - pad - ((y - Y0) / (Y1 - Y0)) * (H - 2 * pad);

  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('width', '100%');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', title);
  svg.style.overflow = 'hidden';
  svg.style.maxWidth = `${W}px`;
  const add = (tag, attrs) => {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, String(v)));
    svg.appendChild(node);
    return node;
  };

  add('line', { x1: pad, y1: H - pad, x2: W - pad, y2: H - pad, stroke: 'currentColor' });
  add('line', { x1: pad, y1: pad, x2: pad, y2: H - pad, stroke: 'currentColor' });
  add('text', { x: W - pad, y: H - pad + 22, 'text-anchor': 'end', 'font-size': 12, fill: 'currentColor' }).textContent = 'X';
  add('text', { x: pad - 26, y: pad - 10, 'font-size': 12, fill: 'currentColor' }).textContent = 'Y';

  P.forEach(([x, y]) => add('circle', { cx: sx(x), cy: sy(y), r: 2.5, fill: '#547f98', opacity: 0.55 }));

  // Y on X: y = a + b x, between the horizontal window edges.
  add('line', { x1: sx(X0), y1: sy(R.a + R.b * X0), x2: sx(X1), y2: sy(R.a + R.b * X1),
    stroke: '#1f5fa8', 'stroke-width': 2 });
  // X on Y: x = c + d y, drawn as the segment between the vertical window edges.
  add('line', { x1: sx(R.c + R.d * Y0), y1: sy(Y0), x2: sx(R.c + R.d * Y1), y2: sy(Y1),
    stroke: '#c0722b', 'stroke-width': 2, 'stroke-dasharray': '6 4' });
  add('circle', { cx: sx(R.mx), cy: sy(R.my), r: 4, fill: '#202b33' });

  const legend = el('p');
  legend.innerHTML = `<span style="color:#1f5fa8">━ Y on X: y = ${f3(R.a)} + ${f3(R.b)} x</span> &emsp; ` +
    `<span style="color:#c0722b">┅ X on Y: x = ${f3(R.c)} + ${f3(R.d)} y</span>`;
  const wrap = el('div', undefined, 'output');
  wrap.appendChild(el('h3', title));
  wrap.appendChild(svg);
  wrap.appendChild(legend);
  return wrap;
}

export function runAll() {
  const out = $('results');
  out.textContent = '';

  // 1. Plots with both lines
  const keys = ['linear', 'indep', 'parab'];
  const plots = el('div');
  plots.style.display = 'grid';
  plots.style.gridTemplateColumns = 'repeat(auto-fit, minmax(300px, 1fr))';
  plots.style.gap = '12px';
  keys.forEach(k => {
    const P = sample(k), R = regress(P);
    plots.appendChild(plot(P, R, DATA[k].name));
  });
  out.appendChild(el('h3', 'A. Scatter plots with both regression lines (n = 200 each)'));
  out.appendChild(plots);

  // 2. Numbers behind the plots
  const rows = keys.map(k => {
    const R = regress(sample(k));
    return [DATA[k].name.split(':')[0], f3(R.mx), f3(R.my), f4(R.r),
      f4(R.b), f4(R.a), f4(R.d), f4(R.c), f4(R.bd), f4(R.gm), sci(R.gap)];
  });
  out.appendChild(el('h3', 'B. Regression coefficients and the identity r = sign(S_xy)·√(b·d)'));
  out.appendChild(table(
    ['Dataset', 'x̄', 'ȳ', 'r', 'b (Y on X)', 'a', 'd (X on Y)', 'c', 'b·d', 'sign·√(b·d)', '|r − sign·√(bd)|'],
    rows));
  out.appendChild(el('p', 'The last column is zero up to rounding for every dataset: the identity is algebraic, not an approximation.'));

  // 3. Identity on many random datasets
  const I = identityCheck({ reps: 2000, seed: 17 });
  out.appendChild(el('h3', 'C. Identity on 2000 random datasets with random correlation'));
  out.appendChild(table(['datasets', 'max |r − sign·√(bd)|', 'sign agrees'],
    [[I.reps, sci(I.maxGap), `${I.signAgree} / ${I.reps}`]]));

  // 4. Independence ⇒ uncorrelated, and the nonlinear counterexample
  const reps = 1000;
  const D1 = rDistribution('indep', reps, 23), D2 = rDistribution('parab', reps, 29);
  const thSd = 1 / Math.sqrt(DATA.indep.n);
  out.appendChild(el('h3', `D. Sampling distribution of r over ${reps} datasets of n = 200`));
  out.appendChild(table(['Dataset', 'mean of r', 'sd of r', 'theory sd ≈ 1/√n', 'share with |r| > 0.2'],
    [['Independent', f4(D1.m), f4(D1.sd), f4(thSd), f3(D1.frac)],
      ['Y = X² + noise (dependent)', f4(D2.m), f4(D2.sd), f4(thSd), f3(D2.frac)]]));
  out.appendChild(el('p', 'Independence gives r = 0 in population: the sample r scatters around 0 with sd ≈ 1/√n. The nonlinear pair also has mean r ≈ 0 (Cov(X, X²) = E X³ = 0 for symmetric X), yet it is strongly dependent.'));
}

export function init() {
  if (!$('run')) return;
  $('run').addEventListener('click', runAll);   // results are generated on click
}

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', init);
}