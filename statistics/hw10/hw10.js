// HMWK 10 - Ex.1 Poisson process: simulation, interarrival and arrival-time laws.
//           Ex.2 parabolic regression: R², comparison with the squared Pearson correlation.
// Pure JavaScript, seeded PRNG, reproducible.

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

const normal = rng => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());

/* ---------- statistics ---------- */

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

// Kolmogorov distance between the empirical CDF (sorted sample) and a theoretical CDF.
export function ksDistance(sorted, cdf) {
  const n = sorted.length;
  let d = 0;
  for (let i = 0; i < n; i++) {
    const F = cdf(sorted[i]);
    d = Math.max(d, (i + 1) / n - F, F - i / n);
  }
  return d;
}

// Empirical CDF at t: fraction of the sorted sample that is ≤ t (binary search).
export function ecdfAt(sorted, t) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (sorted[m] <= t) lo = m + 1; else hi = m;
  }
  return lo / sorted.length;
}

export function pearson(a, b) {
  const n = a.length, ma = mean(a), mb = mean(b);
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}

/* =====================================================================
   Exercise 1: Poisson process
   ===================================================================== */

// Interarrival X = −ln(1 − U)/λ ~ Exp(λ), arrival times T_k = X_1 + … + X_k.
// Stored row by row: entry j·K + k is the k-th value of path j.
export function simulatePoisson({ lambda, m, K, seed }) {
  const rng = mulberry32(seed);
  const X = new Float64Array(m * K), T = new Float64Array(m * K);
  for (let j = 0; j < m; j++) {
    let t = 0;
    for (let k = 0; k < K; k++) {
      const x = -Math.log(1 - rng()) / lambda;
      X[j * K + k] = x;
      t += x;
      T[j * K + k] = t;
    }
  }
  return { X, T };
}

// Erlang CDF: P(T_k ≤ t) = P(N(t) ≥ k) = 1 − Σ_{j<k} e^{−λt}(λt)^j / j!
export function erlangCdf(k, lambda, t) {
  if (t <= 0) return 0;
  const x = lambda * t;
  let term = Math.exp(-x), s = term;
  for (let j = 1; j < k; j++) { term *= x / j; s += term; }
  return 1 - s;
}

// Poisson pmf: P(N(t) = j) = e^{−x} x^j / j!, with x = λt.
export function poissonPmf(j, x) {
  let p = Math.exp(-x);
  for (let i = 1; i <= j; i++) p *= x / i;
  return p;
}

export const expCdf = (lambda, t) => (t <= 0 ? 0 : 1 - Math.exp(-lambda * t));

export function exerciseOne({ lambda, m, K, seed }) {
  const { X, T } = simulatePoisson({ lambda, m, K, seed });

  // First and second interarrival of every path, and the first path's arrival times.
  const X1 = new Float64Array(m), X2 = new Float64Array(m);
  for (let j = 0; j < m; j++) { X1[j] = X[j * K]; X2[j] = X[j * K + 1]; }
  const sX1 = Float64Array.from(X1).sort();

  // Memorylessness: P(X > s + t | X > s) against P(X > t), with s = t = 0.5/λ.
  const s = 0.5 / lambda, tt = 0.5 / lambda;
  let nS = 0, nST = 0;
  for (const x of X1) if (x > s) { nS++; if (x > s + tt) nST++; }

  // Arrival times T_k for k = 1, 5, 10.
  const arrivals = [1, 5, 10].map(k => {
    const col = Float64Array.from({ length: m }, (_, j) => T[j * K + k - 1]);
    const sorted = Float64Array.from(col).sort();
    return {
      k, sorted,
      mean: mean(col), meanTh: k / lambda,
      var: variance(col), varTh: k / (lambda * lambda),
      ks: ksDistance(sorted, t => erlangCdf(k, lambda, t)),
    };
  });

  // Counts N(t) at t = 1: number of arrivals ≤ 1 on each path.
  const tN = 1, x = lambda * tN;
  const counts = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    let c = 0;
    for (let k = 0; k < K; k++) { if (T[j * K + k] <= tN) c++; else break; }
    counts[j] = c;
  }
  const J = Math.ceil(x + 4 * Math.sqrt(x)) + 2;
  const freq = new Float64Array(J + 1);
  for (const c of counts) if (c <= J) freq[c]++;
  let maxPmfDiff = 0;
  for (let j = 0; j <= J; j++) maxPmfDiff = Math.max(maxPmfDiff, Math.abs(freq[j] / m - poissonPmf(j, x)));

  return {
    lambda, m, K,
    path: Float64Array.from({ length: K }, (_, k) => T[k]),   // arrival times of path 0
    sX1,
    interarrival: {
      mean: mean(X1), meanTh: 1 / lambda,
      var: variance(X1), varTh: 1 / (lambda * lambda),
      ks: ksDistance(sX1, t => expCdf(lambda, t)),
      memEmp: nST / nS, memTh: Math.exp(-lambda * tt),
    },
    arrivals,
    counts: { mean: mean(counts), meanTh: x, var: variance(counts), varTh: x, maxPmfDiff, tN },
    indep: { corr: pearson(X1, X2) },
  };
}

/* =====================================================================
   Exercise 2: parabolic regression
   ===================================================================== */

export const DATA2 = {
  linear: { name: 'Linear: Y = 2 + 1.5 X + ε', n: 200, seed: 3,
    gen: rng => { const x = normal(rng); return [x, 2 + 1.5 * x + normal(rng)]; } },
  parab: { name: 'Parabola: Y = X² + 0.3 ε, X ~ U(−2, 2)', n: 200, seed: 9,
    gen: rng => { const x = -2 + 4 * rng(); return [x, x * x + 0.3 * normal(rng)]; } },
  exp: { name: 'Exponential curve: Y = e^(X/2) + 0.2 ε', n: 200, seed: 13,
    gen: rng => { const x = normal(rng); return [x, Math.exp(x / 2) + 0.2 * normal(rng)]; } },
};

export function sample2(key) {
  const D = DATA2[key];
  const rng = mulberry32(D.seed);
  return Array.from({ length: D.n }, () => D.gen(rng));
}

// Solves a 3×3 linear system by Gaussian elimination with partial pivoting.
export function solve3(A, b) {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < 3; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = [0, 0, 0];
  for (let r = 2; r >= 0; r--) {
    let s = M[r][3];
    for (let k = r + 1; k < 3; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

// Least squares for y = a + b x + c x². Centred variable u = x − x̄ gives the normal equations
//   [ n   0    S2 ] [α]   [ Σy   ]
//   [ 0   S2   S3 ] [β] = [ Σuy  ]     with S_k = Σ u^k,  α = a + … (see below)
//   [ S2  S3   S4 ] [γ]   [ Σu²y ]
// and then a = α − β x̄ + γ x̄², b = β − 2γ x̄, c = γ.
export function fitParabola(P) {
  const n = P.length;
  const sx = sums(P);
  const mx = sx.mx;
  let S2 = 0, S3 = 0, S4 = 0, Sy = 0, Suy = 0, Su2y = 0;
  for (const [x, y] of P) {
    const u = x - mx, u2 = u * u;
    S2 += u2; S3 += u2 * u; S4 += u2 * u2;
    Sy += y; Suy += u * y; Su2y += u2 * y;
  }
  const M = [[n, 0, S2], [0, S2, S3], [S2, S3, S4]];
  const [al, be, ga] = solve3(M, [Sy, Suy, Su2y]);
  const a = al - be * mx + ga * mx * mx, b = be - 2 * ga * mx, c = ga;

  const yhat = P.map(([x]) => al + be * (x - mx) + ga * (x - mx) ** 2);
  const ys = P.map(p => p[1]);
  let SSE = 0;
  for (let i = 0; i < n; i++) SSE += (ys[i] - yhat[i]) ** 2;
  const SST = sx.Syy;
  const R2 = 1 - SSE / SST;
  const adjR2 = 1 - (1 - R2) * (n - 1) / (n - 3);       // p = 2 predictors besides the intercept

  // t-statistic of γ: se(γ) = √(σ̂² (XᵀX)⁻¹₃₃), σ̂² = SSE/(n − 3).
  const sigma2 = SSE / (n - 3);
  const inv33 = solve3(M, [0, 0, 1])[2];
  const tGamma = c / Math.sqrt(sigma2 * inv33);

  return { n, a, b, c, R2, adjR2, SSE, SST, tGamma, corrYhat2: pearson(ys, yhat) ** 2, yhat };
}

// Linear fit: R² of the straight line equals r² (computed from the same sums).
export function linearR2(P) {
  const s = sums(P);
  const r = s.Sxy / Math.sqrt(s.Sxx * s.Syy);
  return { r, r2: r * r, b: s.Sxy / s.Sxx, a: s.my - (s.Sxy / s.Sxx) * s.mx };
}

// Sums of squares and cross-products (same definitions as Homework 9).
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

// Monte Carlo under the null (true quadratic term 0): the increase R²_parab − r² and the t-test on γ.
export function nullIncrease({ reps, seed }) {
  const rng = mulberry32(seed);
  const n = DATA2.linear.n;
  let incr = 0, theoryIncr = 0, rejections = 0;
  for (let k = 0; k < reps; k++) {
    const P = Array.from({ length: n }, () => DATA2.linear.gen(rng));
    const L = linearR2(P), F = fitParabola(P);
    incr += F.R2 - L.r2;
    theoryIncr += (1 - L.r2) / (n - 2);
    if (Math.abs(F.tGamma) > 1.972) rejections++;          // t_{197}, 97.5% quantile
  }
  return { reps, n, incr: incr / reps, theoryIncr: theoryIncr / reps, rejections: rejections / reps };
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
const sci = x => (x === 0 ? '0' : x.toExponential(2));

// Generic SVG plot. series: [{ pts: [[x,y],…], color, dash, label, dots }]
export function svgPlot({ series, xr, yr, title, xlabel, ylabel }) {
  const W = 480, H = 320, pad = 40;
  const all = series.flatMap(s => s.pts);
  let X0, X1, Y0, Y1;
  if (xr) [X0, X1] = xr;
  else {
    X0 = Math.min(...all.map(p => p[0])); X1 = Math.max(...all.map(p => p[0]));
    const d = X1 - X0 || 1; X0 -= 0.03 * d; X1 += 0.03 * d;
  }
  if (yr) [Y0, Y1] = yr;
  else {
    Y0 = Math.min(...all.map(p => p[1])); Y1 = Math.max(...all.map(p => p[1]));
    const d = Y1 - Y0 || 1; Y0 -= 0.05 * d; Y1 += 0.05 * d;
  }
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
  const txt = (x, y, s, anchor) => {
    const node = add('text', { x, y, 'font-size': 12, fill: 'currentColor', 'text-anchor': anchor || 'start' });
    node.textContent = s;
  };

  add('line', { x1: pad, y1: H - pad, x2: W - pad, y2: H - pad, stroke: 'currentColor' });
  add('line', { x1: pad, y1: pad, x2: pad, y2: H - pad, stroke: 'currentColor' });
  txt(W - pad, H - pad + 22, xlabel || '', 'end');
  txt(pad - 30, pad - 10, ylabel || '');
  txt(pad - 4, H - pad + 14, f3(X0).slice(0, 5), 'end');
  txt(W - pad, H - pad + 14, f3(X1).slice(0, 5), 'end');
  txt(pad - 4, H - pad + 4, f3(Y0).slice(0, 5), 'end');
  txt(pad - 4, pad + 4, f3(Y1).slice(0, 5), 'end');

  series.forEach(s => {
    if (s.dots) {
      s.pts.forEach(([x, y]) => add('circle', { cx: sx(x), cy: sy(y), r: 2.5, fill: s.color, opacity: 0.55 }));
    } else {
      add('polyline', {
        points: s.pts.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' '),
        fill: 'none', stroke: s.color, 'stroke-width': 2,
        'stroke-dasharray': s.dash || null,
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

function renderEx1(out, lambda) {
  const m = 20000, K = 40;
  const E = exerciseOne({ lambda, m, K, seed: 101 });

  out.appendChild(el('h3', `1. Simulation: λ = ${lambda}, ${m} paths, first ${K} arrivals each`));
  const grid = (xmax, n = 150) => Array.from({ length: n + 1 }, (_, i) => (xmax * i) / n);

  // A. one path as a counting process N(t)
  const H = 5 / lambda, pts = [[0, 0]];
  let cnt = 0;
  for (let k = 0; k < E.K; k++) {
    const t = E.path[k];
    if (t > H) break;
    pts.push([t, cnt]); cnt++; pts.push([t, cnt]);
  }
  pts.push([H, cnt]);

  // B. interarrival ECDF against 1 − e^{−λt}
  const gB = grid(4 / lambda);
  // C. arrival ECDF for k = 5 and k = 10 against the Erlang CDF
  const gC = grid(12 / lambda);

  const plots = el('div');
  plots.style.display = 'grid';
  plots.style.gridTemplateColumns = 'repeat(auto-fit, minmax(300px, 1fr))';
  plots.style.gap = '12px';
  plots.appendChild(svgPlot({
    series: [{ pts, color: BLUE, label: 'N(t), one path' }],
    xr: [0, H], yr: [0, cnt + 1], title: 'A. Sample path of the counting process N(t)', xlabel: 't', ylabel: 'N(t)',
  }));
  plots.appendChild(svgPlot({
    series: [
      { pts: gB.map(t => [t, ecdfAt(E.sX1, t)]), color: BLUE, label: 'empirical CDF of X₁' },
      { pts: gB.map(t => [t, expCdf(lambda, t)]), color: ORANGE, dash: '6 4', label: '1 − e^(−λt)' },
    ],
    xr: [0, 4 / lambda], yr: [0, 1], title: 'B. Interarrival time: Exp(λ)', xlabel: 't', ylabel: 'F(t)',
  }));
  const acol = [BLUE, DOTS];
  const arrSeries = [];
  E.arrivals.filter(a => a.k !== 1).forEach((a, i) => {
    arrSeries.push({ pts: gC.map(t => [t, ecdfAt(a.sorted, t)]), color: acol[i], label: `empirical T₍${a.k}₎` });
    arrSeries.push({ pts: gC.map(t => [t, erlangCdf(a.k, lambda, t)]), color: ORANGE, dash: i ? '3 3' : '6 4', label: `Erlang T₍${a.k}₎` });
  });
  plots.appendChild(svgPlot({
    series: arrSeries, xr: [0, 12 / lambda], yr: [0, 1],
    title: 'C. Arrival times T₍k₎: Gamma(k, λ)', xlabel: 't', ylabel: 'F(t)',
  }));
  out.appendChild(plots);

  // Tables
  const I = E.interarrival;
  out.appendChild(el('h3', 'Table A. Interarrival times X₁ ~ Exp(λ)'));
  out.appendChild(table(['Quantity', 'Empirical', 'Theory', 'Note'], [
    ['E[X₁]', f4(I.mean), f4(I.meanTh), '1/λ'],
    ['Var[X₁]', f4(I.var), f4(I.varTh), '1/λ²'],
    ['KS distance to Exp(λ)', f4(I.ks), '–', `5% critical ≈ ${f4(1.358 / Math.sqrt(E.m))}`],
    ['P(X > s+t | X > s), s = t = 0.5/λ', f4(I.memEmp), f4(I.memTh), 'memoryless: e^(−λt)'],
  ]));

  out.appendChild(el('h3', 'Table B. Arrival times T₍k₎ ~ Gamma(k, λ)'));
  out.appendChild(table(['k', 'E[T₍k₎] emp.', 'k/λ', 'Var[T₍k₎] emp.', 'k/λ²', 'KS distance to Erlang CDF', '5% critical'],
    E.arrivals.map(a => [a.k, f4(a.mean), f4(a.meanTh), f4(a.var), f4(a.varTh), f4(a.ks), f4(1.358 / Math.sqrt(E.m))])));

  const C = E.counts;
  out.appendChild(el('h3', `Table C. Counts N(${C.tN}) ~ Poisson(λt), and independence of interarrivals`));
  out.appendChild(table(['Quantity', 'Empirical', 'Theory', 'Note'], [
    [`E[N(${C.tN})]`, f4(C.mean), f4(C.meanTh), 'λt'],
    [`Var[N(${C.tN})]`, f4(C.var), f4(C.varTh), 'λt'],
    ['max_j |P̂(N = j) − P(N = j)|', f4(C.maxPmfDiff), '–', `≈ 1/√m = ${f4(1 / Math.sqrt(E.m))}`],
    ['corr(X₁, X₂)', f4(E.indep.corr), '0', `±${f4(1.96 / Math.sqrt(E.m))} (95%)`],
  ]));
}

function renderEx2(out) {
  out.appendChild(el('h3', '2. Parabolic fit y = a + bx + cx² on three datasets (n = 200)'));
  const keys = ['linear', 'parab', 'exp'];
  const rows = [];
  const plots = el('div');
  plots.style.display = 'grid';
  plots.style.gridTemplateColumns = 'repeat(auto-fit, minmax(300px, 1fr))';
  plots.style.gap = '12px';

  keys.forEach(k => {
    const P = sample2(k);
    const L = linearR2(P), F = fitParabola(P);
    rows.push([DATA2[k].name.split(':')[0], f4(L.r2), f4(F.R2), f4(F.R2 - L.r2), f4(F.adjR2),
      f4(F.c), f4(F.tGamma), f4(F.corrYhat2), sci(Math.abs(F.R2 - F.corrYhat2))]);

    const xs = P.map(p => p[0]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const curve = Array.from({ length: 121 }, (_, i) => {
      const x = x0 + ((x1 - x0) * i) / 120;
      return [x, F.a + F.b * x + F.c * x * x];
    });
    const line = [[x0, L.a + L.b * x0], [x1, L.a + L.b * x1]];
    plots.appendChild(svgPlot({
      series: [
        { pts: P, color: DOTS, dots: true },
        { pts: line, color: BLUE, dash: '6 4', label: `line, R² = ${f3(L.r2)}` },
        { pts: curve, color: ORANGE, label: `parabola, R² = ${f3(F.R2)}` },
      ],
      title: DATA2[k].name, xlabel: 'x', ylabel: 'y',
    }));
  });
  out.appendChild(plots);

  out.appendChild(el('h3', 'Table A. R² of the line and of the parabola'));
  out.appendChild(table(
    ['Dataset', 'r² (Pearson)', 'R² line', 'R² parabola', 'R²(parab) − r²', 'adj. R² parabola', 'ĉ', 't(ĉ)', 'corr(y, ŷ)²', '|R² − corr(y, ŷ)²|'],
    rows));

  const N = nullIncrease({ reps: 500, seed: 303 });
  out.appendChild(el('h3', `Table B. Null case: no quadratic term, ${N.reps} datasets of n = ${N.n}`));
  out.appendChild(table(['Quantity', 'Simulated', 'Theory', 'Note'], [
    ['mean of R²(parab) − r²', f4(N.incr), f4(N.theoryIncr), '(1 − r²)/(n − 2)'],
    ['share with |t(ĉ)| > 1.972', f3(N.rejections), '0.05', 't-test of ĉ = 0 at 5%'],
  ]));
}

export function runAll() {
  const err = $('error');
  err.textContent = '';
  const lambda = Number($('lambda').value);
  if (!(lambda >= 0.1 && lambda <= 10)) {
    err.textContent = 'Use 0.1 ≤ λ ≤ 10.';
    return;
  }
  const out1 = $('ex1'), out2 = $('ex2');
  out1.textContent = '';
  out2.textContent = '';
  renderEx1(out1, lambda);
  renderEx2(out2);
}

export function init() {
  if (!$('run')) return;
  $('run').addEventListener('click', runAll);   // results are generated on click
}

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', init);
}