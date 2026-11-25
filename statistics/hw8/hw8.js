// HMWK 8 - Modes of convergence (LLN, CLT, sqrt(n)) and Bayesian updating
// Pure JavaScript, no libraries. Seeded PRNG, so results are reproducible.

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

const expo = rng => -Math.log(1 - rng());                       // Exp(1): mean 1, variance 1, skewed
const normal = rng => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng()); // Box-Muller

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

// Standard normal CDF via the Abramowitz-Stegun erf approximation (error < 1.5e-7).
export function normCdf(x) {
  const z = x / Math.SQRT2;
  const sign = z < 0 ? -1 : 1;
  const t = 1 / (1 + 0.3275911 * Math.abs(z));
  const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return 0.5 * (1 + sign * (1 - poly * Math.exp(-z * z)));
}

// Kolmogorov distance between the empirical CDF and the standard normal CDF.
export function ksDistance(samples) {
  const xs = Float64Array.from(samples).sort();
  const n = xs.length;
  let d = 0;
  for (let i = 0; i < n; i++) {
    const F = normCdf(xs[i]);
    d = Math.max(d, (i + 1) / n - F, F - i / n);
  }
  return d;
}

/* =====================================================================
   Part 1: modes of convergence
   ===================================================================== */

// LLN with X_i ~ Exp(1) (mu = 1, sigma^2 = 1). For each checkpoint n, over m paths of length N:
//   pProb : P(|Xbar_n - mu| > eps)                      (convergence in probability, fixed n)
//   pSup  : P(sup_{n<=k<=N} |Xbar_k - mu| > eps)        (what almost sure convergence controls)
//   mse   : E(Xbar_n - mu)^2 against sigma^2/n           (L2 convergence)
export function llnExperiment({ m, ns, N, eps, seed }) {
  const rng = mulberry32(seed);
  const mu = 1, s2 = 1;
  const cnt = ns.map(() => 0), cntSup = ns.map(() => 0), se = ns.map(() => 0);
  const dev = new Float64Array(N + 1);
  for (let j = 0; j < m; j++) {
    let S = 0;
    for (let k = 1; k <= N; k++) { S += expo(rng); dev[k] = Math.abs(S / k - mu); }
    let mx = 0, c = ns.length - 1;
    for (let k = N; k >= 1; k--) {            // running maximum of the tail
      if (dev[k] > mx) mx = dev[k];
      if (c >= 0 && k === ns[c]) {
        if (dev[k] > eps) cnt[c]++;
        if (mx > eps) cntSup[c]++;
        se[c] += dev[k] ** 2;
        c--;
      }
    }
  }
  return ns.map((n, c) => ({ n, pProb: cnt[c] / m, pSup: cntSup[c] / m, mse: se[c] / m,
    mseTh: s2 / n, cheb: Math.min(1, s2 / (n * eps * eps)) }));
}

// CLT: Z_n = (S_n - n mu) / (sigma sqrt(n)) for Exp(1). KS distance to N(0,1), P(Z_n <= 1), skewness.
export function cltExperiment({ m, ns, seed }) {
  const rng = mulberry32(seed);
  return ns.map(n => {
    const z = new Float64Array(m);
    for (let j = 0; j < m; j++) {
      let S = 0;
      for (let i = 0; i < n; i++) S += expo(rng);
      z[j] = (S - n) / Math.sqrt(n);
    }
    const mu = mean(z), sd = Math.sqrt(variance(z));
    let m3 = 0;
    for (const v of z) m3 += ((v - mu) / sd) ** 3;
    return { n, ks: ksDistance(z), p1: z.filter(v => v <= 1).length / m, skew: m3 / m, skewTh: 2 / Math.sqrt(n) };
  });
}

// Why sqrt(n): variance of S_n, S_n/n and S_n/sqrt(n) for equicorrelated variables
// X_i = sqrt(rho) W + sqrt(1 - rho) Z_i, with W, Z_i ~ N(0,1): Var X_i = 1 and Cov(X_i, X_j) = rho.
// rho = 0 is the independent case. S_n = n sqrt(rho) W + sqrt(1 - rho) sum Z_i.
export function sqrtExperiment({ m, ns, rho, seed }) {
  const rng = mulberry32(seed);
  return ns.map(n => {
    const S0 = new Float64Array(m), Sr = new Float64Array(m);
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += normal(rng);
      const W = normal(rng);
      S0[j] = s;
      Sr[j] = n * Math.sqrt(rho) * W + Math.sqrt(1 - rho) * s;
    }
    const v0 = variance(S0), vr = variance(Sr);
    return { n,
      v0, v0Avg: v0 / n ** 2, v0Sqrt: v0 / n,
      vrAvg: vr / n ** 2, vrAvgTh: rho + (1 - rho) / n,
      vrSqrt: vr / n, vrSqrtTh: 1 + (n - 1) * rho };
  });
}

// Counterexamples on one probability space, U ~ Uniform(0,1).
//  (a) "Typewriter": at level k, X_{k,j} = 1{U in [(j-1)/k, j/k)}, j = 1..k. P(X = 1) = 1/k -> 0 and E X^2 = 1/k -> 0,
//      but on every path exactly one X_{k,j} equals 1 at each level: X does not converge a.s.
//  (b) X_n = n 1{U < 1/n}: converges a.s. to 0 (each path has finitely many non-zero terms), E X_n^2 = n -> infinity.
export function counterexamples({ m, Ks, seed }) {
  const rng = mulberry32(seed);
  const Kmax = Math.max(...Ks);
  const hits = Ks.map(() => 0), nz = Ks.map(() => 0), below = Ks.map(() => 0);
  for (let j = 0; j < m; j++) {
    const U = rng();
    let h = 0, z = 0, c = 0;
    for (let k = 1; k <= Kmax; k++) {
      for (let i = 1; i <= k; i++) if (U >= (i - 1) / k && U < i / k) h++;
      if (U < 1 / k) z++;
      if (k === Ks[c]) {
        hits[c] += h; nz[c] += z; below[c] += U < 1 / k ? 1 : 0;
        c++;
      }
    }
  }
  return Ks.map((K, c) => ({ K, hits: hits[c] / m, nz: nz[c] / m, pNonZero: below[c] / m }));
}

/* =====================================================================
   Part 2: conditional probability, Bayes
   ===================================================================== */

// Diagnostic test (e.g. intrusion alert): P(infected | positive) by Bayes' theorem.
export function bayesTest(prior, sens, spec) {
  const evidence = sens * prior + (1 - spec) * (1 - prior);      // P(+) by total probability
  return { evidence, post: (sens * prior) / evidence };
}

// Posterior after a negative result: P(infected | negative).
export function bayesNegative(prior, sens, spec) {
  const evidence = (1 - sens) * prior + spec * (1 - prior);
  return ((1 - sens) * prior) / evidence;
}

// Monte Carlo check: among simulated positives, the fraction truly infected.
export function simulateTest({ N, prior, sens, spec, seed }) {
  const rng = mulberry32(seed);
  let pos = 0, inf = 0;
  for (let i = 0; i < N; i++) {
    const sick = rng() < prior;
    const positive = sick ? rng() < sens : rng() < 1 - spec;
    if (positive) { pos++; if (sick) inf++; }
  }
  return inf / pos;
}

// Grid posterior for a success probability theta in (0,1): posterior ∝ prior × likelihood.
const G = 20000;
const theta = Float64Array.from({ length: G }, (_, i) => (i + 0.5) / G);

function normalise(w) {
  let s = 0;
  for (const x of w) s += x;
  return w.map(x => x / s);
}

function softmax(lw) {                                   // exp of log-weights, stable, normalised
  let mx = -Infinity;
  for (const x of lw) if (x > mx) mx = x;
  return normalise(lw.map(x => Math.exp(x - mx)));
}

export const betaPrior = (a, b) =>
  softmax(theta.map(t => (a - 1) * Math.log(t) + (b - 1) * Math.log(1 - t)));

export const uniformOn = (lo, hi) => normalise(theta.map(t => (t >= lo && t <= hi ? 1 : 0)));

// Binomial likelihood: k successes in n trials. A prior with zero mass stays at zero.
export const update = (prior, k, n) =>
  softmax(prior.map((p, i) => (p > 0 ? Math.log(p) + k * Math.log(theta[i]) + (n - k) * Math.log(1 - theta[i]) : -Infinity)));

// Posterior mean, equal-tailed 95% credible interval, and mass below 1/2.
export function summarise(p) {
  let m = 0, c = 0, lo = null, hi = null, below = 0;
  for (let i = 0; i < G; i++) {
    m += p[i] * theta[i];
    c += p[i];
    if (lo === null && c >= 0.025) lo = theta[i];
    if (hi === null && c >= 0.975) hi = theta[i];
    if (theta[i] < 0.5) below += p[i];
  }
  return { mean: m, lo, hi, below };
}

export const maxAbsDiff = (p, q) => p.reduce((d, v, i) => Math.max(d, Math.abs(v - q[i])), 0);

/* =====================================================================
   Page (browser only)
   ===================================================================== */

const $ = id => document.getElementById(id);

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

// Wide tables scroll horizontally inside their box; cells never wrap.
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

const f2 = x => x.toFixed(2);
const f3 = x => x.toFixed(3);
const f4 = x => x.toFixed(4);
const sci = x => (x === 0 ? '0' : x.toExponential(2));
const pct = x => `${(100 * x).toFixed(2)}%`;
const ci = s => `[${f3(s.lo)}, ${f3(s.hi)}]`;

function section(out, title, headers, rows, note) {
  out.appendChild(el('h3', title));
  out.appendChild(table(headers, rows));
  if (note) out.appendChild(el('p', note));
}

export function runPart1(out) {
  const eps = 0.1;
  section(out, `A. LLN for Exp(1), ε = ${eps} (m = 1000 paths of length 5000)`,
    ['n', 'P(|X̄<sub>n</sub> − μ| &gt; ε)', 'P(sup<sub>k≥n</sub> |X̄<sub>k</sub> − μ| &gt; ε)',
     'E(X̄<sub>n</sub> − μ)²', 'σ²/n', 'Chebyshev bound σ²/(nε²)'],
    llnExperiment({ m: 1000, ns: [10, 50, 100, 500, 1000, 2000], N: 5000, eps, seed: 11 })
      .map(r => [r.n, f3(r.pProb), f3(r.pSup), sci(r.mse), sci(r.mseTh), f3(r.cheb)]),
    'The supremum is truncated at k = 5000. Column 3 is never smaller than column 2, because a deviation at k = n is one of the events inside the supremum.');

  section(out, 'B. CLT for Exp(1): Z<sub>n</sub> = (S<sub>n</sub> − nμ)/(σ√n) against N(0,1) (m = 5000)',
    ['n', 'KS distance to N(0,1)', 'P(Z<sub>n</sub> ≤ 1)', 'Φ(1)', 'skewness of Z<sub>n</sub>', 'theory 2/√n'],
    cltExperiment({ m: 5000, ns: [1, 2, 5, 30, 200], seed: 21 })
      .map(r => [r.n, f3(r.ks), f3(r.p1), f3(normCdf(1)), f3(r.skew), f3(r.skewTh)]),
    'The simulation noise of the KS distance is about 1/√m ≈ 0.014. The skewness of Exp(1) is 2, so that of Z_n is 2/√n.');

  const ns = [10, 100, 1000, 10000], rho = 0.3;
  const S = sqrtExperiment({ m: 1000, ns, rho, seed: 31 });
  section(out, 'C. Why √n, independent case (normal variables, σ² = 1, m = 1000)',
    ['n', 'Var(S<sub>n</sub>)', 'nσ²', 'Var(S<sub>n</sub>/n)', 'σ²/n', 'Var(S<sub>n</sub>/√n)', 'σ²'],
    S.map(r => [r.n, f2(r.v0), r.n, sci(r.v0Avg), sci(1 / r.n), f3(r.v0Sqrt), '1.000']));

  section(out, `D. Same experiment with correlated variables (Cov(X<sub>i</sub>, X<sub>j</sub>) = ρ = ${rho})`,
    ['n', 'Var(S<sub>n</sub>/n)', 'ρ + (1 − ρ)/n', 'Var(S<sub>n</sub>/√n)', '1 + (n − 1)ρ'],
    S.map(r => [r.n, f4(r.vrAvg), f4(r.vrAvgTh), f2(r.vrSqrt), f2(r.vrSqrtTh)]),
    'With correlation the variance of the mean does not go to 0 and Var(S_n/√n) grows with n: the independent-case scaling no longer works.');

  section(out, 'E. Counterexamples: convergence in probability and in L² without a.s., and a.s. without L² (m = 2000 paths)',
    ['K', 'P(X<sub>K,j</sub> = 1) = E X² = 1/K', '(a) average number of 1s up to level K',
     '(b) P(X<sub>K</sub> ≠ 0)', '(b) E X<sub>K</sub>² = K', '(b) average number of non-zero terms up to K'],
    counterexamples({ m: 2000, Ks: [5, 20, 100], seed: 41 })
      .map(r => [r.K, f3(1 / r.K), f2(r.hits), f3(r.pNonZero), r.K, f2(r.nz)]),
    '(a) The probability and the second moment go to 0, yet every path has exactly one 1 at each level, so the number of 1s grows without bound: no a.s. convergence. ' +
    '(b) Each path has finitely many non-zero terms (a.s. convergence to 0), but E X_n² = n diverges: no L² convergence.');
}

export function runPart2(out) {
  const sens = 0.95, spec = 0.90;
  section(out, `F. Intrusion alert: sensitivity ${sens}, specificity ${spec}`,
    ['Prior P(attack)', 'P(alert) (evidence)', 'Posterior after 1 alert', 'Posterior after 2 alerts',
     'Posterior after alert, then no alert', 'Simulated P(attack | alert)'],
    [0.001, 0.01, 0.1, 0.5].map(pr => {
      const a = bayesTest(pr, sens, spec);
      const b = bayesTest(a.post, sens, spec);
      return [pr, f4(a.evidence), pct(a.post), pct(b.post), pct(bayesNegative(a.post, sens, spec)),
        pct(simulateTest({ N: 500000, prior: pr, sens, spec, seed: 51 }))];
    }),
    'The posterior after the first alert becomes the prior for the second (sequential updating, alerts assumed independent given the state). The last column is a Monte Carlo check with 500000 simulated cases.');

  const priors = [['Flat Beta(1,1)', 1, 1], ['Jeffreys Beta(½,½)', 0.5, 0.5], ['Optimistic Beta(8,2)', 8, 2],
    ['Sceptical Beta(2,8)', 2, 8], ['Strong Beta(50,50)', 50, 50]];
  section(out, 'G. Success rate θ of an attacker: 7 successes in 10 systems, different priors',
    ['Prior', 'Prior mean a/(a+b)', 'MLE k/n', 'Posterior mean (grid)', 'Posterior mean (a+k)/(a+b+n)',
     '95% credible interval', 'Width'],
    priors.map(([name, a, b]) => {
      const s = summarise(update(betaPrior(a, b), 7, 10));
      return [name, f3(a / (a + b)), '0.700', f4(s.mean), f4((a + 7) / (a + b + 10)), ci(s), f3(s.hi - s.lo)];
    }),
    'The grid posterior (prior × likelihood, normalised on 20000 points) matches the closed form Beta(a + k, b + n − k).');

  section(out, 'H. Influence of the prior as the sample grows (70% successes in all rows)',
    ['n', 'k', 'Flat posterior mean', 'Optimistic Beta(8,2)', 'Sceptical Beta(2,8)', '|optimistic − sceptical|'],
    [10, 100, 1000].map(n => {
      const k = 0.7 * n;
      const m = (a, b) => summarise(update(betaPrior(a, b), k, n)).mean;
      return [n, k, f4(m(1, 1)), f4(m(8, 2)), f4(m(2, 8)), f4(Math.abs(m(8, 2) - m(2, 8)))];
    }));

  const flat = betaPrior(1, 1);
  const seq = update(update(flat, 7, 10), 5, 10), all = update(flat, 12, 20);
  const sS = summarise(seq), sA = summarise(all);
  section(out, 'I. Sequential updating: 7/10 then 5/10, against 12/20 at once (flat prior)',
    ['Procedure', 'Posterior mean', '95% credible interval'],
    [['Two batches, posterior reused as prior', f4(sS.mean), ci(sS)], ['One batch of 20', f4(sA.mean), ci(sA)]],
    `Largest difference between the two posterior vectors: ${sci(maxAbsDiff(seq, all))} (rounding only).`);

  const restricted = uniformOn(0.5, 1);
  const rows = [['Flat on [0,1]', flat, 2, 10], ['Uniform on [½,1] (θ &lt; ½ excluded)', restricted, 2, 10],
    ['Flat on [0,1]', flat, 200, 1000], ['Uniform on [½,1] (θ &lt; ½ excluded)', restricted, 200, 1000]];
  section(out, 'J. Limitation: a prior with zero mass cannot be corrected by the data (20% observed successes)',
    ['Prior', 'k / n', 'MLE', 'Posterior mean', 'P(θ &lt; ½ | data)', '95% credible interval'],
    rows.map(([name, pr, k, n]) => {
      const s = summarise(update(pr, k, n));
      return [name, `${k} / ${n}`, f3(k / n), f4(s.mean), f4(s.below), ci(s)];
    }));
}

export function run() {
  const out1 = $('part1'), out2 = $('part2');
  out1.textContent = '';
  out2.textContent = '';
  runPart1(out1);
  runPart2(out2);
}

export function init() {
  if (!$('run')) return;
  $('run').addEventListener('click', run);   // tables are generated on click
}

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', init);
}