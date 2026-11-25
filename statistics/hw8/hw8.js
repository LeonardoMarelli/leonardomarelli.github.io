/*
 * HMWK 8 - Modes of convergence and Bayesian inference
 * Pure JavaScript, no external libraries. All simulations are seeded
 * so that the displayed results are reproducible.
 */

// -----------------------------------------------------------------------------
// Shared helpers
// -----------------------------------------------------------------------------

const $ = (id) => document.getElementById(id);

function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
        a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function exponential(rng) {
    // Exp(1), using inverse transform sampling.
    return -Math.log(1 - rng());
}

function normalGenerator(rng) {
    // Box-Muller transform, returning independent N(0,1) values.
    let spare = null;
    return function () {
        if (spare !== null) {
            const value = spare;
            spare = null;
            return value;
        }
        const u1 = Math.max(rng(), 1e-15);
        const u2 = rng();
        const radius = Math.sqrt(-2 * Math.log(u1));
        const angle = 2 * Math.PI * u2;
        spare = radius * Math.sin(angle);
        return radius * Math.cos(angle);
    };
}

function makeElement(tag, content, className) {
    const node = document.createElement(tag);
    if (content !== undefined && content !== null) {
        node.textContent = String(content);
    }
    if (className) node.className = className;
    return node;
}

function addParagraph(root, content, className) {
    const p = makeElement('p', content, className);
    root.appendChild(p);
    return p;
}

function addHeading(root, text, level = 3) {
    const h = makeElement(`h${level}`, text);
    root.appendChild(h);
    return h;
}

function addTable(root, title, headers, rows, note = null) {
    if (title) addHeading(root, title, 3);

    const wrap = makeElement('div', undefined, 'table-wrap');
    wrap.style.overflowX = 'auto';

    const table = makeElement('table');
    table.style.fontSize = '0.86rem';
    table.style.borderCollapse = 'collapse';

    const thead = makeElement('thead');
    const headerRow = makeElement('tr');

    headers.forEach((header) => {
        const th = makeElement('th', header);
        th.style.padding = '7px 9px';
        th.style.whiteSpace = 'nowrap';
        headerRow.appendChild(th);
    });

    thead.appendChild(headerRow);
    table.appendChild(thead);

    const tbody = makeElement('tbody');

    rows.forEach((row) => {
        const tr = makeElement('tr');

        row.forEach((cell) => {
            const td = makeElement('td', cell);
            td.style.padding = '6px 9px';
            td.style.whiteSpace = 'nowrap';
            tr.appendChild(td);
        });

        tbody.appendChild(tr);
    });

    table.appendChild(tbody);
    wrap.appendChild(table);
    root.appendChild(wrap);

    if (note) addParagraph(root, note, 'table-note');

    return table;
}

const fmt = (x, digits = 3) => Number(x).toFixed(digits);
const fmtPct = (x, digits = 1) => `${(100 * x).toFixed(digits)}%`;
const fmtSci = (x, digits = 2) => Number(x).toExponential(digits);

function sampleVarianceFromSums(sum, sumSq, count) {
    return (sumSq - (sum * sum) / count) / (count - 1);
}


// -----------------------------------------------------------------------------
// Part 1: modes of convergence, LLN, CLT and sqrt(n)
// -----------------------------------------------------------------------------


function simulateLLNTable() {

    // X_i ~ Exp(1): mean = 1, variance = 1.
    const rng = mulberry32(8108);

    const sampleSize = 6000;
    const maxN = 1000;
    const eps = 0.1;

    const ns = [10, 20, 50, 100, 200, 500, 1000];

    const mseSums = Array(ns.length).fill(0);
    const pointwiseExceed = Array(ns.length).fill(0);
    const tailExceed = Array(ns.length).fill(0);

    for (let path = 0; path < sampleSize; path++) {

        let sum = 0;
        let nextNIndex = 0;
        let recordIndex = 0;

        const tailBad = Array(ns.length).fill(false);

        for (let n = 1; n <= maxN; n++) {

            sum += exponential(rng);

            const deviation = Math.abs(sum / n - 1);

            while (nextNIndex < ns.length && ns[nextNIndex] <= n) {
                nextNIndex++;
            }

            if (deviation > eps) {
                for (let j = 0; j < nextNIndex; j++) {
                    tailBad[j] = true;
                }
            }

            // Record pointwise quantities at the requested n values.
            if (recordIndex < ns.length && n === ns[recordIndex]) {

                const error = sum / n - 1;

                mseSums[recordIndex] += error * error;

                if (Math.abs(error) > eps) {
                    pointwiseExceed[recordIndex]++;
                }

                recordIndex++;
            }
        }

        for (let j = 0; j < ns.length; j++) {
            if (tailBad[j]) tailExceed[j]++;
        }
    }

    return ns.map((n, i) => ({
        n,
        empiricalMSE: mseSums[i] / sampleSize,
        theoreticalMSE: 1 / n,
        pointwise: pointwiseExceed[i] / sampleSize,
        chebyshev: Math.min(1, 1 / (n * eps * eps)),
        tail: tailExceed[i] / sampleSize
    }));
}


// -----------------------------------------------------------------------------
// Normal distribution helpers
// -----------------------------------------------------------------------------

function erfApprox(x) {

    // Abramowitz-Stegun approximation.
    const sign = x < 0 ? -1 : 1;
    const z = Math.abs(x);

    const t = 1 / (1 + 0.3275911 * z);

    const poly =
        (((((1.061405429 * t - 1.453152027) * t)
            + 1.421413741) * t
            - 0.284496736) * t
            + 0.254829592) * t;

    return sign * (1 - poly * Math.exp(-z * z));
}

function standardNormalCDF(x) {
    return 0.5 * (1 + erfApprox(x / Math.SQRT2));
}


// -----------------------------------------------------------------------------
// CLT simulation
// -----------------------------------------------------------------------------

function simulateCLTTable() {

    const rng = mulberry32(8208);

    const sampleSize = 8000;
    const ns = [1, 2, 5, 10, 30, 100, 200];

    const rows = [];

    for (const n of ns) {

        const zValues = new Array(sampleSize);
        let pCount = 0;

        for (let path = 0; path < sampleSize; path++) {

            let sum = 0;

            for (let j = 0; j < n; j++) {
                sum += exponential(rng);
            }

            const z = (sum - n) / Math.sqrt(n);

            zValues[path] = z;

            if (z <= 1) pCount++;
        }

        let mean = 0;

        for (const z of zValues) {
            mean += z;
        }

        mean /= sampleSize;

        let m2 = 0;
        let m3 = 0;

        for (const z of zValues) {

            const d = z - mean;

            m2 += d * d;
            m3 += d * d * d;
        }

        m2 /= sampleSize;
        m3 /= sampleSize;

        const skewness = m3 / Math.pow(m2, 1.5);

        zValues.sort((a, b) => a - b);

        let dPlus = 0;
        let dMinus = 0;

        for (let i = 0; i < sampleSize; i++) {

            const cdf = standardNormalCDF(zValues[i]);

            dPlus = Math.max(
                dPlus,
                (i + 1) / sampleSize - cdf
            );

            dMinus = Math.max(
                dMinus,
                cdf - i / sampleSize
            );
        }

        rows.push({
            n,
            ks: Math.max(dPlus, dMinus),
            skewness,
            theoreticalSkewness: 2 / Math.sqrt(n),
            probability: pCount / sampleSize,
            normalProbability: standardNormalCDF(1)
        });
    }

    return rows;
}


// -----------------------------------------------------------------------------
// Variance scaling: independent and dependent observations
// -----------------------------------------------------------------------------

function simulateVarianceScaling(independent = true) {

    const rho = 0.3;

    const rng = mulberry32(independent ? 8308 : 8408);
    const normal = normalGenerator(rng);

    const sampleSize = 1000;
    const ns = [1, 10, 100, 1000, 10000];

    return ns.map((n) => {

        const varianceOfSum = independent
            ? n
            : n * (1 + (n - 1) * rho);

        let sumRoot = 0;
        let sumSqRoot = 0;

        let sumMean = 0;
        let sumSqMean = 0;

        for (let path = 0; path < sampleSize; path++) {

            const sum = Math.sqrt(varianceOfSum) * normal();

            const scaledSum = sum / Math.sqrt(n);
            const sampleMean = sum / n;

            sumRoot += scaledSum;
            sumSqRoot += scaledSum * scaledSum;

            sumMean += sampleMean;
            sumSqMean += sampleMean * sampleMean;
        }

        const empiricalRoot = sampleVarianceFromSums(
            sumRoot,
            sumSqRoot,
            sampleSize
        );

        const empiricalMean = sampleVarianceFromSums(
            sumMean,
            sumSqMean,
            sampleSize
        );

        const theoreticalRoot = independent
            ? 1
            : 1 + (n - 1) * rho;

        const theoreticalMean = independent
            ? 1 / n
            : rho + (1 - rho) / n;

        return {
            n,
            empiricalRoot,
            theoreticalRoot,
            empiricalMean,
            theoreticalMean
        };
    });
}


// -----------------------------------------------------------------------------
// Generate convergence tables
// -----------------------------------------------------------------------------

function addConvergenceTables(root) {

    // TABLE A
    addHeading(root, 'Table A. Weak LLN and the tail of a sample path');

    addParagraph(
        root,
        'Simulation: 6,000 independent paths, Xᵢ ~ Exp(1), μ = 1, σ² = 1, ε = 0.1. ' +
        'The final column estimates the probability of at least one deviation after n ' +
        'and up to the simulation horizon k = 1,000.'
    );

    const aRows = simulateLLNTable();

    addTable(
        root,
        null,
        [
            'n',
            'Empirical MSE',
            'Theory σ²/n',
            'P(|X̄ₙ−μ| > 0.1)',
            'Chebyshev bound',
            'P(any deviation for n ≤ k ≤ 1,000)'
        ],
        aRows.map(r => [
            r.n,
            fmt(r.empiricalMSE, 4),
            fmt(r.theoreticalMSE, 4),
            fmt(r.pointwise, 3),
            fmt(r.chebyshev, 3),
            fmt(r.tail, 3)
        ]),
        'The final column is a finite-horizon estimate, not the exact infinite-tail probability. ' +
        'It is necessarily no larger than the corresponding infinite-horizon probability.'
    );


    // TABLE B
    addHeading(root, 'Table B. CLT for a skewed population');

    addParagraph(
        root,
        'Simulation: 8,000 independent samples from Exp(1). Zₙ = (ΣXᵢ − n)/√n. ' +
        'The Kolmogorov–Smirnov distance compares the empirical distribution of Zₙ with N(0,1).'
    );

    const bRows = simulateCLTTable();

    addTable(
        root,
        null,
        [
            'n',
            'KS distance to N(0,1)',
            'Empirical skewness',
            'Theoretical skewness 2/√n',
            'P(Zₙ ≤ 1)',
            'Φ(1)'
        ],
        bRows.map(r => [
            r.n,
            fmt(r.ks, 3),
            fmt(r.skewness, 3),
            fmt(r.theoreticalSkewness, 3),
            fmt(r.probability, 3),
            fmt(r.normalProbability, 3)
        ])
    );


    // TABLE C
    addHeading(root, 'Table C. Variance scaling under independence');

    addParagraph(
        root,
        'For each n, 1,000 values of Sₙ are drawn directly from its exact N(0,n) ' +
        'distribution; variances are estimated across draws.'
    );

    const cRows = simulateVarianceScaling(true);

    addTable(
        root,
        null,
        [
            'n',
            'Empirical Var(Sₙ/√n)',
            'Theory',
            'Empirical Var(Sₙ/n)',
            'Theory'
        ],
        cRows.map(r => [
            r.n,
            fmt(r.empiricalRoot, 3),
            fmt(r.theoreticalRoot, 3),
            fmt(r.empiricalMean, 5),
            fmt(r.theoreticalMean, 5)
        ])
    );


    // TABLE D
    addHeading(root, 'Table D. What changes with positive dependence?');

    addParagraph(
        root,
        'Simulation: 1,000 paths with equicorrelation ρ = 0.3. ' +
        'Each observation is Xᵢ = √ρ Z₀ + √(1−ρ) Zᵢ, ' +
        'with independent standard normal Z₀, Z₁, … .'
    );

    const dRows = simulateVarianceScaling(false);

    addTable(
        root,
        null,
        [
            'n',
            'Empirical Var(Sₙ/√n)',
            'Theory 1+(n−1)ρ',
            'Empirical Var(Sₙ/n)',
            'Theory ρ+(1−ρ)/n'
        ],
        dRows.map(r => [
            r.n,
            fmt(r.empiricalRoot, 2),
            fmt(r.theoreticalRoot, 2),
            fmt(r.empiricalMean, 4),
            fmt(r.theoreticalMean, 4)
        ])
    );


    // TABLE E
    addHeading(root, 'Table E. Two counterexamples separating convergence modes');

    const levels = [1, 2, 5, 10, 20, 50, 100];

    let harmonic = 0;
    let previousLevel = 0;

    const eRows = levels.map((k) => {

        for (let j = previousLevel + 1; j <= k; j++) {
            harmonic += 1 / j;
        }

        previousLevel = k;

        return [
            k,
            fmt(1 / k, 4),
            fmt(1 / k, 4),
            k,
            fmt(1 / k, 4),
            fmt(k, 2),
            fmt(harmonic, 3)
        ];
    });

    addTable(
        root,
        null,
        [
            'Level k',
            'Typewriter P(X=1)',
            'Typewriter E(X²)',
            'Ones per path through level k',
            'Sparse P(Xₖ≠0)',
            'Sparse E(Xₖ²)',
            'Expected nonzero terms through k'
        ],
        eRows,
        'Typewriter sequence: at level k, each of k interval indicators has probability 1/k, ' +
        'but every point belongs to one interval at every level. Sparse sequence: ' +
        'Xₖ = k·1{U < 1/k}; it tends to 0 almost surely, while E(Xₖ²) = k.'
    );
}


// -----------------------------------------------------------------------------
// Part 2: Bayes' theorem and Bayesian inference
// -----------------------------------------------------------------------------


// Log Gamma function: Lanczos approximation.

function logGamma(z) {

    const coefficients = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    ];

    if (z < 0.5) {
        return Math.log(Math.PI)
            - Math.log(Math.sin(Math.PI * z))
            - logGamma(1 - z);
    }

    z -= 1;

    let x = coefficients[0];

    for (let i = 1; i < coefficients.length; i++) {
        x += coefficients[i] / (z + i);
    }

    const t = z + 7.5;

    return 0.5 * Math.log(2 * Math.PI)
        + (z + 0.5) * Math.log(t)
        - t
        + Math.log(x);
}


// -----------------------------------------------------------------------------
// Beta distribution numerical functions
// -----------------------------------------------------------------------------

function betaContinuedFraction(a, b, x) {

    const maxIterations = 300;
    const epsilon = 3e-14;
    const tiny = 1e-300;

    const qab = a + b;
    const qap = a + 1;
    const qam = a - 1;

    let c = 1;

    let d = 1 - qab * x / qap;

    if (Math.abs(d) < tiny) d = tiny;

    d = 1 / d;

    let h = d;

    for (let m = 1; m <= maxIterations; m++) {

        const m2 = 2 * m;

        let aa = m * (b - m) * x /
            ((qam + m2) * (a + m2));

        d = 1 + aa * d;

        if (Math.abs(d) < tiny) d = tiny;

        c = 1 + aa / c;

        if (Math.abs(c) < tiny) c = tiny;

        d = 1 / d;

        h *= d * c;

        aa = -(a + m) * (qab + m) * x /
            ((a + m2) * (qap + m2));

        d = 1 + aa * d;

        if (Math.abs(d) < tiny) d = tiny;

        c = 1 + aa / c;

        if (Math.abs(c) < tiny) c = tiny;

        d = 1 / d;

        const delta = d * c;

        h *= delta;

        if (Math.abs(delta - 1) < epsilon) break;
    }

    return h;
}


function regularizedBeta(x, a, b) {

    if (x <= 0) return 0;
    if (x >= 1) return 1;

    const logBt =
        logGamma(a + b)
        - logGamma(a)
        - logGamma(b)
        + a * Math.log(x)
        + b * Math.log1p(-x);

    const bt = Math.exp(logBt);

    if (x < (a + 1) / (a + b + 2)) {

        return bt * betaContinuedFraction(a, b, x) / a;
    }

    return 1 - bt * betaContinuedFraction(b, a, 1 - x) / b;
}


// Find quantiles of a Beta distribution using bisection.

function betaQuantile(probability, a, b) {

    let low = 0;
    let high = 1;

    for (let i = 0; i < 65; i++) {

        const mid = (low + high) / 2;

        if (regularizedBeta(mid, a, b) < probability) {
            low = mid;
        } else {
            high = mid;
        }
    }

    return (low + high) / 2;
}


// Numerical posterior mean using a grid.

function betaPosteriorGridMean(
    a,
    b,
    successes,
    trials,
    gridSize = 12000
) {

    const alpha = a + successes;
    const beta = b + trials - successes;

    let total = 0;
    let weighted = 0;

    // Midpoint grid avoids endpoint singularities for some Beta densities.

    for (let i = 0; i < gridSize; i++) {

        const theta = (i + 0.5) / gridSize;

        const logWeight =
            (alpha - 1) * Math.log(theta)
            + (beta - 1) * Math.log1p(-theta);

        const weight = Math.exp(logWeight);

        total += weight;
        weighted += theta * weight;
    }

    return weighted / total;
}


// -----------------------------------------------------------------------------
// Truncated prior: uniform distribution on [0.5, 1]
// -----------------------------------------------------------------------------

function truncatedUniformPosteriorMean(
    successes,
    trials,
    lower = 0.5,
    gridIntervals = 120000
) {

    const failures = trials - successes;

    const logLikelihood = (theta) => {

        if (theta <= 0 || theta >= 1) return -Infinity;

        return successes * Math.log(theta)
            + failures * Math.log1p(-theta);
    };

    let maxLog = -Infinity;

    for (let i = 0; i <= gridIntervals; i++) {

        const theta = lower
            + (1 - lower) * i / gridIntervals;

        maxLog = Math.max(maxLog, logLikelihood(theta));
    }

    let total = 0;
    let weighted = 0;

    for (let i = 0; i <= gridIntervals; i++) {

        const theta = lower
            + (1 - lower) * i / gridIntervals;

        const w = Math.exp(logLikelihood(theta) - maxLog);

        // Trapezoid endpoint weights.

        const adjusted =
            (i === 0 || i === gridIntervals)
                ? 0.5 * w
                : w;

        total += adjusted;
        weighted += theta * adjusted;
    }

    return weighted / total;
}


// -----------------------------------------------------------------------------
// Monte Carlo verification of Bayes' theorem
// -----------------------------------------------------------------------------

function simulateOneAlertPosterior() {

    const rng = mulberry32(8508);

    const trials = 500000;
    const prior = 0.01;

    const sensitivity = 0.95;
    const falsePositiveRate = 0.10;

    let alerts = 0;
    let trueAlerts = 0;

    for (let i = 0; i < trials; i++) {

        const isAttack = rng() < prior;

        const alert = rng() <
            (isAttack ? sensitivity : falsePositiveRate);

        if (alert) {

            alerts++;

            if (isAttack) {
                trueAlerts++;
            }
        }
    }

    return trueAlerts / alerts;
}


// -----------------------------------------------------------------------------
// Generate Bayesian tables
// -----------------------------------------------------------------------------

function addBayesianTables(root) {

    const sensitivity = 0.95;
    const falsePositive = 0.10;

    const priors = [0.001, 0.01, 0.10, 0.50];

    const posteriorAfterAlerts = (prior, numberOfAlerts) => {

        const numerator =
            prior * Math.pow(sensitivity, numberOfAlerts);

        const denominator =
            numerator
            + (1 - prior) * Math.pow(falsePositive, numberOfAlerts);

        return numerator / denominator;
    };


    // TABLE F
    addHeading(root, 'Table F. Base rates and the effect of evidence');

    addParagraph(
        root,
        'A security detector has sensitivity P(alert | attack) = 0.95 and false-positive rate ' +
        'P(alert | no attack) = 0.10. The two alerts are assumed conditionally independent ' +
        'given the true state.'
    );

    const fRows = priors.map((prior) => [

        fmtPct(prior, 1),

        fmtPct(posteriorAfterAlerts(prior, 1), 2),

        fmtPct(posteriorAfterAlerts(prior, 2), 2)
    ]);

    addTable(
        root,
        null,
        [
            'Prior P(attack)',
            'Posterior after 1 alert',
            'Posterior after 2 independent alerts'
        ],
        fRows
    );


    const mc = simulateOneAlertPosterior();

    addParagraph(
        root,
        `Monte Carlo check for the 1% prior (500,000 simulated systems): ` +
        `${(100 * mc).toFixed(2)}% attacks among alerted systems; ` +
        `Bayes' formula gives ${(100 * posteriorAfterAlerts(0.01, 1)).toFixed(2)}%.`
    );


    // TABLE G
    addHeading(root, 'Table G. Beta prior, Binomial likelihood and posterior');

    addParagraph(
        root,
        'Data: 7 successes in 10 independent Bernoulli trials. For an unknown ' +
        'success probability θ, the likelihood is proportional to θ⁷(1−θ)³. ' +
        'A Beta(a,b) prior gives a Beta(a+7,b+3) posterior.'
    );

    const betaPriors = [

        {
            label: 'Flat Beta(1,1)',
            a: 1,
            b: 1
        },

        {
            label: 'Optimistic Beta(5,1)',
            a: 5,
            b: 1
        },

        {
            label: 'Sceptical Beta(2,8)',
            a: 2,
            b: 8
        },

        {
            label: 'Strong Beta(50,50)',
            a: 50,
            b: 50
        }
    ];

    const gRows = betaPriors.map(({ label, a, b }) => {

        const alpha = a + 7;
        const beta = b + 3;

        const mean = alpha / (alpha + beta);

        const lower = betaQuantile(
            0.025,
            alpha,
            beta
        );

        const upper = betaQuantile(
            0.975,
            alpha,
            beta
        );

        const gridMean = betaPosteriorGridMean(
            a,
            b,
            7,
            10
        );

        return [
            label,
            `Beta(${alpha},${beta})`,
            fmt(mean, 4),
            `[${fmt(lower, 3)}, ${fmt(upper, 3)}]`,
            fmt(gridMean, 4),
            '0.700'
        ];
    });

    addTable(
        root,
        null,
        [
            'Prior',
            'Posterior',
            'Posterior mean',
            '95% credible interval',
            'Grid mean',
            'MLE'
        ],
        gRows,
        'The grid mean is a numerical check of the closed-form Beta posterior. ' +
        'A 95% credible interval contains 95% posterior probability; it is not the ' +
        'same interpretation as a frequentist confidence interval.'
    );


    // TABLE H
    addHeading(root, 'Table H. The influence of the prior as the sample grows');

    const hRows = [10, 100, 1000].map((n) => {

        const k = 0.7 * n;

        const optimistic = (5 + k) / (6 + n);

        const sceptical = (2 + k) / (10 + n);

        return [
            n,
            k,
            fmt(optimistic, 4),
            fmt(sceptical, 4),
            fmt(optimistic - sceptical, 4)
        ];
    });

    addTable(
        root,
        null,
        [
            'Trials n',
            'Successes k',
            'Posterior mean: Beta(5,1)',
            'Posterior mean: Beta(2,8)',
            'Absolute gap'
        ],
        hRows,
        'The observed success rate is 70% at every sample size. As n grows, ' +
        'the two posterior means approach 70% and the prior influence becomes smaller.'
    );


    // TABLE I
    addHeading(root, 'Table I. Sequential updating');

    addParagraph(
        root,
        'Start with Beta(1,1). The first batch contains 6 successes in 10 trials; ' +
        'the second batch contains 7 successes in 10 trials.'
    );

    addTable(
        root,
        null,
        [
            'Update',
            'Successes / trials',
            'Posterior distribution',
            'Posterior mean'
        ],
        [
            [
                'Prior',
                '—',
                'Beta(1,1)',
                fmt(1 / 2, 4)
            ],
            [
                'After batch 1',
                '6 / 10',
                'Beta(7,5)',
                fmt(7 / 12, 4)
            ],
            [
                'After batch 2',
                '7 / 10',
                'Beta(14,8)',
                fmt(14 / 22, 4)
            ],
            [
                'All data at once',
                '13 / 20',
                'Beta(14,8)',
                fmt(14 / 22, 4)
            ]
        ],
        'The sequential and one-step updates are identical because the two Binomial ' +
        'likelihoods multiply, adding successes and failures.'
    );


    // TABLE J
    addHeading(
        root,
        'Table J. A prior with zero probability cannot be repaired by the data'
    );

    const datasets = [

        {
            label: '2 successes / 10',
            k: 2,
            n: 10
        },

        {
            label: '200 successes / 1,000',
            k: 200,
            n: 1000
        }
    ];

    const jRows = [];

    for (const data of datasets) {

        const alpha = data.k + 1;
        const beta = data.n - data.k + 1;

        const flatMean = alpha / (alpha + beta);

        const flatProbability = regularizedBeta(
            0.5,
            alpha,
            beta
        );

        jRows.push([
            data.label,
            'Flat Beta(1,1)',
            fmt(flatMean, 4),
            fmt(flatProbability, 4),
            '[0,1]'
        ]);

        const truncatedMean = truncatedUniformPosteriorMean(
            data.k,
            data.n,
            0.5
        );

        jRows.push([
            data.label,
            'Uniform on [0.5,1]',
            fmt(truncatedMean, 4),
            '0.0000',
            '[0.5,1]'
        ]);
    }

    addTable(
        root,
        null,
        [
            'Data',
            'Prior',
            'Posterior mean',
            'P(θ < 0.5 | data)',
            'Posterior support'
        ],
        jRows,
        'Under the truncated prior, θ < 0.5 has prior probability zero, ' +
        'so its posterior probability must remain zero regardless of the data. ' +
        'With 200/1,000 successes, the likelihood strongly favours θ ≈ 0.2, ' +
        'but the truncated prior can only concentrate just above 0.5.'
    );
}


// -----------------------------------------------------------------------------
// Page entry point
// -----------------------------------------------------------------------------

function runHomework() {

    const part1 = $('part1');
    const part2 = $('part2');

    if (!part1 || !part2) return;

    part1.textContent = '';
    part2.textContent = '';

    const button = $('run');

    if (button) button.disabled = true;

    try {

        addConvergenceTables(part1);

        addBayesianTables(part2);

    } catch (error) {

        console.error(error);

        addParagraph(
            part1,
            `An error occurred while generating the results: ${error.message}`
        );

    } finally {

        if (button) button.disabled = false;
    }
}


function initHomework() {

    const button = $('run');

    if (!button) return;

    button.addEventListener('click', runHomework);
}


if (typeof document !== 'undefined') {

    if (document.readyState === 'loading') {

        document.addEventListener(
            'DOMContentLoaded',
            initHomework
        );

    } else {

        initHomework();
    }
}