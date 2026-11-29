---
title: "Random Matrices"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Random Matrices

## 1. What is it?

A **random matrix** is a matrix whose entries are random variables. Core models: **Wigner** matrices (symmetric, i.i.d. entries up to symmetry), **Gaussian ensembles** (GOE/GUE), **Wishart** matrices $W=\tfrac1nX^\top X$ (sample covariance of i.i.d. data) and random orthogonal/unitary matrices (Haar measure). **Random matrix theory (RMT)** studies the distribution of their eigenvalues and singular values as dimensions grow. Key universal laws: the **Wigner semicircle** law for symmetric matrices and the **Marchenko-Pastur** law for sample covariances.

Intuition: even though individual entries are random, the *spectrum* of a large random matrix becomes remarkably predictable.

## 2. Why does it exist?

RMT explains behaviour of high-dimensional data and models: sample-covariance eigenvalues are spread out even when the true covariance is the identity (so naive PCA overstates structure), weight initializations (Xavier/He) are chosen to control singular values, signal propagation and gradient explosion in deep networks depend on products of random matrices, random projections (Johnson-Lindenstrauss) compress data, and randomized numerical linear algebra relies on random sketches.

## 3. When should I use it?

- Choosing PCA thresholds above the Marchenko-Pastur edge (noise vs signal).
- Weight initialization and signal propagation analysis.
- Random projections and sketching (randomized SVD, JL).
- Analyzing generalization/double descent in high-dimensional regression.

## 4. How does it work?

**Wigner semicircle**: for symmetric $W$ with entries of variance $\sigma^2/n$, eigenvalues converge to density $\rho(x)=\dfrac1{2\pi\sigma^2}\sqrt{4\sigma^2-x^2}$ on $[-2\sigma,2\sigma]$.

**Marchenko-Pastur**: for $S=\tfrac1nX^\top X$ with $X\in\mathbb{R}^{n\times p}$ i.i.d. variance $\sigma^2$, ratio $\gamma=p/n$, eigenvalues lie in $[\sigma^2(1-\sqrt\gamma)^2,\ \sigma^2(1+\sqrt\gamma)^2]$. When $p\approx n$ the smallest eigenvalues approach 0 (ill-conditioning).

**Singular values of Gaussian matrices**: $\sigma_{\max}\approx\sqrt n+\sqrt p$, $\sigma_{\min}\approx\sqrt n-\sqrt p$. Square Gaussian matrices have $\kappa\sim n$.

**Concentration**: random vectors in high dimension are nearly orthogonal and have almost constant norm.

**Deep nets**: product of $L$ random matrices has singular values spreading exponentially in $L$ unless initialized near orthogonality / with proper variance.

## 5. Syntax, rules and mathematics

- Variance scaling $1/n$ (Xavier: $\operatorname{Var}=2/(n_{in}+n_{out})$, He: $2/n_{in}$).
- JL lemma: $k=O(\varepsilon^{-2}\log N)$ dimensions preserve all pairwise distances within $1\pm\varepsilon$.
- Tracy-Widom law governs fluctuations of the largest eigenvalue.
- BBP transition: a spike in the true covariance is detectable only if it exceeds $1+\sqrt\gamma$.
- Haar orthogonal sampling via QR of a Gaussian matrix with sign correction.

**SciPy**: `scipy.stats.ortho_group`, `scipy.stats.wishart`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Key parameters: dimension $n$, aspect ratio $\gamma=p/n$, entry variance $\sigma^2$, distribution (Gaussian, Rademacher/sub-Gaussian). Universality: many entry distributions give the same limiting spectrum.

## 7. My practical examples

```python
import numpy as np
from scipy.stats import ortho_group

rng = np.random.default_rng(0)

# Wigner semicircle: eigenvalues fill [-2, 2] for variance 1/n
n = 1500; M = rng.normal(size=(n, n)); W = (M + M.T) / np.sqrt(2 * n)
ev = np.linalg.eigvalsh(W)
print("semicircle edges:", ev.min().round(3), ev.max().round(3), "(theory ±2)")
hist, edges = np.histogram(ev, bins=20, range=(-2, 2), density=True)
centers = (edges[:-1] + edges[1:]) / 2; theory = np.sqrt(4 - centers ** 2) / (2 * np.pi)
print("max deviation from semicircle density:", np.abs(hist - theory).max().round(3))

# Marchenko-Pastur: sample covariance of pure noise
nn, p = 2000, 500; gamma = p / nn
X = rng.normal(size=(nn, p)); S = X.T @ X / nn; es = np.linalg.eigvalsh(S)
print(f"MP support [{(1 - np.sqrt(gamma)) ** 2:.3f}, {(1 + np.sqrt(gamma)) ** 2:.3f}] | observed [{es.min():.3f}, {es.max():.3f}]")

# detecting a real spike: BBP threshold 1 + sqrt(gamma)
u = rng.normal(size=p); u /= np.linalg.norm(u); strength = 3.0
Xs = rng.normal(size=(nn, p)) + np.sqrt(strength) * rng.normal(size=(nn, 1)) * u
Ss = Xs.T @ Xs / nn
print("top eigenvalue with spike:", np.linalg.eigvalsh(Ss)[-1].round(3), "(outlier far above MP edge", ((1 + np.sqrt(gamma)) ** 2).round(3), ")")

# singular values of a Gaussian matrix and conditioning
G = rng.normal(size=(1000, 200)); s = np.linalg.svd(G, compute_uv=False)
print("sigma max/min:", s[0].round(2), s[-1].round(2), "| theory ~", (np.sqrt(1000) + np.sqrt(200)).round(2), (np.sqrt(1000) - np.sqrt(200)).round(2))
Sq = rng.normal(size=(500, 500)); print("square Gaussian cond number ~ n:", np.linalg.cond(Sq).round(0))

# product of random matrices: signal propagation with different initializations
def propagate(scale_fn, depth=50, width=256):
    x = rng.normal(size=width)
    for _ in range(depth): x = rng.normal(size=(width, width)) * scale_fn(width) @ x
    return np.linalg.norm(x)
print("norm after 50 layers, too small init:", f"{propagate(lambda n: 0.5 / np.sqrt(n)):.2e}", "| variance 1/n:", f"{propagate(lambda n: 1 / np.sqrt(n)):.2e}", "| too large:", f"{propagate(lambda n: 2 / np.sqrt(n)):.2e}")

# random projection preserves distances (JL)
d, Npts, k = 2000, 50, 400
P = rng.normal(size=(Npts, d)); R = rng.normal(size=(d, k)) / np.sqrt(k); Pr = P @ R
from scipy.spatial.distance import pdist
ratio = pdist(Pr) / pdist(P); print("JL distance ratios range:", ratio.min().round(3), ratio.max().round(3))

# Haar-random orthogonal matrix has all singular values 1
Q = ortho_group.rvs(300, random_state=1); print("Haar orthogonal singular values:", np.linalg.svd(Q, compute_uv=False)[[0, -1]].round(6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using sample-covariance eigenvalues as true variances when $p/n$ is not small.
- Choosing PCA components without comparing to the Marchenko-Pastur noise edge.
- Initializing deep networks with too large or too small variance.
- Assuming a random Gaussian matrix is well-conditioned (square ones are not).
- Forgetting the $1/\sqrt n$ scaling when comparing spectra across sizes.

## 9. Edge cases

- $p>n$: sample covariance has $p-n$ zero eigenvalues (rank $\le n$).
- Heavy-tailed entries break the standard universal laws.
- Finite-size effects: edges fluctuate at scale $n^{-2/3}$ (Tracy-Widom).
- Correlated entries require generalized (e.g. free probability) tools.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — sample covariances are positive semidefinite
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — singular values of random matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — spectral theorem for Wigner matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — Haar orthogonal matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — square Gaussian matrices are ill-conditioned
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/63 - Truncated SVD|Truncated SVD]] — randomized SVD uses random sketching

## 11. My personal notes


## 12. Mastery checklist

- [ ] I understand the concept.
- [ ] I can explain it in my own words.
- [ ] I can write code without copying.
- [ ] I understand its edge cases.
- [ ] I can debug mistakes.
- [ ] I can apply it in a practical problem.

---

## Navigation

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/89 - Tucker Decomposition|Tucker Decomposition]]
- **Next concept:** — (end of topic; next topic: 002 - Calculus and Matrix Calculus)
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
