---
title: "Mahalanobis Distance"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Mahalanobis Distance

## 1. What is it?

The **Mahalanobis distance** of $\mathbf{x}$ from a distribution with mean $\boldsymbol\mu$ and covariance $\Sigma$ is $d_M(\mathbf{x})=\sqrt{(\mathbf{x}-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)}$. Between two points: $d_M(\mathbf{x},\mathbf{y})=\sqrt{(\mathbf{x}-\mathbf{y})^\top\Sigma^{-1}(\mathbf{x}-\mathbf{y})}$.

Intuition: it measures distance in units of standard deviation *taking correlations into account*. Points on the same covariance ellipse have the same Mahalanobis distance; for $\Sigma=I$ it reduces to Euclidean distance. It is Euclidean distance after **whitening** the data.

## 2. Why does it exist?

Euclidean distance ignores feature scales and correlations; Mahalanobis fixes both. It is the basis of multivariate outlier detection, Gaussian discriminant analysis, Hotelling's $T^2$, Kalman-filter gating, metric learning and the exponent of the multivariate normal density: $p(\mathbf{x})\propto\exp(-\tfrac12d_M^2)$.

## 3. When should I use it?

- Outlier/anomaly detection (including out-of-distribution detection in neural embeddings).
- Classification by nearest class-conditional Gaussian (LDA/QDA).
- Gating in tracking filters.
- Learned metrics $M=L^\top L$.

## 4. How does it work?

Example: heights and weights are strongly correlated. A person who is tall but light can be far from the cloud in Mahalanobis terms even if both values are individually normal-ish; Euclidean distance would not notice.

**Whitening view**: with $\Sigma=Q\Lambda Q^\top$, set $\mathbf{z}=\Lambda^{-1/2}Q^\top(\mathbf{x}-\boldsymbol\mu)$; then $d_M(\mathbf{x})=\|\mathbf{z}\|_2$. Compute via Cholesky $\Sigma=LL^\top$: solve $L\mathbf{z}=\mathbf{x}-\boldsymbol\mu$ and $d_M=\|\mathbf{z}\|$.

For $\mathbf{x}\sim\mathcal{N}(\boldsymbol\mu,\Sigma)$ in $d$ dimensions, $d_M^2\sim\chi^2_d$.

## 5. Syntax, rules and mathematics

- Positive definiteness of $\Sigma$ makes $d_M$ a metric.
- Invariant to invertible linear transformations of the data.
- $d_M^2$ is a quadratic form in $\Sigma^{-1}$ (the *precision* matrix).
- Level sets: ellipsoids $\{\mathbf{x}:d_M=c\}$ with axes along eigenvectors of $\Sigma$, lengths $c\sqrt{\lambda_i}$.
- Outlier threshold: $d_M^2>\chi^2_{d,1-\alpha}$.
- Shrinkage estimators (Ledoit-Wolf) when $N\lesssim d$.

**SciPy**: `scipy.spatial.distance.mahalanobis(u, v, VI)` with `VI=inv(Sigma)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Never invert $\Sigma$ directly if $N<d$ (singular): use `sklearn.covariance.LedoitWolf`, a ridge term $\Sigma+\epsilon I$, or the pseudoinverse. Use `np.linalg.solve(L, diff)` after Cholesky for stability.

## 7. My practical examples

```python
import numpy as np
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf

rng = np.random.default_rng(0)
mu = np.array([0.0, 0.0]); Sigma = np.array([[4.0, 3.0], [3.0, 3.0]])
X = rng.multivariate_normal(mu, Sigma, size=2000)

S = np.cov(X.T); VI = np.linalg.inv(S); m = X.mean(0)
p_normal = np.array([2.0, 1.5])         # along the correlation direction
p_odd = np.array([2.0, -1.5])           # against it (same Euclidean norm)
for name, p in (("along ", p_normal), ("against", p_odd)):
    print(name, "Euclid:", np.linalg.norm(p - m).round(3), "| Mahalanobis:", mahalanobis(p, m, VI).round(3))

# whitening view: Euclidean norm after whitening equals Mahalanobis
L = np.linalg.cholesky(S)
z = np.linalg.solve(L, p_odd - m)
print("Cholesky route:", np.linalg.norm(z).round(3))

# outlier detection with the chi-square threshold
d2 = np.einsum('ij,jk,ik->i', X - m, VI, X - m)
thr = chi2.ppf(0.99, df=2)
print("fraction flagged (expected ~1%):", np.mean(d2 > thr).round(4))

# invariance under linear transforms
A = np.array([[2.0, 1.0], [0.0, 3.0]])
XA = X @ A.T; SA = np.cov(XA.T)
dA = mahalanobis(A @ p_odd, A @ m, np.linalg.inv(SA))
print("invariant:", np.isclose(dA, mahalanobis(p_odd, m, VI), atol=1e-6))

# high-dim, few samples: shrinkage keeps the matrix invertible
Xh = rng.normal(size=(30, 60))
print("sample cov rank:", np.linalg.matrix_rank(np.cov(Xh.T)), "of 60")
lw = LedoitWolf().fit(Xh)
print("Ledoit-Wolf cond number:", np.linalg.cond(lw.covariance_).round(1))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Inverting a singular or nearly singular covariance matrix.
- Forgetting to subtract the mean.
- Using the sample covariance of contaminated data (outliers inflate $\Sigma$; use robust estimators like MCD).
- Using $d_M$ (not squared) with the $\chi^2$ threshold.
- Applying Mahalanobis in very high dimensions with few samples without shrinkage.

## 9. Edge cases

- $\Sigma=I$ gives Euclidean; diagonal $\Sigma$ gives standardized Euclidean.
- Zero-variance features make $\Sigma$ singular.
- Class-specific covariances lead to quadratic decision boundaries (QDA).
- Non-Gaussian data: $d_M^2$ no longer follows a $\chi^2$.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — requires a positive definite covariance matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — uses the inverse (precision) matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/48 - Distance Metrics|Distance Metrics]] — a generalized distance metric
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]] — Cholesky factorization for whitening
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]] — a quadratic form
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition gives the ellipsoid axes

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/49 - Cosine Similarity|Cosine Similarity]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/51 - Orthogonality|Orthogonality]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
