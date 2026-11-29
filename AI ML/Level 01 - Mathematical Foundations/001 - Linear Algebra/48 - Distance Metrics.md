---
title: "Distance Metrics"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Distance Metrics

## 1. What is it?

A **distance metric** on a set $X$ is a function $d:X\times X\to\mathbb{R}_{\ge0}$ satisfying: (1) $d(\mathbf{x},\mathbf{y})=0\iff\mathbf{x}=\mathbf{y}$; (2) symmetry $d(\mathbf{x},\mathbf{y})=d(\mathbf{y},\mathbf{x})$; (3) the triangle inequality $d(\mathbf{x},\mathbf{z})\le d(\mathbf{x},\mathbf{y})+d(\mathbf{y},\mathbf{z})$. Every norm induces a metric: $d(\mathbf{x},\mathbf{y})=\|\mathbf{x}-\mathbf{y}\|$.

Common ones: Euclidean ($\ell_2$), Manhattan ($\ell_1$), Chebyshev ($\ell_\infty$), Minkowski ($\ell_p$), Hamming (count of differing coordinates), Mahalanobis, cosine distance ($1-\cos\theta$, not a true metric), Jaccard, and divergences like KL (not symmetric, so not metrics).

## 2. Why does it exist?

Distance decides who is a "neighbour": k-NN, k-means, DBSCAN, hierarchical clustering, retrieval, anomaly detection, contrastive and metric learning all depend on it. The right metric injects domain knowledge (text embeddings: cosine; binary features: Hamming/Jaccard; correlated features: Mahalanobis).

## 3. When should I use it?

- k-NN and clustering.
- Retrieval/vector search (cosine or inner product, L2).
- Loss design: contrastive/triplet losses use distances.
- Outlier detection (Mahalanobis).

## 4. How does it work?

For $\mathbf{x}=(0,0)$, $\mathbf{y}=(3,4)$: Euclidean 5, Manhattan 7, Chebyshev 4. Minkowski $d_p=(\sum|x_i-y_i|^p)^{1/p}$.

**Cosine distance** $1-\frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\|\mathbf{y}\|}$ ignores magnitude; for unit vectors it relates to Euclidean via $\|\mathbf{x}-\mathbf{y}\|^2=2-2\cos\theta$. **Hamming** counts mismatches. **Jaccard** $=1-|A\cap B|/|A\cup B|$ for sets.

**Curse of dimensionality**: in high dimensions distances concentrate; nearest and farthest neighbours become nearly equidistant.

## 5. Syntax, rules and mathematics

- Metric axioms as above; pseudo-metric allows $d=0$ for distinct points.
- $\ell_p$ is a metric for $p\ge1$; for $0<p<1$ the triangle inequality fails.
- Squared Euclidean distance is not a metric but is convenient: $\|\mathbf{x}-\mathbf{y}\|^2=\|\mathbf{x}\|^2+\|\mathbf{y}\|^2-2\mathbf{x}\cdot\mathbf{y}$ (fast pairwise computation by matmul).
- Mahalanobis: $\sqrt{(\mathbf{x}-\mathbf{y})^\top\Sigma^{-1}(\mathbf{x}-\mathbf{y})}$.
- Kernel-induced distance: $\sqrt{k(\mathbf{x},\mathbf{x})+k(\mathbf{y},\mathbf{y})-2k(\mathbf{x},\mathbf{y})}$.

**SciPy**: `scipy.spatial.distance.cdist/pdist`, `sklearn.metrics.pairwise_distances`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`cdist(XA, XB, metric='euclidean'|'cityblock'|'chebyshev'|'minkowski'(p=)|'cosine'|'hamming'|'mahalanobis'(VI=))`. `pdist` returns condensed pairwise distances; `squareform` expands them.

## 7. My practical examples

```python
import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform

x, y = np.array([[0.0, 0.0]]), np.array([[3.0, 4.0]])
for m in ('euclidean', 'cityblock', 'chebyshev'):
    print(m, cdist(x, y, m)[0, 0])
print("minkowski p=3:", cdist(x, y, 'minkowski', p=3)[0, 0].round(4))

# fast pairwise squared distances via the dot-product expansion
rng = np.random.default_rng(0)
A, B = rng.normal(size=(5, 3)), rng.normal(size=(4, 3))
D2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
print("expansion matches cdist:", np.allclose(np.sqrt(np.maximum(D2, 0)), cdist(A, B)))

# metric axioms on random points
P = rng.normal(size=(30, 4)); D = squareform(pdist(P))
tri = all(D[i, k] <= D[i, j] + D[j, k] + 1e-12 for i in range(10) for j in range(10) for k in range(10))
print("symmetric:", np.allclose(D, D.T), "| triangle holds:", tri)

# cosine distance is not a metric: triangle inequality can fail
a, b, c = np.array([1.0, 0.0]), np.array([1.0, 1.0]), np.array([0.0, 1.0])
cd = lambda u, v: 1 - u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
print("cos d(a,c)=", cd(a, c), "> d(a,b)+d(b,c)=", cd(a, b) + cd(b, c))

# curse of dimensionality: relative contrast shrinks
for d in (2, 20, 2000):
    X = rng.uniform(size=(500, d)); q = rng.uniform(size=(1, d))
    dist = cdist(q, X)[0]
    print(f"d={d:>4}: (max-min)/min = {(dist.max() - dist.min()) / dist.min():.2f}")

# k-NN with different metrics gives different neighbours
Z = rng.normal(size=(100, 5)) * [1, 1, 1, 10, 10]; q = rng.normal(size=(1, 5)) * [1, 1, 1, 10, 10]
print("NN (euclid):", cdist(q, Z).argmin(), "| NN (cosine):", cdist(q, Z, 'cosine').argmin())
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using Euclidean distance on unscaled features (large-scale features dominate).
- Calling cosine distance a metric.
- Forgetting that squared distance breaks the triangle inequality.
- Ignoring numerical negatives when computing $D^2$ by expansion (clip at 0).
- Using Hamming/Jaccard on continuous data.

## 9. Edge cases

- Identical points: distance 0 and cosine undefined for zero vectors.
- High dimensions: distance concentration; use dimension reduction or cosine/learned metrics.
- Metric on categorical data requires encoding choices.
- Non-Euclidean geometries (hyperbolic) need their own distances.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]] — norms induce distance metrics
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/49 - Cosine Similarity|Cosine Similarity]] — cosine similarity/distance
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/50 - Mahalanobis Distance|Mahalanobis Distance]] — Mahalanobis distance accounts for covariance
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]] — dot products give distances via expansion
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]] — quadratic forms define generalized distances
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/06 - Linear Combinations|Linear Combinations]] — distance to a point from combinations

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/47 - Spectral Norm|Spectral Norm]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/49 - Cosine Similarity|Cosine Similarity]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
