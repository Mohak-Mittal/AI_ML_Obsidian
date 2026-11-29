---
title: "Low-Rank Approximation"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Low-Rank Approximation

## 1. What is it?

**Low-rank approximation** replaces a matrix $A\in\mathbb{R}^{m\times n}$ with a matrix $\tilde A$ of rank $k\ll\min(m,n)$ that is as close as possible: $\min_{\operatorname{rank}\tilde A\le k}\|A-\tilde A\|$. The best solution (for spectral and Frobenius norms) is the truncated SVD. A rank-$k$ matrix factors as $\tilde A=BC$ with $B\in\mathbb{R}^{m\times k}$, $C\in\mathbb{R}^{k\times n}$, storing $k(m+n)$ numbers instead of $mn$.

Intuition: most real data matrices have a few dominant patterns plus small details; keep the patterns.

## 2. Why does it exist?

Low-rank structure is everywhere: images, text (topics), ratings (taste factors), word embeddings, covariance matrices, and neural network weight updates. It enables compression, denoising, fast matrix-vector products, collaborative filtering, and parameter-efficient fine-tuning (LoRA: $W+BA$ with small rank $r$).

## 3. When should I use it?

- Compression/denoising of images and signals.
- Recommender systems and matrix completion.
- LoRA and low-rank adapters for fine-tuning.
- Speeding up layers: replace $W\in\mathbb{R}^{m\times n}$ by $BC$.

## 4. How does it work?

**Methods**: truncated SVD (optimal); randomized SVD (fast); alternating least squares for factorization with missing data; nonnegative matrix factorization (NMF) when parts must be nonnegative; CUR / interpolative decompositions (use actual rows/columns); pivoted QR.

**Choosing $k$**: energy threshold, scree plot, validation error, noise-floor estimate.

**Cost savings**: matrix-vector product $O(k(m+n))$ vs $O(mn)$; LoRA trains $r(m+n)$ params instead of $mn$ (e.g. $r=8$, $m=n=4096$: 65k vs 16.8M).

**Matrix completion**: if $A$ is low rank and entries are observed at random, minimize $\|\cdot\|_*$ (nuclear norm) subject to matching observed entries.

## 5. Syntax, rules and mathematics

- Rank-$k$ factorization $A\approx BC$, nonunique ($B\to BG$, $C\to G^{-1}C$).
- Optimal error: $\|A-A_k\|_2=\sigma_{k+1}$, $\|A-A_k\|_F^2=\sum_{i>k}\sigma_i^2$.
- Relative error $=\sqrt{\sum_{i>k}\sigma_i^2/\sum\sigma_i^2}$.
- Nuclear norm is the convex envelope of rank on the spectral-norm ball.
- LoRA update: $W'=W+\tfrac\alpha rBA$, $B\in\mathbb{R}^{m\times r}$, $A\in\mathbb{R}^{r\times n}$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Parameters: rank $k$ (or tolerance), regularization for ALS, number of iterations, initialization (SVD-based init often best). Libraries: `numpy.linalg.svd`, `sklearn.decomposition.TruncatedSVD`, `NMF`.

## 7. My practical examples

```python
import numpy as np
from sklearn.decomposition import NMF

rng = np.random.default_rng(0)
# a smooth "image" is nearly low-rank
x = np.linspace(0, 1, 80)
img = np.sin(6 * x)[:, None] * np.cos(4 * x)[None, :] + 0.5 * np.exp(-((x[:, None] - 0.5) ** 2 + (x[None, :] - 0.5) ** 2) / 0.05)
img_noisy = img + 0.05 * rng.normal(size=img.shape)
U, s, Vt = np.linalg.svd(img_noisy, full_matrices=False)
for k in (1, 2, 3, 10):
    Ak = (U[:, :k] * s[:k]) @ Vt[:k]
    print(f"k={k:>2}: error vs clean {np.linalg.norm(Ak - img) / np.linalg.norm(img):.4f} | storage {k * 160 / 6400:.3f} of original")

# alternating least squares for matrix completion
n, m, r = 60, 50, 3
Utrue, Vtrue = rng.normal(size=(n, r)), rng.normal(size=(m, r)); M = Utrue @ Vtrue.T
mask = rng.uniform(size=M.shape) < 0.4
P, Q = rng.normal(size=(n, r)), rng.normal(size=(m, r)); lam = 1e-3
for _ in range(40):
    for i in range(n):
        idx = mask[i]; P[i] = np.linalg.solve(Q[idx].T @ Q[idx] + lam * np.eye(r), Q[idx].T @ M[i, idx])
    for j in range(m):
        idx = mask[:, j]; Q[j] = np.linalg.solve(P[idx].T @ P[idx] + lam * np.eye(r), P[idx].T @ M[idx, j])
print("completion error on unseen entries:", (np.linalg.norm((P @ Q.T - M)[~mask]) / np.linalg.norm(M[~mask])).round(4))

# NMF gives parts-based factors
Vn = np.abs(rng.normal(size=(30, 4))) @ np.abs(rng.normal(size=(4, 20)))
nmf = NMF(n_components=4, init='nndsvda', max_iter=500, random_state=0).fit(Vn)
W = nmf.transform(Vn); H = nmf.components_
print("NMF relative error:", (np.linalg.norm(Vn - W @ H) / np.linalg.norm(Vn)).round(4), "| all nonnegative:", (W >= 0).all() and (H >= 0).all())

# LoRA parameter savings and rank-r update
d_out, d_in, r = 4096, 4096, 8
print("full:", d_out * d_in, "| LoRA:", r * (d_out + d_in), "| ratio:", round(d_out * d_in / (r * (d_out + d_in))))
B = np.zeros((256, 8)); A_ = rng.normal(size=(8, 256)) * 0.01          # B starts at zero: no change at init
print("update rank:", np.linalg.matrix_rank(rng.normal(size=(256, 8)) @ A_))

# fast mat-vec with factors
Bf, Cf = rng.normal(size=(2000, 5)), rng.normal(size=(5, 2000)); v = rng.normal(size=2000)
print("same result:", np.allclose((Bf @ Cf) @ v, Bf @ (Cf @ v)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Picking the rank without looking at the spectrum or validation error.
- Reconstructing the full matrix when only factors are needed.
- Treating missing entries as zeros in SVD-based completion.
- Forgetting that factorizations are not unique (compare products, not factors).
- Using unconstrained SVD when nonnegativity/interpretability is required (use NMF).

## 9. Edge cases

- Exactly low-rank plus noise: the gap in singular values reveals $k$.
- Heavy-tailed spectra (natural data) compress slowly.
- Sparse outliers break low-rank assumptions (use robust PCA).
- Matrix completion needs enough observed entries ($\gtrsim k(m+n)\log$).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD gives the optimum
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/63 - Truncated SVD|Truncated SVD]] — truncated SVD is the algorithm
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/78 - Eckart-Young Theorem|Eckart-Young Theorem]] — Eckart-Young proves optimality
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — rank counts independent directions
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/41 - Outer Product|Outer Product]] — rank-1 outer products are the building blocks
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/87 - Tensor Decompositions|Tensor Decompositions]] — low-rank structure for tensors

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/78 - Eckart-Young Theorem|Eckart-Young Theorem]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
