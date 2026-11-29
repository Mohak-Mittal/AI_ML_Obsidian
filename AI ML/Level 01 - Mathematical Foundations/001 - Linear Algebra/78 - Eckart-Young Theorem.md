---
title: "Eckart-Young Theorem"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Eckart-Young Theorem

## 1. What is it?

The **Eckart-Young(-Mirsky) theorem** states that the best rank-$k$ approximation of $A$ in the spectral norm *and* in the Frobenius norm (indeed in any unitarily invariant norm) is the truncated SVD $A_k=\sum_{i=1}^k\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$, with errors
$$\min_{\operatorname{rank}B\le k}\|A-B\|_2=\sigma_{k+1},\qquad\min_{\operatorname{rank}B\le k}\|A-B\|_F=\sqrt{\sigma_{k+1}^2+\dots+\sigma_r^2}.$$

Intuition: no rank-$k$ matrix can be closer to $A$ than the one that keeps the $k$ strongest singular directions.

## 2. Why does it exist?

It is the mathematical justification for PCA, truncated SVD, latent semantic analysis, image compression and low-rank adaptation. It converts "find the best low-dimensional representation" into a closed-form answer and quantifies the price of compression through the discarded singular values.

## 3. When should I use it?

- Justifying PCA as the best linear dimension reduction (minimum reconstruction error).
- Deciding compression levels from the singular value tail.
- Error bounds for low-rank model compression.
- Theoretical analysis of matrix completion/denoising.

## 4. How does it work?

**Proof idea (spectral norm)**: any $B$ of rank $\le k$ has a null space of dimension $\ge n-k$, which must intersect the $(k+1)$-dimensional span of the top $k+1$ right singular vectors in a nonzero unit vector $\mathbf{z}$. Then $\|(A-B)\mathbf{z}\|=\|A\mathbf{z}\|\ge\sigma_{k+1}$, so $\|A-B\|_2\ge\sigma_{k+1}$, achieved by $A_k$.

**PCA link**: for centered data matrix $X$, the best rank-$k$ reconstruction in squared error is the projection onto the top-$k$ principal components.

**Non-uniqueness**: if $\sigma_k=\sigma_{k+1}$ the optimal $A_k$ is not unique.

## 5. Syntax, rules and mathematics

- $\|A-A_k\|_2=\sigma_{k+1}$; $\|A-A_k\|_F^2=\sum_{i>k}\sigma_i^2$.
- Holds for all unitarily invariant norms (Mirsky).
- Distance to the nearest rank-deficient matrix: $\sigma_{\min}$ (for square $A$).
- Nuclear-norm version: $\|A-A_k\|_*=\sum_{i>k}\sigma_i$.
- Fails for non-unitarily-invariant constraints (nonnegativity, sparsity): then the problem is NP-hard in general.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

No parameters except $k$. Compute the error without forming $A_k$: use the tail of the singular values.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
A = rng.normal(size=(30, 20)) @ np.diag(np.linspace(3, 0.1, 20))
U, s, Vt = np.linalg.svd(A, full_matrices=False)

for k in (2, 5, 10):
    Ak = (U[:, :k] * s[:k]) @ Vt[:k]
    print(f"k={k:>2}: spectral {np.linalg.norm(A - Ak, 2):.5f} = sigma_k+1 {s[k]:.5f} | Frobenius {np.linalg.norm(A - Ak):.5f} = tail {np.sqrt((s[k:] ** 2).sum()):.5f}")

# no random rank-k matrix does better
k = 5; best = np.sqrt((s[k:] ** 2).sum()); worse = 0
for _ in range(2000):
    B = rng.normal(size=(30, k)) @ rng.normal(size=(k, 20))
    # best scaling of a random rank-k matrix as one cheap competitor
    B *= (A * B).sum() / (B * B).sum()
    worse += np.linalg.norm(A - B) >= best
print("random rank-5 competitors never win:", worse == 2000)

# nearest singular matrix distance
S = rng.normal(size=(6, 6)); s6 = np.linalg.svd(S, compute_uv=False)
u6, ss, vt6 = np.linalg.svd(S)
Ssing = S - ss[-1] * np.outer(u6[:, -1], vt6[-1])
print("distance to singular =", np.linalg.norm(S - Ssing, 2).round(6), "= sigma_min", s6[-1].round(6), "| det now ≈", f"{np.linalg.det(Ssing):.1e}")

# PCA reconstruction error equals discarded variance
X = rng.normal(size=(500, 6)) @ np.diag([5, 3, 2, 1, 0.5, 0.1]); Xc = X - X.mean(0)
Ux, sx, Vtx = np.linalg.svd(Xc, full_matrices=False)
k = 3; Xk = Xc @ Vtx[:k].T @ Vtx[:k]
print("PCA error^2 = discarded energy:", np.isclose(np.linalg.norm(Xc - Xk) ** 2, (sx[k:] ** 2).sum()))

# the theorem fails with extra constraints: best nonnegative rank-1 vs SVD rank-1 may differ
Mneg = np.array([[1.0, -1.0], [-1.0, 1.0]]); u2, s2, v2 = np.linalg.svd(Mneg)
print("SVD rank-1 has negative entries:", (s2[0] * np.outer(u2[:, 0], v2[0]) < 0).any())
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Assuming truncated SVD is optimal under constraints like nonnegativity or sparsity.
- Forgetting the centering step for the PCA interpretation.
- Mixing up $\sigma_k$ and $\sigma_{k+1}$ in the spectral error.
- Using squared Frobenius error formulas with unsquared singular values.
- Believing the approximation is unique when singular values tie.

## 9. Edge cases

- If $k\ge\operatorname{rank}A$ the error is 0.
- If singular values are equal at the cut-off, many optimal approximations exist.
- For huge matrices, exact SVD may be replaced by randomized methods (error bounds are probabilistic).
- Complex matrices: same result with the unitary SVD.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — the SVD it relies on
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/63 - Truncated SVD|Truncated SVD]] — truncated SVD realizes the optimum
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]] — the low-rank approximation problem
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/46 - Frobenius Norm|Frobenius Norm]] — Frobenius norm error formula
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/47 - Spectral Norm|Spectral Norm]] — spectral norm error formula
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — distance to singularity equals $\sigma_{\min}$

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
