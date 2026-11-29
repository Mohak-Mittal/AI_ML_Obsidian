---
title: "Tensor Decompositions"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Tensor Decompositions

## 1. What is it?

**Tensor decompositions** factor a higher-order tensor into simpler components, generalizing matrix factorizations (SVD, PCA) to multi-way data. The two classics are:

- **CP (CANDECOMP/PARAFAC)**: a sum of rank-1 tensors, $\mathcal{X}\approx\sum_{r=1}^R\lambda_r\,\mathbf{a}_r\circ\mathbf{b}_r\circ\mathbf{c}_r$.
- **Tucker**: a core tensor multiplied by a factor matrix along each mode, $\mathcal{X}\approx\mathcal{G}\times_1A\times_2B\times_3C$ (a multilinear SVD / HOSVD).

Others: **Tensor Train (TT/MPS)**, tensor ring, block-term decompositions, PARAFAC2.

Intuition: find a small set of latent factors per mode that, combined, reproduce the whole multi-way array.

## 2. Why does it exist?

Matrix decompositions flatten away structure when data has several modes (user $\times$ item $\times$ time, channel $\times$ height $\times$ width, subject $\times$ gene $\times$ condition). Tensor methods compress weights (fully-connected, embedding and convolution layers), extract interpretable multi-way factors, and reduce the curse of dimensionality (storage $O(NIR)$ instead of $I^N$).

## 3. When should I use it?

- Compressing neural-network layers/embeddings (CP, Tucker, TT).
- Topic/component analysis of multi-way data (EEG, hyperspectral, recommender with context).
- Latent variable model estimation (method of moments).
- Quantum-inspired tensor networks.

## 4. How does it work?

**Comparison**
| | CP | Tucker | Tensor Train |
|---|---|---|---|
| structure | sum of $R$ rank-1 tensors | core $\times$ factor matrices | chain of 3-way cores |
| params ($I^N$ tensor) | $NIR$ | $NIR+R^N$ | $NIR^2$ |
| uniqueness | often unique (Kruskal) | not unique (rotations) | gauge freedom |
| fitting | ALS, optimization | HOSVD, HOOI | TT-SVD |
| best-rank approximation | may not exist, NP-hard | exists, no closed form | quasi-optimal via SVD |

**Rank**: tensor rank (CP rank) can exceed all dimensions, is NP-hard to compute and lacks an Eckart-Young theorem; multilinear (Tucker) rank $(R_1,\dots,R_N)$ is the tuple of mode-$n$ unfolding ranks.

## 5. Syntax, rules and mathematics

- Storage: full $\prod I_n$; CP $R\sum I_n$; Tucker $\prod R_n+\sum I_nR_n$.
- Reconstruction error measured in Frobenius norm: $\|\mathcal{X}-\hat{\mathcal{X}}\|_F$.
- HOSVD error bound: $\|\mathcal{X}-\hat{\mathcal{X}}\|_F^2\le\sum_n\sum_{i>R_n}\sigma_i^{(n)2}$; quasi-optimal within $\sqrt N$ of the best.
- Compression by Tucker works well when unfoldings are approximately low rank.
- ALS fits are non-convex: initialization and multiple restarts matter.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Libraries: **TensorLy** (`parafac`, `tucker`, `tensor_train`), `scikit-tensor`, `tntorch`. Hyperparameters: rank(s), number of ALS iterations, tolerance, initialization (`svd` / `random`), nonnegativity or sparsity constraints.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
def unfold(T, m): return np.moveaxis(T, m, 0).reshape(T.shape[m], -1)

# a synthetic tensor with low multilinear rank + noise
I, J, K = 20, 25, 30; r = 3
G = rng.normal(size=(r, r, r)); A, B, C = rng.normal(size=(I, r)), rng.normal(size=(J, r)), rng.normal(size=(K, r))
X = np.einsum('abc,ia,jb,kc->ijk', G, A, B, C); Xn = X + 0.01 * rng.normal(size=X.shape)

# unfolding ranks reveal the multilinear rank
for m in range(3):
    s = np.linalg.svd(unfold(Xn, m), compute_uv=False); print(f"mode-{m + 1} singular values:", s[:5].round(2))

# truncated HOSVD (Tucker)
def hosvd(T, ranks):
    Us = [np.linalg.svd(unfold(T, m), full_matrices=False)[0][:, :ranks[m]] for m in range(T.ndim)]
    core = T
    for m, U in enumerate(Us): core = np.moveaxis(np.tensordot(U.T, np.moveaxis(core, m, 0), axes=(1, 0)), 0, m)
    return core, Us
core, Us = hosvd(Xn, (3, 3, 3))
Xh = np.einsum('abc,ia,jb,kc->ijk', core, *Us)
print("Tucker relative error:", (np.linalg.norm(Xn - Xh) / np.linalg.norm(Xn)).round(4), "| compression:", round(X.size / (core.size + sum(U.size for U in Us)), 1), "x")

# CP storage vs full
R = 5; print("full:", X.size, "| CP rank-5:", R * (I + J + K), "| Tucker (3,3,3):", 27 + 3 * (I + J + K))

# tensor rank can exceed dimensions: the 2x2x2 'W' tensor has border rank 2 but rank 3
W = np.zeros((2, 2, 2)); W[1, 0, 0] = W[0, 1, 0] = W[0, 0, 1] = 1
print("W tensor unfolding ranks:", [np.linalg.matrix_rank(unfold(W, m)) for m in range(3)], "(CP rank is 3 > these)")

# multiway data example: subject x time x sensor with two latent components
t = np.linspace(0, 1, 40)
comp1 = np.outer(rng.uniform(1, 2, 10), np.sin(2 * np.pi * 3 * t))
data = np.einsum('st,c->stc', comp1, rng.normal(size=6)) + np.einsum('st,c->stc', np.outer(rng.uniform(0, 1, 10), np.cos(2 * np.pi * t)), rng.normal(size=6))
print("2-component data, unfolding ranks:", [np.linalg.matrix_rank(unfold(data, m), tol=1e-8) for m in range(3)])
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Treating CP rank like matrix rank (it can exceed dimensions and best low-rank approximations may not exist).
- Using too high a rank and fitting noise.
- Ignoring initialization (ALS local minima).
- Forgetting that Tucker factors are only unique up to rotations.
- Decomposing tensors that are not actually multi-linear in structure.

## 9. Edge cases

- Order-2 tensors: both CP and Tucker reduce to the SVD.
- Degenerate CP solutions (diverging components that cancel).
- Missing entries require weighted/EM variants.
- Nonnegative data may prefer nonnegative CP/Tucker.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/88 - CP Decomposition|CP Decomposition]] — CP decomposition in detail
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/89 - Tucker Decomposition|Tucker Decomposition]] — Tucker decomposition in detail
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/84 - Tensors|Tensors]] — tensors being decomposed
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/85 - Tensor Operations|Tensor Operations]] — mode products used in reconstruction
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD is the matrix special case
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]] — low-rank approximation motivation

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/86 - Einstein Summation|Einstein Summation]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/88 - CP Decomposition|CP Decomposition]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
