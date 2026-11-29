---
title: "Tucker Decomposition"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Tucker Decomposition

## 1. What is it?

The **Tucker decomposition** writes an order-$N$ tensor as a small **core tensor** $\mathcal{G}\in\mathbb{R}^{R_1\times\dots\times R_N}$ multiplied along each mode by a factor matrix: $\mathcal{X}\approx\mathcal{G}\times_1A^{(1)}\times_2A^{(2)}\dots\times_NA^{(N)}$, or $x_{ijk}\approx\sum_{pqr}g_{pqr}a_{ip}b_{jq}c_{kr}$. With orthonormal factors it is the **higher-order SVD (HOSVD)**: the factors are leading left singular vectors of each mode unfolding, and the core holds interactions between components.

Intuition: each mode gets its own low-dimensional basis; the core says how basis vectors in different modes interact. CP is the special case of a diagonal core.

## 2. Why does it exist?

Tucker is flexible, always exists, has a quasi-optimal SVD-based algorithm, and compresses multi-way data when each mode has low-rank structure. It underlies image/video/hyperspectral compression, multilinear PCA, Tucker-based neural-network compression (e.g. compressing conv layers into $1\times1$, $k\times k$, $1\times1$ stages) and knowledge-graph embeddings (TuckER).

## 3. When should I use it?

- Compressing convolution kernels and embedding tables.
- Multilinear dimensionality reduction (video, hyperspectral cubes, face tensors).
- Knowledge-graph link prediction (TuckER).
- Exploring mode-wise structure: reading the core reveals interactions.

## 4. How does it work?

**HOSVD algorithm**: for each mode $n$, compute the SVD of the unfolding $X_{(n)}$ and keep the $R_n$ leading left singular vectors $U^{(n)}$; core $\mathcal{G}=\mathcal{X}\times_1U^{(1)\top}\dots\times_NU^{(N)\top}$.

**HOOI** (higher-order orthogonal iteration) improves the fit: for each mode, project onto the other modes' current subspaces and recompute the SVD; repeat until convergence.

**Error**: $\|\mathcal{X}-\hat{\mathcal{X}}\|_F^2=\|\mathcal{X}\|_F^2-\|\mathcal{G}\|_F^2$ for orthonormal factors; truncated HOSVD is within $\sqrt N$ of optimal.

**Compression ratio**: $\dfrac{\prod I_n}{\prod R_n+\sum I_nR_n}$.

## 5. Syntax, rules and mathematics

- Orthonormal factors $\Rightarrow\|\mathcal{X}\|_F=\|\mathcal{G}\|_F$ (full multilinear rank).
- Core "all-orthogonality" and ordering of mode-$n$ singular values hold for full HOSVD.
- Multilinear rank $(R_1..R_N)$ with $R_n=\operatorname{rank}(X_{(n)})$.
- Non-unique: $(\mathcal{G},A_n)\to(\mathcal{G}\times_nQ,\ A_nQ^{-1})$ for invertible $Q$.
- Storage $\prod R_n+\sum I_nR_n$ (exponential in order through the core; tensor train avoids this).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Hyperparameters: multilinear ranks $(R_1,\dots,R_N)$, HOOI iterations, init. TensorLy: `tensorly.decomposition.tucker(tensor, rank=[r1,r2,r3])`, `partial_tucker` for conv kernels.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
def unfold(T, m): return np.moveaxis(T, m, 0).reshape(T.shape[m], -1)
def mode_prod(T, U, m): return np.moveaxis(np.tensordot(U, np.moveaxis(T, m, 0), axes=(1, 0)), 0, m)

def hosvd(T, ranks):
    Us = [np.linalg.svd(unfold(T, m), full_matrices=False)[0][:, :ranks[m]] for m in range(T.ndim)]
    core = T
    for m, U in enumerate(Us): core = mode_prod(core, U.T, m)
    return core, Us
def reconstruct(core, Us):
    X = core
    for m, U in enumerate(Us): X = mode_prod(X, U, m)
    return X
def hooi(T, ranks, iters=20):
    core, Us = hosvd(T, ranks)
    for _ in range(iters):
        for m in range(T.ndim):
            Y = T
            for n, U in enumerate(Us):
                if n != m: Y = mode_prod(Y, U.T, n)
            Us[m] = np.linalg.svd(unfold(Y, m), full_matrices=False)[0][:, :ranks[m]]
    core = T
    for m, U in enumerate(Us): core = mode_prod(core, U.T, m)
    return core, Us

# smooth 3-way "video": time x height x width
t, h, w = np.linspace(0, 1, 30), np.linspace(0, 1, 40), np.linspace(0, 1, 50)
X = np.sin(2 * np.pi * t)[:, None, None] * np.exp(-((h[:, None] - 0.5) ** 2) / 0.1)[None] * np.cos(3 * w)[None, None, :] \
    + 0.5 * np.cos(4 * np.pi * t)[:, None, None] * h[None, :, None] * w[None, None, :] + 0.02 * rng.normal(size=(30, 40, 50))

for ranks in ((1, 1, 1), (2, 2, 2), (4, 4, 4)):
    core, Us = hosvd(X, ranks); Xh = reconstruct(core, Us)
    comp = X.size / (core.size + sum(U.size for U in Us))
    print(f"ranks {ranks}: rel. error {np.linalg.norm(X - Xh) / np.linalg.norm(X):.4f}, compression {comp:.0f}x")

# error identity for orthonormal factors
core, Us = hosvd(X, (2, 2, 2))
print("error^2 = |X|^2 - |G|^2:", np.isclose(np.linalg.norm(X - reconstruct(core, Us)) ** 2, np.linalg.norm(X) ** 2 - np.linalg.norm(core) ** 2))

# HOOI improves on HOSVD
e1 = np.linalg.norm(X - reconstruct(*hosvd(X, (2, 2, 2)))); e2 = np.linalg.norm(X - reconstruct(*hooi(X, (2, 2, 2))))
print("HOSVD error:", e1.round(4), "| HOOI error:", e2.round(4), "| HOOI <= HOSVD:", e2 <= e1 + 1e-9)

# CP is Tucker with a diagonal core
R = 3; A, B, C = (rng.normal(size=(n, R)) for n in (6, 7, 8))
diag_core = np.zeros((R, R, R)); diag_core[np.arange(R), np.arange(R), np.arange(R)] = 1
print("CP = Tucker with diagonal core:", np.allclose(reconstruct(diag_core, [A, B, C]), np.einsum('ir,jr,kr->ijk', A, B, C)))

# non-uniqueness: rotate factors and core
Q = np.linalg.qr(rng.normal(size=(2, 2)))[0]
core2 = mode_prod(core, Q.T, 0); Us2 = [Us[0] @ Q] + Us[1:]
print("rotated Tucker gives the same tensor:", np.allclose(reconstruct(core, Us), reconstruct(core2, Us2)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using Tucker when the core would be as large as the tensor (no compression in high order).
- Believing factors are unique.
- Forgetting orthonormality when applying error identities.
- Truncating each mode independently without checking the total error.
- Mixing mode ordering conventions between libraries.

## 9. Edge cases

- Order 2: Tucker reduces to the SVD.
- Rank larger than the unfolding rank is useless.
- Sparse/missing data requires specialized algorithms.
- Core size grows as $R^N$, so high-order tensors use tensor-train or hierarchical formats.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/87 - Tensor Decompositions|Tensor Decompositions]] — tensor decompositions overview
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/88 - CP Decomposition|CP Decomposition]] — CP is the diagonal-core special case
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/85 - Tensor Operations|Tensor Operations]] — mode products form the reconstruction
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD of unfoldings computes the factors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]] — low-rank approximation idea
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/84 - Tensors|Tensors]] — unfoldings and tensors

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/88 - CP Decomposition|CP Decomposition]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/90 - Random Matrices|Random Matrices]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
