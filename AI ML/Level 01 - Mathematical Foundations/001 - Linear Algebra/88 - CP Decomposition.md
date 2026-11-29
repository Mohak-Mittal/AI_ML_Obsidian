---
title: "CP Decomposition"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# CP Decomposition

## 1. What is it?

The **CP (CANDECOMP/PARAFAC) decomposition** writes a tensor as a sum of $R$ rank-1 tensors: $\mathcal{X}\approx\sum_{r=1}^R\lambda_r\,\mathbf{a}_r\circ\mathbf{b}_r\circ\mathbf{c}_r$, i.e. $x_{ijk}\approx\sum_r\lambda_ra_{ir}b_{jr}c_{kr}$. With factor matrices $A=[\mathbf{a}_1..\mathbf{a}_R]$, $B$, $C$ this is $\mathcal{X}\approx[\![\boldsymbol\lambda;A,B,C]\!]$. The smallest $R$ giving an exact decomposition is the **tensor rank**.

Intuition: each rank-1 term is one latent "component" with a profile along every mode; the data is a weighted sum of such components.

## 2. Why does it exist?

CP is the most direct generalization of matrix factorization to multi-way arrays and is **essentially unique** under mild conditions (Kruskal), unlike matrix factorization, which has rotational freedom. That makes components interpretable: signals in neuroscience, chemometrics (fluorescence spectroscopy), recommender systems with context, and parameter-efficient model compression.

## 3. When should I use it?

- Interpretable multi-way component analysis (EEG, fluorescence, social networks).
- Compressing layers: replace a $K\times K\times C_{\text{in}}\times C_{\text{out}}$ kernel by $R$ separable parts.
- Latent-variable learning via tensor method of moments.
- Contextual recommendation (user $\times$ item $\times$ time).

## 4. How does it work?

**Fitting by Alternating Least Squares (ALS)**: fix all factors but one; the problem becomes a linear least-squares fit. For mode 1: $A\leftarrow X_{(1)}(C\odot B)\bigl(C^\top C*B^\top B\bigr)^{-1}$ where $\odot$ is the Khatri-Rao product and $*$ the Hadamard product. Cycle through modes until the fit stops improving.

**Uniqueness (Kruskal)**: $k_A+k_B+k_C\ge2R+2$ where $k$ is the Kruskal rank (largest $k$ such that every $k$ columns are independent). Scaling and permutation ambiguities remain.

**Choosing $R$**: try several ranks, check fit/core consistency, cross-validation; no easy rank-revealing step like the SVD gap.

## 5. Syntax, rules and mathematics

- Unfolding: $X_{(1)}=A(C\odot B)^\top$ (with a consistent unfolding convention).
- Storage $R(I+J+K)$.
- ALS is monotone in the fit but may converge slowly (swamps) or to local minima.
- Best rank-$R$ approximation may not exist (degenerate sequences); regularization or constraints (nonnegativity, bounded norms) help.
- Computing the rank is NP-hard.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Hyperparameters: rank $R$, iterations, tolerance, initialization (random, HOSVD), constraints, regularization. TensorLy: `tensorly.decomposition.parafac(tensor, rank, n_iter_max, init='svd', tol=1e-8)`.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
def khatri_rao(mats):
    out = mats[0]
    for M in mats[1:]: out = np.einsum('ir,jr->ijr', out, M).reshape(-1, out.shape[1])
    return out
def unfold(T, m): return np.moveaxis(T, m, 0).reshape(T.shape[m], -1)

def cp_als(X, R, iters=200, seed=0, tol=1e-10):
    rng = np.random.default_rng(seed)
    F = [rng.normal(size=(s, R)) for s in X.shape]; prev = np.inf
    for it in range(iters):
        for m in range(X.ndim):
            others = [F[i] for i in range(X.ndim) if i != m]
            V = np.ones((R, R))
            for O in others: V = V * (O.T @ O)
            F[m] = unfold(X, m) @ khatri_rao(others) @ np.linalg.pinv(V)
        err = np.linalg.norm(X - np.einsum('ir,jr,kr->ijk', *F)) / np.linalg.norm(X)
        if abs(prev - err) < tol: break
        prev = err
    return F, err, it + 1

# ground-truth rank-3 tensor with noise
I, J, K, R = 15, 18, 20, 3
A0, B0, C0 = rng.normal(size=(I, R)), rng.normal(size=(J, R)), rng.normal(size=(K, R))
X = np.einsum('ir,jr,kr->ijk', A0, B0, C0) + 0.01 * rng.normal(size=(I, J, K))
F, err, its = cp_als(X, 3)
print(f"rank-3 CP-ALS: relative error {err:.4f} after {its} iterations")
for R_ in (1, 2, 3, 4):
    print(f"rank {R_}: error {min(cp_als(X, R_, seed=s)[1] for s in range(3)):.4f}")

# uniqueness up to permutation and scaling: factors match the truth
def match(Fest, Ftrue):
    cs = []
    for r in range(R):
        best = max(abs(Fest[:, c] @ Ftrue[:, r]) / (np.linalg.norm(Fest[:, c]) * np.linalg.norm(Ftrue[:, r])) for c in range(R)); cs.append(best)
    return np.round(cs, 3)
print("factor-recovery cosines (mode 1):", match(F[0], A0))

# the matrix case is NOT unique (rotation ambiguity), the tensor case is
Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
print("matrix factors rotatable:", np.allclose(A0 @ B0.T, (A0 @ Q) @ (B0 @ Q).T))

# unfolding identity X_(1) = A (C ⊙ B)^T for the exact tensor
Xe = np.einsum('ir,jr,kr->ijk', A0, B0, C0)
print("unfolding identity:", np.allclose(unfold(Xe, 0), A0 @ khatri_rao([B0, C0]).T))

# storage
print("full:", I * J * K, "| CP:", R * (I + J + K))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Choosing the rank by decreasing error alone (always decreases with rank).
- Running ALS from a single random initialization.
- Misinterpreting permutation/scale ambiguities as differences between solutions.
- Over-interpreting components when the data are not trilinear.
- Mixing Khatri-Rao orderings with the unfolding convention.

## 9. Edge cases

- Degenerate solutions with two large, nearly cancelling components.
- Swamps: long plateaus in ALS.
- Order-2: CP equals matrix factorization (non-unique).
- Missing data, nonnegativity or noise change the best algorithm choice.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/87 - Tensor Decompositions|Tensor Decompositions]] — one family of tensor decompositions
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/89 - Tucker Decomposition|Tucker Decomposition]] — Tucker is the more flexible, less unique alternative
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/41 - Outer Product|Outer Product]] — rank-1 terms are outer products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/85 - Tensor Operations|Tensor Operations]] — Khatri-Rao and Hadamard products appear in ALS
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/86 - Einstein Summation|Einstein Summation]] — reconstruction written with einsum
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/08 - Linear Independence|Linear Independence]] — uniqueness relates to Kruskal rank, an independence notion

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/87 - Tensor Decompositions|Tensor Decompositions]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/89 - Tucker Decomposition|Tucker Decomposition]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
