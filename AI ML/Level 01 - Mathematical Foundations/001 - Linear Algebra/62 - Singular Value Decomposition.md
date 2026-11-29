---
title: "Singular Value Decomposition"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Singular Value Decomposition

## 1. What is it?

The **Singular Value Decomposition (SVD)** factors any real matrix $A\in\mathbb{R}^{m\times n}$ as $A=U\Sigma V^\top$, where $U\in\mathbb{R}^{m\times m}$ and $V\in\mathbb{R}^{n\times n}$ are orthogonal and $\Sigma$ is $m\times n$ "diagonal" with non-negative **singular values** $\sigma_1\ge\sigma_2\ge\dots\ge0$ on the diagonal. The columns of $U$ and $V$ are the left and right singular vectors. In compact (economy) form with $r=\operatorname{rank}A$: $A=\sum_{i=1}^r\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$.

Intuition: every linear map is a rotation/reflection ($V^\top$), then axis-aligned stretching ($\Sigma$), then another rotation/reflection ($U$). It sends the unit sphere to an ellipsoid whose semi-axes have lengths $\sigma_i$ along $\mathbf{u}_i$.

## 2. Why does it exist?

SVD exists for **every** matrix and exposes everything: rank, the four fundamental subspaces, norms, condition number, best low-rank approximation, pseudoinverse, least squares, and PCA. It is the workhorse of numerical linear algebra and ML: dimensionality reduction, latent semantic analysis, recommender systems, denoising, LoRA, and model compression.

## 3. When should I use it?

- PCA via SVD of centered data (numerically better than forming the covariance).
- Low-rank approximation, compression, denoising.
- Pseudoinverse and stable least squares.
- Rank/condition number diagnostics.
- Latent semantic analysis, matrix completion, embeddings (e.g. word vectors via SVD of PPMI).

## 4. How does it work?

Relation to eigen-analysis: $A^\top A=V\Sigma^\top\Sigma V^\top$ and $AA^\top=U\Sigma\Sigma^\top U^\top$, so $\sigma_i=\sqrt{\lambda_i(A^\top A)}$, $V$ holds eigenvectors of $A^\top A$ and $U$ of $AA^\top$. Also $A\mathbf{v}_i=\sigma_i\mathbf{u}_i$.

**Worked example**: $A=\begin{pmatrix}3&0\\0&-2\end{pmatrix}$: $\sigma=(3,2)$, $U=I$, $V=\operatorname{diag}(1,-1)$ (sign pushed into $V$).

**Four subspaces from SVD**: $\mathcal{C}(A)=\operatorname{span}\{\mathbf{u}_1..\mathbf{u}_r\}$, $\mathcal{N}(A^\top)=\operatorname{span}\{\mathbf{u}_{r+1}..\}$, $\mathcal{R}(A)=\operatorname{span}\{\mathbf{v}_1..\mathbf{v}_r\}$, $\mathcal{N}(A)=\operatorname{span}\{\mathbf{v}_{r+1}..\}$.

## 5. Syntax, rules and mathematics

- $\operatorname{rank}A=\#\{\sigma_i>0\}$; $\|A\|_2=\sigma_1$; $\|A\|_F=\sqrt{\sum\sigma_i^2}$; $\|A\|_*=\sum\sigma_i$.
- $\kappa_2(A)=\sigma_1/\sigma_r$; $|\det A|=\prod\sigma_i$ (square).
- $A^+=V\Sigma^+U^\top$.
- Best rank-$k$ approximation: $A_k=\sum_{i\le k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ (Eckart-Young).
- Uniqueness: singular values unique; vectors unique up to sign (distinct $\sigma$).
- Cost $O(mn\min(m,n))$; randomized SVD for big matrices.

**NumPy/SciPy**: `np.linalg.svd(A, full_matrices=False)`, `scipy.sparse.linalg.svds`, `sklearn.utils.extmath.randomized_svd`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.svd(A, full_matrices=True, compute_uv=True)` returns `U, s, Vt` (note: `Vt` is $V^\top$; `s` is a 1-D array). `full_matrices=False` gives economy sizes. `svds(A, k)` computes the top-$k$ triplets of sparse/large matrices.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
A = rng.normal(size=(6, 4))
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print("shapes:", U.shape, s.shape, Vt.shape, "| reconstruction:", np.allclose(U @ np.diag(s) @ Vt, A))
print("singular values:", s.round(4))

# relation to eigenvalues of A^T A
print("sigma^2 = eig(A^T A):", np.allclose(np.sort(s ** 2), np.sort(np.linalg.eigvalsh(A.T @ A))))
print("A v_i = sigma_i u_i:", np.allclose(A @ Vt.T, U * s))

# norms and condition number from singular values
print("2-norm:", np.isclose(np.linalg.norm(A, 2), s[0]), "| Frobenius:", np.isclose(np.linalg.norm(A), np.sqrt((s ** 2).sum())), "| cond:", np.isclose(np.linalg.cond(A), s[0] / s[-1]))

# geometry: unit circle -> ellipse with semi-axes sigma_i
B = np.array([[3.0, 1.0], [0.0, 2.0]])
Ub, sb, Vtb = np.linalg.svd(B)
th = np.linspace(0, 2 * np.pi, 2000); circle = np.vstack([np.cos(th), np.sin(th)])
ell = B @ circle
print("max/min radius of ellipse:", np.linalg.norm(ell, axis=0).max().round(4), np.linalg.norm(ell, axis=0).min().round(4), "| sigma:", sb.round(4))

# PCA via SVD of centered data
X = rng.normal(size=(300, 4)) @ np.diag([5, 3, 1, 0.1]); Xc = X - X.mean(0)
Ux, sx, Vtx = np.linalg.svd(Xc, full_matrices=False)
var = sx ** 2 / (len(Xc) - 1)
print("PCA variances:", var.round(3), "| equals covariance eigs:", np.allclose(var, np.sort(np.linalg.eigvalsh(np.cov(Xc.T)))[::-1]))

# four subspaces and rank from SVD of a rank-deficient matrix
Rk = rng.normal(size=(5, 2)) @ rng.normal(size=(2, 6))
Ur, sr, Vtr = np.linalg.svd(Rk); r = (sr > 1e-10).sum()
print("rank:", r, "| null space dim:", Rk.shape[1] - r, "| A * null vector ≈ 0:", np.allclose(Rk @ Vtr[r:].T, 0))

# pseudoinverse through SVD
pinv = Vtr[:r].T @ np.diag(1 / sr[:r]) @ Ur[:, :r].T
print("pinv matches NumPy:", np.allclose(pinv, np.linalg.pinv(Rk)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting that NumPy returns $V^\top$ (`Vt`), not $V$.
- Treating `s` as a matrix; build $\Sigma$ with `np.diag(s)` (and pad for full matrices).
- Using `full_matrices=True` on tall matrices (huge unnecessary $U$).
- Ignoring sign ambiguity of singular vectors when comparing runs.
- Forming $A^\top A$ and taking an eigendecomposition (squares the condition number).

## 9. Edge cases

- Zero singular values: rank-deficient; the corresponding vectors span the null spaces.
- Repeated singular values: singular vectors not unique.
- Complex matrices: $A=U\Sigma V^H$.
- Huge matrices: use truncated/randomized SVD.
- Tiny singular values dominated by noise: choose a threshold.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — the eigen-analog for square diagonalizable matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/63 - Truncated SVD|Truncated SVD]] — truncated SVD keeps the top $k$ triplets
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]] — low-rank approximation
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/78 - Eckart-Young Theorem|Eckart-Young Theorem]] — Eckart-Young optimality
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/69 - Pseudoinverse|Pseudoinverse]] — pseudoinverse from SVD
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — rank equals the number of nonzero singular values
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/47 - Spectral Norm|Spectral Norm]] — spectral norm equals $\sigma_1$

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/63 - Truncated SVD|Truncated SVD]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
