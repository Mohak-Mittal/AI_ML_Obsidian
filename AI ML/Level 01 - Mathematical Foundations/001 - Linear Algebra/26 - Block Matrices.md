---
title: "Block Matrices"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Block Matrices

## 1. What is it?

A **block matrix** (partitioned matrix) is a matrix viewed as an array of smaller submatrices (blocks): $A=\begin{pmatrix}A_{11}&A_{12}\\A_{21}&A_{22}\end{pmatrix}$. Block operations follow the same rules as scalar ones as long as block sizes are compatible.

Intuition: zoom out and treat chunks as single entries. It exposes structure (block diagonal, block triangular) and gives formulas for inverses and determinants that scale.

## 2. Why does it exist?

Block structure underlies multi-head attention (concatenated heads), block-diagonal weight sharing, graph batching, Schur complements (Gaussian conditioning), the covariance of joint Gaussians, KKT systems in optimization, Kronecker structures, and distributed matrix computations. It also enables divide-and-conquer algorithms and GPU tiling.

## 3. When should I use it?

- Conditioning multivariate Gaussians (Schur complement).
- Block-diagonal matrices for independent subsystems (batching graphs).
- Solving KKT/saddle-point systems.
- Efficient multiplication via tiling on hardware.

## 4. How does it work?

**Multiplication**: $\begin{pmatrix}A&B\\C&D\end{pmatrix}\begin{pmatrix}E&F\\G&H\end{pmatrix}=\begin{pmatrix}AE+BG&AF+BH\\CE+DG&CF+DH\end{pmatrix}$ (compatible sizes).

**Block diagonal** $\operatorname{blockdiag}(A_1,\dots,A_k)$: inverse, determinant, eigenvalues all computed per block.

**Schur complement**: for $M=\begin{pmatrix}A&B\\C&D\end{pmatrix}$ with invertible $A$, $S=D-CA^{-1}B$. Then $\det M=\det A\cdot\det S$ and $M^{-1}$ is given in closed form with $S^{-1}$.

## 5. Syntax, rules and mathematics

- $\det\begin{pmatrix}A&0\\C&D\end{pmatrix}=\det A\det D$.
- Block inverse (with $S=D-CA^{-1}B$):
$$M^{-1}=\begin{pmatrix}A^{-1}+A^{-1}BS^{-1}CA^{-1}&-A^{-1}BS^{-1}\\-S^{-1}CA^{-1}&S^{-1}\end{pmatrix}.$$
- Gaussian conditioning: $\boldsymbol\mu_{a|b}=\boldsymbol\mu_a+\Sigma_{ab}\Sigma_{bb}^{-1}(\mathbf{x}_b-\boldsymbol\mu_b)$, $\Sigma_{a|b}=\Sigma_{aa}-\Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}$ (a Schur complement).
- Positive definiteness: $M\succ0\iff A\succ0$ and $S\succ0$.

**SciPy/NumPy**: `np.block`, `scipy.linalg.block_diag`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.block([[A, B], [C, D]])` assembles; slicing `M[:p,:p]` extracts blocks; `scipy.linalg.block_diag(*mats)` builds block-diagonal. Keep block shapes consistent.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import block_diag

rng = np.random.default_rng(0)
A, B = rng.normal(size=(2, 2)), rng.normal(size=(2, 3))
C, D = rng.normal(size=(3, 2)), rng.normal(size=(3, 3))
M = np.block([[A, B], [C, D]])
print("M shape:", M.shape)

# block multiplication equals ordinary multiplication
E, F = rng.normal(size=(2, 2)), rng.normal(size=(2, 1))
G, H = rng.normal(size=(3, 2)), rng.normal(size=(3, 1))
N = np.block([[E, F], [G, H]])
blk = np.block([[A @ E + B @ G, A @ F + B @ H], [C @ E + D @ G, C @ F + D @ H]])
print("block product ok:", np.allclose(M @ N, blk))

# Schur complement: determinant and inverse
S = D - C @ np.linalg.inv(A) @ B
print("det M = det A det S:", np.isclose(np.linalg.det(M), np.linalg.det(A) * np.linalg.det(S)))
Ai, Si = np.linalg.inv(A), np.linalg.inv(S)
Minv = np.block([[Ai + Ai @ B @ Si @ C @ Ai, -Ai @ B @ Si], [-Si @ C @ Ai, Si]])
print("block inverse ok:", np.allclose(Minv, np.linalg.inv(M)))

# Gaussian conditioning via the Schur complement
X = rng.normal(size=(500, 3)) @ rng.normal(size=(3, 3)); Sig = np.cov(X.T)
Saa, Sab, Sbb = Sig[:1, :1], Sig[:1, 1:], Sig[1:, 1:]
cond_var = Saa - Sab @ np.linalg.inv(Sbb) @ Sab.T
print("conditional variance <= marginal:", cond_var[0, 0] <= Saa[0, 0])

# block diagonal: per-block eigenvalues
BD = block_diag(np.array([[2.0, 0], [0, 3.0]]), np.array([[5.0]]))
print(BD, "\neig:", np.linalg.eigvalsh(BD))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using blocks with incompatible sizes.
- Assuming block matrices commute like scalars (order still matters).
- Inverting $D-CA^{-1}B$ in the wrong form (mixing up Schur complements of $A$ and $D$).
- Computing explicit inverses of big blocks instead of solving linear systems.
- Mistaking `np.block` for `np.concatenate` along one axis.

## 9. Edge cases

- $A$ must be invertible for that Schur complement; otherwise use the other one or pseudo-inverses.
- Singular blocks do not imply singular $M$.
- Nested blocks (hierarchical) lead to recursive algorithms.
- Block structure changes sparsity patterns and fill-in.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/11 - Matrices|Matrices]] — what a matrix is
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/17 - Diagonal Matrix|Diagonal Matrix]] — diagonal matrices are 1x1 block diagonals
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/20 - Triangular Matrix|Triangular Matrix]] — block triangular structure
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — block inverse formulas
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — PD conditions via Schur complements
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/43 - Kronecker Product|Kronecker Product]] — Kronecker products create block structure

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/25 - Banded and Toeplitz Matrices|Banded and Toeplitz Matrices]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
