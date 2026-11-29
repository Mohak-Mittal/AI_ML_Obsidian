---
title: "Givens Rotations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Givens Rotations

## 1. What is it?

A **Givens rotation** $G(i,j,\theta)$ is the identity matrix except in rows/columns $i,j$, where it contains $\begin{pmatrix}c&s\\-s&c\end{pmatrix}$ with $c=\cos\theta$, $s=\sin\theta$. It rotates the $(i,j)$ coordinate plane by $\theta$ and leaves all other coordinates unchanged. It is orthogonal with $\det=+1$.

Intuition: a surgical tool. Choose $\theta$ so that applying $G$ to a vector zeroes out one chosen entry: $(a,b)\mapsto(r,0)$ with $r=\sqrt{a^2+b^2}$, $c=a/r$, $s=b/r$.

## 2. Why does it exist?

Givens rotations zero single entries, so they are ideal for sparse and structured matrices (Hessenberg, banded) and for updating a QR factorization when a row/column is added. They are the basis of the QR algorithm for eigenvalues, Jacobi eigenvalue/SVD methods and parallel QR schemes. They are also the elementary building blocks of rotations in $SO(n)$.

## 3. When should I use it?

- Zeroing specific entries in structured/sparse matrices.
- QR updating (adding rows, rank-one changes), recursive least squares.
- Jacobi eigenvalue algorithm for symmetric matrices.
- Parameterizing orthogonal matrices with angles.

## 4. How does it work?

To zero $b$ in $(a,b)^\top$: $r=\operatorname{hypot}(a,b)$, $c=a/r$, $s=b/r$; then $\begin{pmatrix}c&s\\-s&c\end{pmatrix}\begin{pmatrix}a\\b\end{pmatrix}=\begin{pmatrix}r\\0\end{pmatrix}$.

**QR by Givens**: sweep columns left to right, zero entries below the diagonal from the bottom up, each with one rotation. Number of rotations $\approx mn-n(n+1)/2$.

**Compared with Householder**: Householder zeros a whole column part at once (faster for dense matrices); Givens zeros one entry (better for sparse/banded and for incremental updates). Any orthogonal matrix is a product of at most $n(n-1)/2$ Givens rotations (and possibly a sign flip).

## 5. Syntax, rules and mathematics

- $G^\top G=I$, $\det G=1$, $G^{-1}=G(i,j,-\theta)$.
- Applying $G$ to a matrix changes only two rows (or columns): $O(n)$ per application.
- Use `hypot` to avoid overflow in $\sqrt{a^2+b^2}$.
- Stable and backward stable.
- Jacobi rotation angle: $\tan2\theta=2a_{ij}/(a_{jj}-a_{ii})$ diagonalizes a $2\times2$ symmetric block.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.linalg.blas.drotg(a, b)` returns `(r, z, c, s)`. Implement your own for learning; for QR use `np.linalg.qr`/`scipy.linalg.qr`.

## 7. My practical examples

```python
import numpy as np

def givens(a, b):
    if b == 0: return 1.0, 0.0
    r = np.hypot(a, b); return a / r, b / r

c, s = givens(3.0, 4.0)
G = np.array([[c, s], [-s, c]])
print("G @ [3,4]:", G @ np.array([3.0, 4.0]), "| orthogonal:", np.allclose(G.T @ G, np.eye(2)), "| det:", np.linalg.det(G).round(6))

def givens_qr(A):
    R = A.astype(float).copy(); m, n = R.shape; Q = np.eye(m)
    for j in range(n):
        for i in range(m - 1, j, -1):
            c, s = givens(R[i - 1, j], R[i, j])
            rot = np.array([[c, s], [-s, c]])
            R[[i - 1, i]] = rot @ R[[i - 1, i]]
            Q[:, [i - 1, i]] = Q[:, [i - 1, i]] @ rot.T
    return Q, R

M = np.random.default_rng(0).normal(size=(5, 3))
Q, R = givens_qr(M)
print("A = QR:", np.allclose(Q @ R, M), "| R triangular:", np.allclose(np.tril(R, -1), 0, atol=1e-12))

# Hessenberg-like sparse structure: only a few rotations needed
T = np.triu(np.random.default_rng(1).normal(size=(5, 5)), -1)   # upper Hessenberg
Qh, Rh = givens_qr(T)
print("Hessenberg QR ok:", np.allclose(Qh @ Rh, T))

# Jacobi step diagonalizes a 2x2 symmetric matrix
S = np.array([[4.0, 1.0], [1.0, 2.0]])
th = 0.5 * np.arctan2(2 * S[0, 1], S[1, 1] - S[0, 0])
J = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
print("rotated:\n", (J.T @ S @ J).round(6))

# overflow-safe: hypot vs naive sqrt
a, b = 1e200, 1e200
print("naive:", np.sqrt(a * a + b * b), "| hypot:", np.hypot(a, b))

# rotations compose to a rotation matrix in 3-D
def G3(i, j, th, n=3):
    M_ = np.eye(n); M_[i, i] = M_[j, j] = np.cos(th); M_[i, j] = -np.sin(th); M_[j, i] = np.sin(th); return M_
R3 = G3(0, 1, 0.3) @ G3(1, 2, 0.5) @ G3(0, 2, -0.2)
print("product is a rotation:", np.allclose(R3.T @ R3, np.eye(3)), np.linalg.det(R3).round(6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Computing $r=\sqrt{a^2+b^2}$ directly (overflow/underflow); use `hypot`.
- Mixing up the sign conventions of $s$ (row vs column application).
- Building full $n\times n$ rotation matrices instead of updating two rows.
- Zeroing entries in the wrong order, re-filling zeros created earlier.
- Assuming Givens is faster than Householder for dense matrices (usually not).

## 9. Edge cases

- $b=0$: no rotation needed ($c=1,s=0$).
- $a=b=0$: any rotation works.
- Many rotations accumulate rounding errors in $Q$; reorthogonalize if needed.
- Complex Givens rotations need conjugates.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/55 - Householder Reflections|Householder Reflections]] — Householder reflections are the competing method
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — QR decomposition via rotations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]] — rotation matrices in the plane
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — Givens matrices are orthogonal with $\det=1$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — Jacobi eigenvalue method uses Givens rotations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]] — useful for sparse and banded matrices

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/55 - Householder Reflections|Householder Reflections]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
