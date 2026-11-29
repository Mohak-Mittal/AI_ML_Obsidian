---
title: "Householder Reflections"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Householder Reflections

## 1. What is it?

A **Householder reflection** is the matrix $H=I-2\dfrac{\mathbf{v}\mathbf{v}^\top}{\mathbf{v}^\top\mathbf{v}}$, which reflects vectors across the hyperplane orthogonal to $\mathbf{v}$. It is symmetric and orthogonal ($H=H^\top=H^{-1}$) with $\det H=-1$.

Key use: given $\mathbf{x}$, choose $\mathbf{v}$ so that $H\mathbf{x}=\pm\|\mathbf{x}\|\mathbf{e}_1$, zeroing all entries of $\mathbf{x}$ except the first. Applying such reflections column by column turns $A$ into an upper triangular matrix, giving the QR factorization.

## 2. Why does it exist?

Householder QR is the standard, backward-stable way to compute QR (used by LAPACK/NumPy). It also reduces matrices to Hessenberg/tridiagonal form for eigenvalue algorithms and to bidiagonal form for SVD. Reflections are cheap ($O(n)$ to apply) and perfectly conditioned.

## 3. When should I use it?

- Stable QR decomposition and least squares.
- Reduction to Hessenberg/tridiagonal/bidiagonal forms.
- Orthogonal parameterization of layers with a few reflections.
- Mirror/reflection transformations in graphics.

## 4. How does it work?

To map $\mathbf{x}\mapsto\alpha\mathbf{e}_1$ with $\alpha=-\operatorname{sign}(x_1)\|\mathbf{x}\|$ choose $\mathbf{v}=\mathbf{x}-\alpha\mathbf{e}_1$ (this sign choice avoids cancellation). Then $H\mathbf{x}=\alpha\mathbf{e}_1$.

**QR via Householder**: for $k=1..n$, take the sub-vector of column $k$ from row $k$ down, build $H_k$ (embedded in an identity), apply to the remaining matrix. After $n$ steps, $R=H_n\cdots H_1A$ and $Q=H_1\cdots H_n$.

**Apply without forming $H$**: $H\mathbf{y}=\mathbf{y}-2\mathbf{v}(\mathbf{v}^\top\mathbf{y})/(\mathbf{v}^\top\mathbf{v})$, cost $O(n)$.

## 5. Syntax, rules and mathematics

- $H^\top=H$, $H^2=I$, $\det H=-1$, eigenvalues $-1$ (once) and $+1$ ($n-1$ times).
- Reflects $\mathbf{v}\mapsto-\mathbf{v}$ and fixes $\mathbf{v}^\perp$.
- Preserves norms and angles.
- QR cost $\approx2mn^2-\tfrac23n^3$ flops.
- Backward stable: computed $\hat Q\hat R=A+E$, $\|E\|\lesssim\varepsilon\|A\|$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.linalg.qr(A, mode='economic', pivoting=False)`. `scipy.linalg.qr_multiply`. The LAPACK representation stores reflectors compactly (`geqrf`), avoiding explicit $Q$.

## 7. My practical examples

```python
import numpy as np

def householder_vec(x):
    v = x.astype(float).copy()
    alpha = -np.sign(x[0] if x[0] != 0 else 1.0) * np.linalg.norm(x)
    v[0] -= alpha
    return v, alpha

x = np.array([3.0, 1.0, 2.0])
v, alpha = householder_vec(x)
H = np.eye(3) - 2 * np.outer(v, v) / (v @ v)
print("Hx:", (H @ x).round(6), "| alpha:", alpha.round(6))
print("symmetric:", np.allclose(H, H.T), "| orthogonal:", np.allclose(H @ H, np.eye(3)), "| det:", np.linalg.det(H).round(6))

def householder_qr(A):
    A = A.astype(float).copy(); m, n = A.shape; Q = np.eye(m)
    for k in range(min(m - 1, n)):
        v, _ = householder_vec(A[k:, k])
        if np.allclose(v, 0): continue
        Hk = np.eye(m); Hk[k:, k:] -= 2 * np.outer(v, v) / (v @ v)
        A = Hk @ A; Q = Q @ Hk
    return Q, A

M = np.random.default_rng(0).normal(size=(5, 3))
Q, R = householder_qr(M)
print("A = QR:", np.allclose(Q @ R, M), "| R upper triangular:", np.allclose(np.tril(R, -1), 0), "| Q orthogonal:", np.allclose(Q.T @ Q, np.eye(5)))

# reflection geometry: v goes to -v, tangent plane stays fixed
u = np.array([1.0, 2.0, 2.0]); Hu = np.eye(3) - 2 * np.outer(u, u) / (u @ u)
w = np.cross(u, [1, 0, 0])
print("Hu = -u:", np.allclose(Hu @ u, -u), "| fixes the plane:", np.allclose(Hu @ w, w))

# applying a reflector in O(n) without forming it
y = np.random.default_rng(1).normal(size=3)
print("matrix-free apply:", np.allclose(Hu @ y, y - 2 * u * (u @ y) / (u @ u)))

# stability: Householder QR on an ill-conditioned matrix
Hl = 1 / (np.arange(10)[:, None] + np.arange(10)[None, :] + 1.0)
Qh, Rh = householder_qr(Hl)
print("orthogonality error:", np.linalg.norm(Qh.T @ Qh - np.eye(10)).round(14))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Choosing the sign of $\alpha$ incorrectly (leads to catastrophic cancellation).
- Building the dense $H$ for large problems instead of applying it implicitly.
- Forgetting that $\det H=-1$ (reflections flip orientation).
- Forgetting to embed the smaller reflector in an identity for sub-columns.
- Not handling the case where the subcolumn is already zero.

## 9. Edge cases

- $\mathbf{v}=\mathbf{0}$ (already in the desired form) means no reflection is needed.
- Row/column pivoting is needed for rank-deficient problems.
- Complex Householder reflectors need a phase factor.
- Many reflectors multiplied together can produce rotations (even number).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — Householder matrices are orthogonal
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — build the QR factorization
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/56 - Givens Rotations|Givens Rotations]] — Givens rotations are the alternative orthogonal transform
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/54 - Gram-Schmidt Process|Gram-Schmidt Process]] — Gram-Schmidt is the less stable route to QR
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — bidiagonalization leads to the SVD
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — tridiagonalization for eigenvalue algorithms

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/54 - Gram-Schmidt Process|Gram-Schmidt Process]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/56 - Givens Rotations|Givens Rotations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
