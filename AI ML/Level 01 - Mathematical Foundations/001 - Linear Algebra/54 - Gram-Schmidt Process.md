---
title: "Gram-Schmidt Process"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Gram-Schmidt Process

## 1. What is it?

The **Gram-Schmidt process** converts linearly independent vectors $\mathbf{a}_1,\dots,\mathbf{a}_k$ into an orthonormal set $\mathbf{q}_1,\dots,\mathbf{q}_k$ spanning the same subspaces at each step ($\operatorname{span}\{\mathbf{q}_1..\mathbf{q}_j\}=\operatorname{span}\{\mathbf{a}_1..\mathbf{a}_j\}$). It subtracts from each new vector its components along the previous $\mathbf{q}$'s, then normalizes.

Intuition: build a right-angled coordinate frame one axis at a time: keep only the part of the next vector that is genuinely new.

## 2. Why does it exist?

It underlies QR decomposition ($A=QR$), orthonormal basis construction, and orthogonal polynomials; understanding it explains why $R$ is upper triangular. In practice its numerical stability matters: the classical variant loses orthogonality for nearly dependent vectors, so modified Gram-Schmidt or Householder is used.

## 3. When should I use it?

- Producing orthonormal bases from arbitrary bases.
- Teaching and deriving QR.
- Arnoldi/Lanczos iterations (Krylov methods) use modified Gram-Schmidt.
- Orthogonalizing features sequentially (e.g. partial correlations).

## 4. How does it work?

For $k=1..n$: $\mathbf{v}_k=\mathbf{a}_k-\sum_{j<k}(\mathbf{q}_j^\top\mathbf{a}_k)\mathbf{q}_j$, $\mathbf{q}_k=\mathbf{v}_k/\|\mathbf{v}_k\|$.

**Worked example**: $\mathbf{a}_1=(1,1,0)$, $\mathbf{a}_2=(1,0,1)$. $\mathbf{q}_1=\tfrac1{\sqrt2}(1,1,0)$. $\mathbf{a}_2\cdot\mathbf{q}_1=\tfrac1{\sqrt2}$, so $\mathbf{v}_2=(1,0,1)-\tfrac12(1,1,0)=(\tfrac12,-\tfrac12,1)$, $\|\mathbf{v}_2\|=\sqrt{1.5}$, $\mathbf{q}_2=\mathbf{v}_2/\sqrt{1.5}$.

**Modified GS** subtracts projections one at a time from the *updated* vector: $\mathbf{v}\leftarrow\mathbf{v}-(\mathbf{q}_j^\top\mathbf{v})\mathbf{q}_j$, which is much more stable.

**Link to QR**: $r_{jk}=\mathbf{q}_j^\top\mathbf{a}_k$ ($j<k$), $r_{kk}=\|\mathbf{v}_k\|$.

## 5. Syntax, rules and mathematics

- Output $Q$ has orthonormal columns; $A=QR$ with $R$ upper triangular and $r_{kk}>0$.
- Cost $\approx2mn^2$ flops.
- Classical GS: loss of orthogonality $\sim\kappa(A)^2\varepsilon$; modified GS $\sim\kappa(A)\varepsilon$; Householder $\sim\varepsilon$.
- Breaks down ($\mathbf{v}_k=\mathbf{0}$) if the inputs are dependent.
- Reorthogonalization ("twice is enough") restores orthogonality.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Parameters: tolerance for detecting (near) dependence; whether to reorthogonalize. Library: `np.linalg.qr` (Householder). Implement GS for learning only.

## 7. My practical examples

```python
import numpy as np

def classical_gs(A):
    m, n = A.shape; Q = np.zeros((m, n)); R = np.zeros((n, n))
    for k in range(n):
        v = A[:, k].copy()
        for j in range(k):
            R[j, k] = Q[:, j] @ A[:, k]; v -= R[j, k] * Q[:, j]
        R[k, k] = np.linalg.norm(v); Q[:, k] = v / R[k, k]
    return Q, R

def modified_gs(A):
    m, n = A.shape; Q = A.astype(float).copy(); R = np.zeros((n, n))
    for k in range(n):
        R[k, k] = np.linalg.norm(Q[:, k]); Q[:, k] /= R[k, k]
        for j in range(k + 1, n):
            R[k, j] = Q[:, k] @ Q[:, j]; Q[:, j] -= R[k, j] * Q[:, k]
    return Q, R

A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
Q, R = modified_gs(A)
print("Q^T Q = I:", np.allclose(Q.T @ Q, np.eye(2)), "| A = QR:", np.allclose(Q @ R, A))
print("R upper triangular:\n", R.round(4))

# stability test on nearly dependent columns (Hilbert-like matrix)
n = 12
H = 1 / (np.arange(n)[:, None] + np.arange(n)[None, :] + 1.0)
for name, f in (("classical", classical_gs), ("modified", modified_gs), ("numpy QR", np.linalg.qr)):
    Qh, _ = f(H)
    print(f"{name:>9}: orthogonality error = {np.linalg.norm(Qh.T @ Qh - np.eye(n)):.2e}")

# reorthogonalization ("twice is enough")
def cgs2(A):
    Q = np.zeros_like(A, dtype=float)
    for k in range(A.shape[1]):
        v = A[:, k].astype(float)
        for _ in range(2):
            v = v - Q[:, :k] @ (Q[:, :k].T @ v)
        Q[:, k] = v / np.linalg.norm(v)
    return Q
print("CGS2 error:", np.linalg.norm(cgs2(H).T @ cgs2(H) - np.eye(n)).round(2))

# dependent input breaks the process
try:
    classical_gs(np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]))
except Exception as e:
    print("dependent columns ->", type(e).__name__)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using classical GS on ill-conditioned inputs.
- Forgetting to normalize (gives only an orthogonal set).
- Not handling zero/near-zero $\mathbf{v}_k$ (dependent vectors).
- Subtracting projections using the original vector in one block rather than the updated vector (that is classical vs modified difference).
- Believing GS and Householder QR give identical numerics (same math, different stability).

## 9. Edge cases

- Dependent vectors: divide-by-zero; use column pivoting or rank-revealing QR.
- Result depends on vector order.
- Sign convention: $r_{kk}>0$ makes QR unique for full rank $A$.
- Floating-point loss of orthogonality grows with the condition number.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/52 - Orthonormal Basis|Orthonormal Basis]] — produces an orthonormal basis
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]] — each step subtracts a projection
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — QR decomposition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/55 - Householder Reflections|Householder Reflections]] — Householder reflections are the stable alternative
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/83 - Krylov Subspace Methods|Krylov Subspace Methods]] — Arnoldi/Lanczos use (modified) Gram-Schmidt
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — conditioning controls the accuracy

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/55 - Householder Reflections|Householder Reflections]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
