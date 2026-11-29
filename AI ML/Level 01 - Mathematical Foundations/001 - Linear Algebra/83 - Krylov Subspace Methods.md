---
title: "Krylov Subspace Methods"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Krylov Subspace Methods

## 1. What is it?

A **Krylov subspace** of order $k$ for a matrix $A$ and vector $\mathbf{b}$ is $\mathcal{K}_k(A,\mathbf{b})=\operatorname{span}\{\mathbf{b},A\mathbf{b},A^2\mathbf{b},\dots,A^{k-1}\mathbf{b}\}$. **Krylov subspace methods** find approximate solutions to $A\mathbf{x}=\mathbf{b}$ or eigenproblems inside this subspace. **Arnoldi** builds an orthonormal basis $Q_k$ of $\mathcal{K}_k$ giving $AQ_k=Q_{k+1}\tilde H_k$ (Hessenberg); **Lanczos** is its short-recurrence form for symmetric $A$ (tridiagonal $T_k$). CG, MINRES and GMRES are Krylov methods.

Intuition: power iteration throws away all iterates but the last; Krylov methods keep all of them and find the best combination, converging much faster.

## 2. Why does it exist?

They are the standard tools for large sparse linear algebra: solving $A\mathbf{x}=\mathbf{b}$ (CG, GMRES), computing extreme eigenvalues (Lanczos/Arnoldi in `eigsh`/`eigs`), matrix functions $f(A)\mathbf{v}$ (e.g. $e^{tA}\mathbf{v}$), top singular triplets (`svds`), Hessian spectra of neural networks (stochastic Lanczos quadrature) and Gaussian-process inference at scale.

## 3. When should I use it?

- Eigenvalues of large sparse matrices: `eigsh`, `eigs`.
- Hessian eigenvalue spectra for deep networks via Lanczos on Hessian-vector products.
- Solving large linear systems (CG/GMRES) and matrix-function-vector products.
- GP regression with CG (GPyTorch).

## 4. How does it work?

**Arnoldi step**: $\mathbf{w}=A\mathbf{q}_j$; orthogonalize against $\mathbf{q}_1..\mathbf{q}_j$ with modified Gram-Schmidt, $h_{ij}=\mathbf{q}_i^\top\mathbf{w}$; $h_{j+1,j}=\|\mathbf{w}\|$; $\mathbf{q}_{j+1}=\mathbf{w}/h_{j+1,j}$.

**Ritz values**: eigenvalues of the small matrix $H_k$ (or $T_k$) approximate eigenvalues of $A$; extreme eigenvalues converge first.

**GMRES**: minimize $\|\mathbf{b}-A\mathbf{x}\|$ over $\mathbf{x}_0+\mathcal{K}_k$, which reduces to a small least-squares problem with $\tilde H_k$. **CG**: minimize the $A$-norm error (SPD).

**Why fast**: $\mathcal{K}_k$ contains $p(A)\mathbf{b}$ for every polynomial $p$ of degree $<k$, so the solution is the best polynomial approximation to $1/\lambda$ on the spectrum (Chebyshev-type bounds).

## 5. Syntax, rules and mathematics

- $A Q_k=Q_{k+1}\tilde H_k$ (Arnoldi), $Q_k^\top AQ_k=T_k$ (Lanczos, symmetric).
- Krylov dimension $\le$ degree of the minimal polynomial of $\mathbf{b}$.
- Cost per step: one matvec plus $O(nk)$ orthogonalization (Lanczos: $O(n)$).
- Finite-precision Lanczos loses orthogonality; ghost eigenvalues need reorthogonalization or implicit restarting (ARPACK).
- Matrix functions: $f(A)\mathbf{b}\approx\|\mathbf{b}\|Q_kf(H_k)\mathbf{e}_1$.

**SciPy**: `eigsh(A, k, which='LM'|'SM'|'LA'|'SA')`, `eigs`, `expm_multiply`, `gmres`, `cg`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`eigsh(A, k=6, sigma=None, which='LM', ncv=None, tol=0)`: `ncv` = Lanczos basis size; `sigma` (shift-invert) targets interior eigenvalues. `LinearOperator` lets you supply only the matvec.

## 7. My practical examples

```python
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, expm_multiply, LinearOperator
from scipy.linalg import expm

def arnoldi(A, b, k):
    n = len(b); Q = np.zeros((n, k + 1)); H = np.zeros((k + 1, k)); Q[:, 0] = b / np.linalg.norm(b)
    for j in range(k):
        w = A @ Q[:, j]
        for i in range(j + 1):
            H[i, j] = Q[:, i] @ w; w -= H[i, j] * Q[:, i]
        H[j + 1, j] = np.linalg.norm(w)
        if H[j + 1, j] < 1e-14: return Q[:, :j + 1], H[:j + 1, :j + 1]
        Q[:, j + 1] = w / H[j + 1, j]
    return Q, H

n = 300
A = sp.diags([-1, 2.0, -1], [-1, 0, 1], shape=(n, n), format='csr'); b = np.random.default_rng(0).normal(size=n)
Q, H = arnoldi(A, b, 40)
print("Arnoldi relation:", np.allclose(A @ Q[:, :40], Q @ H), "| Q orthonormal:", np.allclose(Q.T @ Q, np.eye(41), atol=1e-8))

# Ritz values approximate extreme eigenvalues quickly
exact = np.sort(np.linalg.eigvalsh(A.toarray()))
for k in (5, 10, 20, 40):
    Qk, Hk = arnoldi(A, b, k); ritz = np.sort(np.linalg.eigvals(Hk[:k, :k]).real)
    print(f"k={k:>2}: largest Ritz error {abs(ritz[-1] - exact[-1]):.2e}, smallest {abs(ritz[0] - exact[0]):.2e}")

# ARPACK Lanczos
vals = eigsh(A, k=3, which='LA', return_eigenvectors=False)
print("eigsh largest 3:", np.sort(vals)[::-1].round(6), "| exact:", exact[-3:][::-1].round(6))
print("smallest via shift-invert:", np.sort(eigsh(A.tocsc(), k=2, sigma=0, which='LM', return_eigenvectors=False)).round(6), "| exact:", exact[:2].round(6))

# matrix-free Hessian-vector product (e.g. a neural-net loss Hessian), Lanczos finds its top eigenvalue
rng = np.random.default_rng(1); X = rng.normal(size=(500, 50)); y = rng.normal(size=500)
hv = lambda v: X.T @ (X @ v) / 500          # Hessian of 0.5/N ||Xw - y||^2 without forming it
Hop = LinearOperator((50, 50), matvec=hv)
print("top Hessian eig (Lanczos):", eigsh(Hop, k=1, return_eigenvectors=False)[0].round(6), "| dense:", np.linalg.eigvalsh(X.T @ X / 500)[-1].round(6))

# matrix function times vector without forming exp(tA)
t = 0.5; small = (A[:60, :60]).toarray(); v0 = rng.normal(size=60)
print("expm_multiply ok:", np.allclose(expm_multiply(t * A[:60, :60], v0), expm(t * small) @ v0))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Ignoring loss of orthogonality in Lanczos for many iterations.
- Asking `eigsh` for smallest eigenvalues without shift-invert (slow convergence).
- Using `eigsh` on non-symmetric matrices (use `eigs`).
- Choosing `ncv` too small, causing non-convergence.
- Forgetting that Krylov methods need a good preconditioner for hard systems.

## 9. Edge cases

- Lucky breakdown: $h_{j+1,j}=0$ means an invariant subspace was found (the answer is exact).
- Repeated eigenvalues are found only once by plain Lanczos (needs block variants).
- Interior eigenvalues converge slowly without shift-invert.
- Non-normal matrices: Ritz values can be misleading (use pseudospectra/harmonic Ritz).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]] — power iteration is the one-vector special case
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]] — CG and GMRES are Krylov solvers
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/54 - Gram-Schmidt Process|Gram-Schmidt Process]] — Arnoldi uses (modified) Gram-Schmidt
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — Ritz values approximate eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — `svds` uses Lanczos on $A^\top A$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]] — works with sparse operators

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/84 - Tensors|Tensors]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
