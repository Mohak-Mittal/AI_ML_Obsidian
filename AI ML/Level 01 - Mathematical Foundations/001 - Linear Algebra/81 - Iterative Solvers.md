---
title: "Iterative Solvers"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Iterative Solvers

## 1. What is it?

**Iterative solvers** compute an approximate solution of $A\mathbf{x}=\mathbf{b}$ by generating a sequence $\mathbf{x}_0,\mathbf{x}_1,\dots\to\mathbf{x}^*$ using only matrix-vector products (and perhaps a preconditioner), instead of factorizing $A$. Classical stationary methods split $A=M-N$ and iterate $M\mathbf{x}_{k+1}=N\mathbf{x}_k+\mathbf{b}$ (Jacobi, Gauss-Seidel, SOR). Modern methods are Krylov subspace methods: **Conjugate Gradient (CG)** for SPD systems, **GMRES** for general systems, MINRES, BiCGSTAB.

Intuition: instead of solving exactly in $O(n^3)$, keep improving a guess using cheap $O(\text{nnz})$ steps until the residual $\|\mathbf{b}-A\mathbf{x}_k\|$ is small enough.

## 2. Why does it exist?

Dense factorization is hopeless for huge sparse systems (PDE grids, graphs, kernel/GP systems with millions of unknowns), where only $A\mathbf{v}$ is available or cheap. Iterative solvers need $O(\text{nnz})$ memory, allow early stopping, and are the foundation of large-scale optimization (CG for Newton steps, Hessian-free training), LSQR for least squares, and implicit differentiation.

## 3. When should I use it?

- Large sparse SPD systems: CG with a preconditioner.
- Non-symmetric systems: GMRES/BiCGSTAB.
- Least squares on huge data: LSQR/LSMR.
- Newton-CG / Hessian-free optimization using Hessian-vector products.

## 4. How does it work?

**Jacobi**: $x_i^{(k+1)}=\bigl(b_i-\sum_{j\ne i}a_{ij}x_j^{(k)}\bigr)/a_{ii}$. Converges if $A$ is strictly diagonally dominant ($\rho(M^{-1}N)<1$).
**Gauss-Seidel**: uses the newest values immediately; usually twice as fast as Jacobi.
**CG** (SPD): minimizes $\tfrac12\mathbf{x}^\top A\mathbf{x}-\mathbf{b}^\top\mathbf{x}$ over expanding Krylov subspaces using $A$-conjugate directions; in exact arithmetic finishes in $n$ steps, but in practice stops after far fewer when eigenvalues cluster.

**CG iteration**: $\alpha_k=\dfrac{\mathbf{r}_k^\top\mathbf{r}_k}{\mathbf{p}_k^\top A\mathbf{p}_k}$, $\mathbf{x}_{k+1}=\mathbf{x}_k+\alpha_k\mathbf{p}_k$, $\mathbf{r}_{k+1}=\mathbf{r}_k-\alpha_kA\mathbf{p}_k$, $\beta_k=\dfrac{\mathbf{r}_{k+1}^\top\mathbf{r}_{k+1}}{\mathbf{r}_k^\top\mathbf{r}_k}$, $\mathbf{p}_{k+1}=\mathbf{r}_{k+1}+\beta_k\mathbf{p}_k$.

**Preconditioning**: solve $M^{-1}A\mathbf{x}=M^{-1}\mathbf{b}$ with $M\approx A$ easy to invert (diagonal, incomplete Cholesky/LU, multigrid).

## 5. Syntax, rules and mathematics

- Convergence: stationary methods linear with rate $\rho(M^{-1}N)$; CG: $\|\mathbf{e}_k\|_A\le2\bigl(\tfrac{\sqrt\kappa-1}{\sqrt\kappa+1}\bigr)^k\|\mathbf{e}_0\|_A$.
- Iterations scale as $O(\sqrt\kappa)$ for CG, $O(\kappa)$ for steepest descent.
- Cost per iteration: one matvec ($O(\text{nnz})$) plus $O(n)$ vector work.
- Stopping: $\|\mathbf{r}_k\|\le\text{tol}\cdot\|\mathbf{b}\|$.
- GMRES memory grows with iterations (restart GMRES($m$)).

**SciPy**: `scipy.sparse.linalg.cg`, `gmres`, `bicgstab`, `minres`, `lsqr`, `LinearOperator`, `spilu`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`cg(A, b, x0=None, rtol=1e-5, atol=0, maxiter=None, M=None, callback=None)` (older SciPy: `tol`). `A` can be a `LinearOperator` defined only by its matvec. `M` approximates $A^{-1}$.

## 7. My practical examples

```python
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg, gmres, LinearOperator, spilu

n = 400
A = sp.diags([-1, 2.0, -1], [-1, 0, 1], shape=(n, n), format='csr')       # 1-D Poisson (SPD)
b = np.ones(n)

# Jacobi and Gauss-Seidel
def jacobi(A, b, iters):
    D = A.diagonal(); R = A - sp.diags(D); x = np.zeros_like(b)
    for _ in range(iters): x = (b - R @ x) / D
    return x
x_true = sp.linalg.spsolve(A.tocsc(), b)
for it in (100, 1000):
    print(f"Jacobi {it:>4} iters: error {np.linalg.norm(jacobi(A, b, it) - x_true) / np.linalg.norm(x_true):.3e}")

# Conjugate gradient by hand
def cg_hand(A, b, tol=1e-10, maxiter=2000):
    x = np.zeros_like(b); r = b - A @ x; p = r.copy(); rs = r @ r
    for k in range(maxiter):
        Ap = A @ p; alpha = rs / (p @ Ap); x += alpha * p; r -= alpha * Ap
        rs_new = r @ r
        if np.sqrt(rs_new) < tol * np.linalg.norm(b): return x, k + 1
        p = r + (rs_new / rs) * p; rs = rs_new
    return x, maxiter
x_cg, iters = cg_hand(A, b)
print("CG iterations:", iters, "| error:", (np.linalg.norm(x_cg - x_true) / np.linalg.norm(x_true)).round(10))

# preconditioning with incomplete LU
count = []
cb = lambda xk: count.append(1)
cg(A, b, callback=cb); plain = len(count); count.clear()
ilu = spilu(A.tocsc(), drop_tol=1e-4); M = LinearOperator((n, n), ilu.solve)
cg(A, b, M=M, callback=cb); print("iterations without / with ILU preconditioner:", plain, "/", len(count))

# matrix-free operator: only matvec is available
op = LinearOperator((n, n), matvec=lambda v: A @ v)
xo, info = cg(op, b); print("matrix-free converged:", info == 0)

# non-symmetric system with GMRES
B = A + sp.diags([0.5], [1], shape=(n, n))
xg, info = gmres(B, b, restart=50); print("GMRES converged:", info == 0, "| residual:", np.linalg.norm(B @ xg - b).round(6))

# clustered eigenvalues -> CG finishes in few steps
d = np.r_[np.ones(95), 100 * np.ones(5)]; Ad = sp.diags(d)
_, it_c = cg_hand(Ad, np.ones(100)); print("CG iterations with 2 distinct eigenvalues:", it_c)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using CG on non-symmetric or indefinite matrices.
- Stopping on a fixed iteration count without checking the residual.
- Forgetting preconditioning (iteration counts blow up with $\kappa$).
- Confusing residual size with error size (they differ by up to $\kappa$).
- Expecting Jacobi/Gauss-Seidel to converge for any matrix.

## 9. Edge cases

- Eigenvalue clustering helps convergence dramatically.
- Loss of orthogonality in finite precision slows CG (still converges).
- GMRES stagnates for non-normal matrices without restarts/preconditioning.
- Exact singular systems: iterative methods converge only to a least-squares/consistent solution if $\mathbf{b}\in\mathcal{C}(A)$.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/37 - Gaussian Elimination|Gaussian Elimination]] — direct counterpart: Gaussian elimination
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — convergence rates depend on the condition number
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/83 - Krylov Subspace Methods|Krylov Subspace Methods]] — Krylov subspace methods
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]] — power iteration is the simplest iterative method for eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]] — sparse matrices make iteration cheap
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — solving linear systems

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
