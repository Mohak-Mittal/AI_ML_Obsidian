---
title: "Power Iteration"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Power Iteration

## 1. What is it?

**Power iteration** (power method) finds the dominant eigenpair of a matrix: repeatedly multiply a vector by $A$ and normalize, $\mathbf{x}_{k+1}=A\mathbf{x}_k/\|A\mathbf{x}_k\|$. Under mild conditions $\mathbf{x}_k$ converges to the eigenvector of the eigenvalue with the largest magnitude, and the Rayleigh quotient $\mathbf{x}_k^\top A\mathbf{x}_k$ converges to that eigenvalue.

Intuition: expand $\mathbf{x}_0=\sum c_i\mathbf{v}_i$; then $A^k\mathbf{x}_0=\sum c_i\lambda_i^k\mathbf{v}_i$, and the term with the largest $|\lambda_1|$ dominates, so the direction aligns with $\mathbf{v}_1$.

## 2. Why does it exist?

It needs only matrix-vector products, so it works on enormous sparse or implicit matrices. PageRank is power iteration on the Google matrix; the spectral norm and top singular vector are found by power iteration on $A^\top A$; spectral normalization in GANs uses one step per training iteration; randomized SVD uses power iterations to sharpen spectra.

## 3. When should I use it?

- PageRank and eigenvector centrality.
- Largest singular value/vector estimation (spectral norm, spectral normalization).
- Top principal component of huge data.
- Markov chain stationary distributions.

## 4. How does it work?

**Convergence rate**: error shrinks like $|\lambda_2/\lambda_1|^k$; slow if the top two eigenvalues are close.

**Variants**: *inverse iteration* ($(A-\mu I)^{-1}$) finds the eigenvalue closest to $\mu$; *shifted* power to target other ends; *Rayleigh quotient iteration* updates $\mu$ each step (cubic convergence); *deflation* removes found eigenpairs ($A-\lambda_1\mathbf{v}_1\mathbf{v}_1^\top$); *subspace/orthogonal iteration* finds several at once with QR; **Lanczos/Arnoldi** reuse all iterates for much faster convergence.

**Requirements**: unique dominant eigenvalue (in magnitude) and a starting vector with a component along $\mathbf{v}_1$ (random vectors satisfy this almost surely).

## 5. Syntax, rules and mathematics

- $\hat\lambda_k=\dfrac{\mathbf{x}_k^\top A\mathbf{x}_k}{\mathbf{x}_k^\top\mathbf{x}_k}$; for symmetric $A$ the eigenvalue error is $O(|\lambda_2/\lambda_1|^{2k})$.
- Cost per iteration $O(\text{nnz})$.
- Singular values: iterate $\mathbf{v}\leftarrow A^\top A\mathbf{v}$.
- Google matrix: $G=dP+(1-d)\tfrac1n\mathbf{1}\mathbf{1}^\top$, with damping $d\approx0.85$ guaranteeing a unique dominant eigenvalue 1.
- Convergence fails if $|\lambda_1|=|\lambda_2|$ (e.g. $\lambda_2=-\lambda_1$: oscillation).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Parameters: tolerance, max iterations, initialization seed, normalization norm, shift $\mu$. Stop when $\|A\mathbf{x}-\hat\lambda\mathbf{x}\|<\text{tol}$.

## 7. My practical examples

```python
import numpy as np

def power_iteration(A, iters=1000, tol=1e-12, seed=0):
    x = np.random.default_rng(seed).normal(size=A.shape[0]); x /= np.linalg.norm(x)
    lam = 0.0
    for k in range(iters):
        y = A @ x; lam_new = x @ y; x = y / np.linalg.norm(y)
        if abs(lam_new - lam) < tol: break
        lam = lam_new
    return lam_new, x, k + 1

M = np.random.default_rng(1).normal(size=(6, 6)); A = M @ M.T
lam, v, it = power_iteration(A)
print("dominant eigenvalue:", lam.round(8), "| numpy:", np.linalg.eigvalsh(A)[-1].round(8), "| iterations:", it)
print("eigenvector residual:", np.linalg.norm(A @ v - lam * v).round(10))

# convergence rate |l2/l1|
w = np.sort(np.linalg.eigvalsh(A))[::-1]; print("ratio |l2/l1|:", (w[1] / w[0]).round(4))

# slow when the top two eigenvalues are close
A_close = np.diag([1.0, 0.999, 0.1])
print("iterations (gap 0.999):", power_iteration(A_close, iters=100000, tol=1e-10)[2], "| (gap 0.5):", power_iteration(np.diag([1.0, 0.5, 0.1]), tol=1e-10)[2])

# inverse iteration: eigenvalue closest to a shift
mu = 1.0; x = np.ones(6); Lu = np.linalg.inv(A - mu * np.eye(6))
for _ in range(200): x = Lu @ x; x /= np.linalg.norm(x)
print("closest eigenvalue to 1:", (x @ A @ x).round(6), "| actual:", w[np.argmin(np.abs(w - mu))].round(6))

# deflation: second eigenpair
lam2, v2, _ = power_iteration(A - lam * np.outer(v, v)); print("second eigenvalue:", lam2.round(6), "| actual:", w[1].round(6))

# spectral norm of a rectangular matrix via power iteration on A^T A
B = np.random.default_rng(2).normal(size=(40, 25)); s_est = np.sqrt(power_iteration(B.T @ B)[0])
print("spectral norm:", s_est.round(8), "| exact:", np.linalg.norm(B, 2).round(8))

# PageRank
links = {0: [1, 2], 1: [2], 2: [0], 3: [2]}
P = np.zeros((4, 4))
for i, outs in links.items():
    for j in outs: P[j, i] = 1 / len(outs)
G = 0.85 * P + 0.15 / 4 * np.ones((4, 4))
r = np.ones(4) / 4
for _ in range(100): r = G @ r
print("PageRank:", r.round(4), "| sums to", r.sum().round(6))

# failure case: eigenvalues of equal magnitude and opposite sign -> oscillation
Osc = np.array([[0.0, 1.0], [1.0, 0.0]]); x = np.array([1.0, 0.3])
for _ in range(3): x = Osc @ x; x /= np.linalg.norm(x); print("oscillates:", x.round(3))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Starting with a vector orthogonal to the dominant eigenvector (use random starts).
- Forgetting to normalize (overflow/underflow).
- Using it when $|\lambda_1|\approx|\lambda_2|$ (slow) or $=$ (non-convergent).
- Applying power iteration to $A$ when you want singular values (use $A^\top A$ or `svds`).
- Assuming it finds the largest *signed* eigenvalue (it finds the largest magnitude).

## 9. Edge cases

- Negative dominant eigenvalue: eigenvector alternates sign but the direction is right; the Rayleigh quotient gives the correct sign.
- Complex dominant pair: no convergence of the vector.
- Defective dominant eigenvalue: slow (polynomial) convergence.
- Reducible Markov chains: need damping (PageRank) to get uniqueness.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — computes the dominant eigenpair
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/73 - Rayleigh Quotient|Rayleigh Quotient]] — Rayleigh quotient estimates the eigenvalue
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]] — simplest iterative method
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/83 - Krylov Subspace Methods|Krylov Subspace Methods]] — Krylov methods generalize it
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/47 - Spectral Norm|Spectral Norm]] — spectral norm via power iteration
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — top singular vectors for SVD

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/83 - Krylov Subspace Methods|Krylov Subspace Methods]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
