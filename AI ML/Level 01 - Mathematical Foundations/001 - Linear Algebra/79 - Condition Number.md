---
title: "Condition Number"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Condition Number

## 1. What is it?

The **condition number** of an invertible matrix, $\kappa(A)=\|A\|\|A^{-1}\|$, measures how sensitive the solution of $A\mathbf{x}=\mathbf{b}$ is to perturbations in $A$ or $\mathbf{b}$. In the 2-norm, $\kappa_2(A)=\sigma_{\max}/\sigma_{\min}$. For a well-conditioned matrix $\kappa$ is near 1 (orthogonal matrices have $\kappa=1$); a huge $\kappa$ means ill-conditioned: nearly singular.

Intuition: the ratio between the longest and the shortest semi-axis of the ellipsoid $A$ makes from the unit sphere. Squashed ellipsoids amplify errors along the long axis when inverted.

## 2. Why does it exist?

It predicts accuracy loss (roughly $\log_{10}\kappa$ digits), the convergence rate of gradient descent ($(\kappa-1)/(\kappa+1)$) and conjugate gradient ($\sqrt\kappa$), stability of regression (multicollinearity), and quality of preconditioners and normalization schemes. Many training tricks (feature scaling, batch norm, Adam, whitening) are attempts to reduce effective condition numbers.

## 3. When should I use it?

- Diagnosing unreliable linear solves and regression.
- Deciding whether to regularize or rescale features.
- Understanding optimizer behaviour (Hessian condition number).
- Choosing algorithms (QR/SVD vs normal equations).

## 4. How does it work?

**Perturbation bound**: for $A\mathbf{x}=\mathbf{b}$, $\dfrac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|}\le\kappa(A)\dfrac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ (and similarly for perturbations of $A$).

**Rule of thumb**: if $\kappa\approx10^p$ you lose about $p$ digits; double precision has $\sim16$.

**Example**: $A=\begin{pmatrix}1&1\\1&1.0001\end{pmatrix}$ has $\kappa\approx4\times10^4$. A $10^{-4}$ change in $\mathbf{b}$ can change $\mathbf{x}$ by order 1.

**Squaring**: $\kappa(A^\top A)=\kappa(A)^2$, why normal equations are risky.

**Reducing it**: standardize features, use preconditioning ($M^{-1}A$), regularize ($A+\lambda I$ gives $(\sigma_{\max}+\lambda)/(\sigma_{\min}+\lambda)$), use QR/SVD.

## 5. Syntax, rules and mathematics

- $\kappa(A)\ge1$; $\kappa(cA)=\kappa(A)$; $\kappa(A)=\kappa(A^{-1})$; $\kappa(AB)\le\kappa(A)\kappa(B)$.
- $\kappa_2(A)=\sigma_1/\sigma_n$; for SPD, $\lambda_{\max}/\lambda_{\min}$; for normal $|\lambda|_{\max}/|\lambda|_{\min}$.
- $1/\kappa_2(A)$ = relative distance to the nearest singular matrix.
- Gradient descent on a quadratic with $\eta=2/(\lambda_{\max}+\lambda_{\min})$: error contracts by $\tfrac{\kappa-1}{\kappa+1}$ per step.
- CG: $\|e_k\|_A\le2\bigl(\tfrac{\sqrt\kappa-1}{\sqrt\kappa+1}\bigr)^k\|e_0\|_A$.
- Rectangular: $\kappa=\sigma_{\max}/\sigma_{\min}$ over nonzero singular values.

**NumPy**: `np.linalg.cond(A, p=None)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.cond(A, p)`: `p=None` or 2 uses SVD; `p='fro'`, `1`, `inf` other norms. For huge matrices estimate using Lanczos (`scipy.sparse.linalg.svds`) or LAPACK's cheap 1-norm estimate (`scipy.linalg.lapack.dgecon`).

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import hilbert

A = np.array([[1.0, 1.0], [1.0, 1.0001]])
print("cond:", f"{np.linalg.cond(A):.3e}", "| sigma ratio:", np.linalg.svd(A, compute_uv=False)[0] / np.linalg.svd(A, compute_uv=False)[-1])

# sensitivity in action
b = np.array([2.0, 2.0001]); x = np.linalg.solve(A, b)
db = np.array([0.0, 1e-4]); x2 = np.linalg.solve(A, b + db)
print("x:", x, "-> x':", x2, "| relative change in b:", np.linalg.norm(db) / np.linalg.norm(b), "| in x:", np.linalg.norm(x2 - x) / np.linalg.norm(x))

# Hilbert matrices lose digits quickly
for n in (4, 8, 12):
    H = hilbert(n); xt = np.ones(n); xs = np.linalg.solve(H, H @ xt)
    print(f"n={n:>2}: cond={np.linalg.cond(H):.1e}, error={np.linalg.norm(xs - xt):.1e}")

# normal equations square the condition number
X = np.vander(np.linspace(0, 1, 40), 8, increasing=True)
print(f"cond(X)={np.linalg.cond(X):.1e}, cond(X^T X)={np.linalg.cond(X.T @ X):.1e}, squared={np.linalg.cond(X) ** 2:.1e}")

# feature scaling fixes conditioning
rng = np.random.default_rng(0)
F = rng.normal(size=(200, 3)) * [1, 100, 10000]
print("raw cond:", f"{np.linalg.cond(F):.1e}", "| standardized:", f"{np.linalg.cond((F - F.mean(0)) / F.std(0)):.2f}")

# ridge reduces the condition number
G = X.T @ X
for lam in (0, 1e-6, 1e-3):
    print(f"lambda={lam:g}: cond = {np.linalg.cond(G + lam * np.eye(8)):.1e}")

# gradient descent convergence rate follows (kappa-1)/(kappa+1)
for kappa in (2, 100):
    Q = np.diag([1.0, float(kappa)]); eta = 2 / (1 + kappa); z = np.array([1.0, 1.0])
    for _ in range(50): z = z - eta * Q @ z
    print(f"kappa={kappa:>3}: |z| after 50 steps = {np.linalg.norm(z):.3e}, predicted factor {((kappa - 1) / (kappa + 1)) ** 50:.3e}")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using the determinant to judge near-singularity (scale-dependent; $\kappa$ is scale-invariant).
- Forgetting that $\kappa$ depends on the norm used (though all are equivalent up to dimension factors).
- Ignoring conditioning when forming $A^\top A$.
- Believing a small residual implies an accurate solution when $\kappa$ is large.
- Treating $\kappa$ as an algorithm property (it is a problem property; algorithms can still be unstable).

## 9. Edge cases

- Singular matrices: $\kappa=\infty$.
- Orthogonal/unitary: $\kappa_2=1$.
- Diagonal matrix: $\kappa=\max|d_i|/\min|d_i|$.
- Badly scaled but well-conditioned-after-scaling problems: scaling can drop $\kappa$ drastically.
- Conditioning of eigenvalue problems is a separate matter (non-normal matrices).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — singular values define $\kappa_2$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]] — numerical stability uses conditioning
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]] — iterative solver convergence depends on $\kappa$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/71 - Normal Equations|Normal Equations]] — normal equations square the condition number
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — near-singular matrices are hard to invert
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/45 - Matrix Norms|Matrix Norms]] — induced matrix norms define $\kappa$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/78 - Eckart-Young Theorem|Eckart-Young Theorem]] — distance to singularity is $\sigma_{\min}$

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/78 - Eckart-Young Theorem|Eckart-Young Theorem]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
