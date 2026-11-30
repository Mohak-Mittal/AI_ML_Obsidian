---
title: "Derivative of Trace and Determinant"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Derivative of Trace and Determinant

## 1. What is it?

Two scalar functions of a square matrix recur constantly in ML derivations, and their derivatives are among the most useful matrix-calculus identities:

- **Trace**: $d\operatorname{tr}(X)=\operatorname{tr}(dX)$, so $\nabla_X\operatorname{tr}(AX)=A^\top$ and $\nabla_X\operatorname{tr}(X)=I$.
- **Determinant** (Jacobi's formula): $d\det X=\det X\cdot\operatorname{tr}(X^{-1}dX)$, so $\nabla_X\det X=\det X\cdot X^{-\top}$ and $\nabla_X\log\det X=X^{-\top}$ (for $\det X>0$; for symmetric $X$, $X^{-1}$).

Intuition: the determinant measures volume; infinitesimally perturbing $X$ changes the volume by a factor $1+\operatorname{tr}(X^{-1}dX)$. The trace is linear, so its derivative is simple.

## 2. Why does it exist?

$\log\det$ appears in Gaussian likelihoods, entropy of Gaussians, normalizing flows, Gaussian processes, determinantal point processes, log-barrier functions in convex optimization and KL divergences between Gaussians. Trace terms appear in the Gaussian quadratic form $\operatorname{tr}(\Sigma^{-1}S)$, in regularizers, in Hutchinson estimators and in the expected value of quadratic forms. Deriving MLEs for covariance matrices requires exactly these two identities.

## 3. When should I use it?

- Gaussian MLE: gradients of $\log\det\Sigma$ and $\operatorname{tr}(\Sigma^{-1}S)$.
- Gaussian process hyperparameter learning (marginal likelihood gradient).
- Normalizing-flow likelihoods with linear/invertible layers.
- Convex optimization with log-determinant barriers; D-optimal design.

## 4. How does it work?

**Trace identities**: $\nabla\operatorname{tr}(AXB)=A^\top B^\top$; $\nabla\operatorname{tr}(X^\top AX)=(A+A^\top)X$; $\nabla\operatorname{tr}(X^{-1}A)=-X^{-\top}A^\top X^{-\top}$; $\nabla\operatorname{tr}(X^2)=2X^\top$.

**Determinant identities**: $\nabla\det X=\det X\,X^{-\top}$; $\nabla\log|\det X|=X^{-\top}$; $\nabla\log\det(X^\top X)=2X(X^\top X)^{-1}$ (for tall full-rank $X$); $\nabla_A\log\det(A+BCB^\top)$ via Woodbury.

**Gaussian MLE derivation**: $\ell(\Sigma)=-\tfrac N2\log\det\Sigma-\tfrac N2\operatorname{tr}(\Sigma^{-1}S)$ with $S$ the sample covariance. In terms of the precision $P=\Sigma^{-1}$: $\ell=\tfrac N2\log\det P-\tfrac N2\operatorname{tr}(PS)$, $\nabla_P\ell=\tfrac N2(P^{-1}-S)=0\Rightarrow\hat\Sigma=S$.

**GP marginal likelihood**: $\log p(\mathbf{y})=-\tfrac12\mathbf{y}^\top K^{-1}\mathbf{y}-\tfrac12\log\det K-\tfrac n2\log2\pi$; $\partial_\theta\log p=\tfrac12\operatorname{tr}\bigl((\boldsymbol\alpha\boldsymbol\alpha^\top-K^{-1})\partial_\theta K\bigr)$ with $\boldsymbol\alpha=K^{-1}\mathbf{y}$.

**Flows**: for $\mathbf{y}=A\mathbf{x}$, $\log|\det J|=\log|\det A|$ and $\nabla_A=A^{-\top}$.

## 5. Syntax, rules and mathematics

- Jacobi's formula: $\frac d{dt}\det X(t)=\det X\,\operatorname{tr}\bigl(X^{-1}\dot X\bigr)$.
- $\frac d{dt}\log\det X(t)=\operatorname{tr}(X^{-1}\dot X)$.
- Second derivative: $d^2\log\det X=-\operatorname{tr}(X^{-1}dX\,X^{-1}dX)$ (so $\log\det$ is concave on PD matrices).
- $\det e^A=e^{\operatorname{tr}A}$.
- Trace cyclicity gives most manipulations: $\operatorname{tr}(ABC)=\operatorname{tr}(CAB)=\operatorname{tr}(BCA)$.
- Stochastic estimate: $\log\det A\approx$ Lanczos quadrature; $\operatorname{tr}(A^{-1}B)\approx\mathbb{E}[\mathbf{z}^\top A^{-1}B\mathbf{z}]$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Numerically: use `np.linalg.slogdet` (sign, log|det|) and Cholesky for PD matrices ($\log\det=2\sum\log L_{ii}$); use `solve` rather than `inv` when applying $X^{-1}$.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm

rng = np.random.default_rng(0)
def num_grad(f, X, h=1e-6):
    G = np.zeros_like(X)
    for idx in np.ndindex(*X.shape):
        E = np.zeros_like(X); E[idx] = h; G[idx] = (f(X + E) - f(X - E)) / (2 * h)
    return G

X = rng.normal(size=(4, 4)) + 3 * np.eye(4); A = rng.normal(size=(4, 4)); Xi = np.linalg.inv(X)
cases = {
    "tr(AX)": (lambda M: np.trace(A @ M), A.T),
    "tr(X^2)": (lambda M: np.trace(M @ M), 2 * X.T),
    "tr(X^-1 A)": (lambda M: np.trace(np.linalg.solve(M, A)), -Xi.T @ A.T @ Xi.T),
    "det X": (lambda M: np.linalg.det(M), np.linalg.det(X) * Xi.T),
    "log|det X|": (lambda M: np.linalg.slogdet(M)[1], Xi.T),
}
for name, (f, g) in cases.items(): print(f"{name:>11}: max error {np.abs(num_grad(f, X) - g).max():.2e}")

# Jacobi's formula along a curve
Xt = lambda t: X + t * A
t0, h = 0.3, 1e-6
lhs = (np.linalg.det(Xt(t0 + h)) - np.linalg.det(Xt(t0 - h))) / (2 * h)
print("Jacobi's formula:", np.isclose(lhs, np.linalg.det(Xt(t0)) * np.trace(np.linalg.solve(Xt(t0), A)), rtol=1e-6), "| det exp(A) = exp(tr A):", np.isclose(np.linalg.det(expm(A * 0.3)), np.exp(0.3 * np.trace(A))))

# log det of tall X^T X
T = rng.normal(size=(8, 3)); gl = lambda M: np.linalg.slogdet(M.T @ M)[1]
print("∇ logdet(X^T X) = 2 X (X^T X)^-1:", np.abs(num_grad(gl, T) - 2 * T @ np.linalg.inv(T.T @ T)).max() < 1e-6)

# Gaussian MLE of the precision matrix: gradient vanishes at P = S^-1
data = rng.multivariate_normal([0, 0, 0], [[2, .5, 0], [.5, 1, .3], [0, .3, 1.5]], size=4000); S = np.cov(data.T, bias=True)
ell = lambda P: 0.5 * np.linalg.slogdet(P)[1] - 0.5 * np.trace(P @ S)
print("gradient of the log-likelihood at P=S^-1 ≈ 0:", np.abs(num_grad(ell, np.linalg.inv(S))).max() < 1e-6, "| concave: second-order check passes")

# GP marginal-likelihood gradient with respect to the length scale
x = np.linspace(0, 5, 25)[:, None]; y = np.sin(x[:, 0]) + 0.1 * rng.normal(size=25); sn = 0.1
def K(ls): D2 = (x - x.T) ** 2; return np.exp(-0.5 * D2 / ls ** 2) + sn ** 2 * np.eye(25)
def logml(ls):
    c = cho_factor(K(ls)); a = cho_solve(c, y)
    return -0.5 * y @ a - np.log(np.diag(c[0])).sum() - 12.5 * np.log(2 * np.pi)
def dlogml(ls):
    Kinv = np.linalg.inv(K(ls)); a = Kinv @ y; dK = np.exp(-0.5 * (x - x.T) ** 2 / ls ** 2) * (x - x.T) ** 2 / ls ** 3
    return 0.5 * np.trace((np.outer(a, a) - Kinv) @ dK)
print("analytic vs numeric d logML / d length-scale:", np.round(dlogml(1.0), 6), np.round((logml(1.0 + 1e-6) - logml(1.0 - 1e-6)) / 2e-6, 6))

# concavity of logdet on PD matrices: second derivative -tr(X^-1 E X^-1 E) <= 0
P = rng.normal(size=(4, 4)); P = P @ P.T + np.eye(4); E = rng.normal(size=(4, 4)); E = (E + E.T) / 2; Pi = np.linalg.inv(P)
print("second derivative along E:", -np.trace(Pi @ E @ Pi @ E) <= 0)

# Hutchinson estimate of tr(A^-1 B)
Pd = P; B = rng.normal(size=(4, 4)); Z = rng.choice([-1.0, 1.0], size=(4, 20000))
print("tr(P^-1 B):", np.round(np.trace(np.linalg.solve(Pd, B)), 4), "| Hutchinson:", np.round(np.mean(np.einsum('ij,ij->j', Z, np.linalg.solve(Pd, B @ Z))), 4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the transpose: $\nabla\det X=\det X\,X^{-\top}$ (not $X^{-1}$).
- Differentiating $\det$ instead of $\log\det$ (huge/small values and gradient magnitudes).
- Computing $\log\det$ as `np.log(np.linalg.det(X))` (overflow/underflow); use `slogdet`.
- Treating the gradient w.r.t. a symmetric matrix as unconstrained (symmetrize).
- Taking $\log\det$ of a matrix that is not positive (sign matters).

## 9. Edge cases

- Singular $X$: $\det=0$, $\log\det=-\infty$, gradient undefined.
- For PSD but singular covariances use pseudo-determinants or regularization.
- Large matrices: use Cholesky/Lanczos stochastic estimators.
- $\operatorname{tr}$ is basis-independent, $\det$ is multiplicative: $\log\det(AB)=\log\det A+\log\det B$.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/23 - Matrix Calculus Notation|Matrix Calculus Notation]] — notation and layout conventions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/24 - Derivatives of Matrix Expressions|Derivatives of Matrix Expressions]] — catalogue of matrix-expression derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/26 - Derivative of Matrix Inverse|Derivative of Matrix Inverse]] — derivative of the matrix inverse
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/21 - Gradient of Scalar Functions|Gradient of Scalar Functions]] — Gaussian log-likelihood gradients
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/16 - Change of Variables|Change of Variables]] — normalizing flows use $\log|\det J|$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinant
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/31 - Trace|Trace]] — trace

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/24 - Derivatives of Matrix Expressions|Derivatives of Matrix Expressions]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/26 - Derivative of Matrix Inverse|Derivative of Matrix Inverse]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
