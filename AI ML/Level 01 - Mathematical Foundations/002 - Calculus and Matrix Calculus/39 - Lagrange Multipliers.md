---
title: "Lagrange Multipliers"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Lagrange Multipliers

## 1. What is it?

The method of **Lagrange multipliers** finds extrema of $f(\mathbf{x})$ subject to equality constraints $g_i(\mathbf{x})=0$. Form the Lagrangian $\mathcal{L}(\mathbf{x},\boldsymbol\lambda)=f(\mathbf{x})-\sum_i\lambda_ig_i(\mathbf{x})$ (sign conventions vary) and solve $\nabla_{\mathbf{x}}\mathcal{L}=0$, $\nabla_{\boldsymbol\lambda}\mathcal{L}=0$. Geometrically at a constrained extremum the gradient of $f$ is a linear combination of constraint gradients: $\nabla f=\sum\lambda_i\nabla g_i$ (the level sets of $f$ and the constraint surface are tangent).

**KKT conditions** extend this to inequality constraints $h_j(\mathbf{x})\le0$: stationarity, primal/dual feasibility ($\mu_j\ge0$), and complementary slackness ($\mu_jh_j=0$).

The multiplier $\lambda_i$ has meaning: the **sensitivity** $\partial f^*/\partial c_i$ of the optimal value to relaxing the constraint $g_i=c_i$.

## 2. Why does it exist?

Constrained optimization is ubiquitous: SVMs (dual with KKT), PCA (maximize variance subject to unit norm), maximum entropy distributions (Gibbs/softmax distributions arise from entropy maximization with constraints), optimal transport, constrained RL, fairness constraints, regularization via constraint ($\|\mathbf{w}\|\le t$ equivalent to a penalty), and duality-based algorithms (ADMM, augmented Lagrangian).

## 3. When should I use it?

- PCA/eigenvalue problems as constrained maximization.
- Maximum-entropy derivations (softmax, Gaussian).
- SVM dual and kernel methods via KKT.
- Understanding penalty $\leftrightarrow$ constraint equivalence in regularization.

## 4. How does it work?

**Example**: maximize $xy$ subject to $x+y=10$: $\mathcal{L}=xy-\lambda(x+y-10)$; $y=\lambda$, $x=\lambda$, $x+y=10\Rightarrow x=y=5$, $\lambda=5$.

**PCA**: maximize $\mathbf{w}^\top\Sigma\mathbf{w}$ s.t. $\mathbf{w}^\top\mathbf{w}=1$: $\Sigma\mathbf{w}=\lambda\mathbf{w}$, so $\mathbf{w}$ is an eigenvector and $\lambda$ the variance captured.

**Max entropy**: maximize $-\sum p_i\log p_i$ s.t. $\sum p_i=1$, $\sum p_iE_i=\bar E$: $p_i\propto e^{-\beta E_i}$ (Gibbs/softmax).

**KKT for inequality**: minimize $f$ s.t. $h(\mathbf{x})\le0$: $\nabla f+\mu\nabla h=0$, $\mu\ge0$, $\mu h=0$ (inactive constraints have $\mu=0$).

**Duality**: dual function $d(\lambda)=\min_{\mathbf{x}}\mathcal{L}$; weak duality $d\le p^*$; strong duality holds for convex problems under Slater's condition. Ridge: $\min\|X\mathbf{w}-\mathbf{y}\|^2$ s.t. $\|\mathbf{w}\|^2\le t$ corresponds to penalty $\lambda\|\mathbf{w}\|^2$ with $\lambda$ the multiplier.

**Numerics**: augmented Lagrangian, SQP, interior-point, projected gradient.

## 5. Syntax, rules and mathematics

- Stationarity: $\nabla f=\sum\lambda_i\nabla g_i$ (needs constraint qualification: $\nabla g_i$ linearly independent).
- Second-order sufficient condition: Hessian of the Lagrangian positive definite on the tangent space of the constraints.
- Envelope theorem: $\frac{df^*}{dc}=\lambda$.
- Convex problems: KKT conditions are necessary and sufficient.
- Dual ascent: $\lambda\leftarrow\lambda+\rho\,g(\mathbf{x}(\lambda))$.
- KKT linear system for equality-constrained QP: $\begin{pmatrix}H&A^\top\\A&0\end{pmatrix}\begin{pmatrix}\mathbf{x}\\\boldsymbol\lambda\end{pmatrix}=\begin{pmatrix}-\mathbf{c}\\\mathbf{b}\end{pmatrix}$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.optimize.minimize(method='SLSQP', constraints=[{'type':'eq','fun':g}])`, `trust-constr`; solve KKT systems with `np.linalg.solve`; `cvxpy` for convex problems.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.optimize import minimize

x, y, lam = sp.symbols('x y lambda', real=True)
L = x * y - lam * (x + y - 10)
print("maximize xy s.t. x+y=10:", sp.solve([sp.diff(L, v) for v in (x, y, lam)], [x, y, lam]))

# PCA from a Lagrangian: top eigenvector maximizes w^T S w on the unit sphere
rng = np.random.default_rng(0); X = rng.normal(size=(500, 3)) @ np.array([[3, 1, 0], [0, 1, 0.5], [0, 0, 0.3]])
S = np.cov(X.T); w_eig = np.linalg.eigh(S)[1][:, -1]
res = minimize(lambda w: -w @ S @ w, np.ones(3) / np.sqrt(3), constraints=[{'type': 'eq', 'fun': lambda w: w @ w - 1}], method='SLSQP')
print("SLSQP solution matches the eigenvector:", np.allclose(np.abs(res.x), np.abs(w_eig), atol=1e-4), "| multiplier = eigenvalue:", np.round(-res.fun, 4), np.round(np.linalg.eigvalsh(S)[-1], 4))

# max-entropy distribution with a mean-energy constraint is a Gibbs distribution
E = np.array([0.0, 1.0, 2.0, 3.0]); target = 1.0
cons = [{'type': 'eq', 'fun': lambda p: p.sum() - 1}, {'type': 'eq', 'fun': lambda p: p @ E - target}]
r = minimize(lambda p: np.sum(p * np.log(p + 1e-15)), np.ones(4) / 4, constraints=cons, bounds=[(1e-9, 1)] * 4, method='SLSQP')
beta = -np.polyfit(E, np.log(r.x), 1)[0]; gibbs = np.exp(-beta * E) / np.exp(-beta * E).sum()
print("max-entropy solution:", np.round(r.x, 4), "| Gibbs form with beta =", np.round(beta, 3), ":", np.round(gibbs, 4))

# KKT system for an equality-constrained QP: min 1/2 x^T H x + c^T x s.t. A x = b
H = np.array([[2.0, 0.0], [0.0, 4.0]]); c = np.array([-2.0, -6.0]); A = np.array([[1.0, 1.0]]); b = np.array([1.0])
K = np.block([[H, A.T], [A, np.zeros((1, 1))]]); sol = np.linalg.solve(K, np.r_[-c, b])
print("KKT solve: x =", np.round(sol[:2], 4), "| lambda =", np.round(sol[2], 4))

# multiplier = sensitivity of the optimum to the constraint right-hand side (envelope theorem)
opt = lambda bb: (lambda s: 0.5 * s[:2] @ H @ s[:2] + c @ s[:2])(np.linalg.solve(K, np.r_[-c, bb]))
print("d f*/d b numeric:", np.round((opt(1.0 + 1e-6) - opt(1.0 - 1e-6)) / 2e-6, 5), "| -lambda (sign convention):", np.round(-sol[2], 5))

# inequality constraint: KKT with an inactive and an active constraint
f = lambda v: (v[0] - 2) ** 2 + (v[1] - 1) ** 2
for bound in (5.0, 1.0):
    rr = minimize(f, [0.0, 0.0], constraints=[{'type': 'ineq', 'fun': lambda v, b_=bound: b_ - (v[0] + v[1])}], method='SLSQP')
    print(f"constraint x+y <= {bound}: solution {np.round(rr.x, 4)} ({'active' if abs(rr.x.sum() - bound) < 1e-6 else 'inactive'})")

# ridge as a constrained problem: multiplier equals the penalty weight
Xr = rng.normal(size=(80, 4)); yr = Xr @ [1, -1, 0.5, 2] + 0.3 * rng.normal(size=80)
lam_pen = 5.0; w_pen = np.linalg.solve(Xr.T @ Xr + lam_pen * np.eye(4), Xr.T @ yr)
tnorm = w_pen @ w_pen
rc = minimize(lambda w: np.sum((Xr @ w - yr) ** 2), np.zeros(4), constraints=[{'type': 'ineq', 'fun': lambda w: tnorm - w @ w}], method='SLSQP')
print("constrained solution equals the ridge solution:", np.allclose(rc.x, w_pen, atol=1e-4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the constraint qualification (degenerate constraints).
- Treating all stationary points of $\mathcal{L}$ as maxima/minima without a second-order check.
- Sign confusion of multipliers across texts.
- Ignoring complementary slackness for inequality constraints.
- Using unconstrained gradient steps for constrained variables without projection.

## 9. Edge cases

- Non-convex problems may have multiple KKT points; duality gap can be positive.
- Constraints that are active at the solution have $\mu>0$; inactive have $\mu=0$.
- Redundant or inconsistent constraints break the method.
- Large problems: use specialized solvers (SQP, interior-point, ADMM).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradients parallel at constrained optima
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian of the Lagrangian for second-order conditions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/38 - Implicit Differentiation|Implicit Differentiation]] — implicit differentiation for optimality conditions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/45 - Convex Functions and Derivatives|Convex Functions and Derivatives]] — convexity guarantees strong duality
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — eigenvalue problems arise from constrained optimization
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/71 - Normal Equations|Normal Equations]] — normal equations as the unconstrained case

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/38 - Implicit Differentiation|Implicit Differentiation]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/40 - Leibniz Integral Rule|Leibniz Integral Rule]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
