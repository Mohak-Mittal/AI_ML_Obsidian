---
title: "Implicit Differentiation"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Implicit Differentiation

## 1. What is it?

**Implicit differentiation** computes derivatives of functions defined implicitly by an equation. If $F(\mathbf{x},\mathbf{y})=\mathbf{0}$ defines $\mathbf{y}=\mathbf{y}(\mathbf{x})$ locally, the **implicit function theorem** says that when $\partial F/\partial\mathbf{y}$ is invertible, $\dfrac{d\mathbf{y}}{d\mathbf{x}}=-\left(\dfrac{\partial F}{\partial\mathbf{y}}\right)^{-1}\dfrac{\partial F}{\partial\mathbf{x}}$. In one variable: from $F(x,y)=0$, $\dfrac{dy}{dx}=-\dfrac{F_x}{F_y}$.

Intuition: you do not need an explicit formula for $y(x)$; differentiate the constraint itself and solve for the unknown derivative.

## 2. Why does it exist?

Many ML components are defined implicitly: **fixed points** (deep equilibrium models), **optimization problems** (bilevel optimization, hyperparameter gradients, differentiable optimization layers), **solutions of equations** (implicit ODE/PDE solvers, root finders), **normalizing flows with implicit inverses** and **energy-based models**. Implicit differentiation gives gradients without storing or backpropagating through iterative solver steps: constant memory and exact derivatives at the solution.

## 3. When should I use it?

- Deep equilibrium models: $\mathbf{z}^*=f_\theta(\mathbf{z}^*,\mathbf{x})$.
- Hyperparameter optimization: $\mathbf{w}^*(\lambda)=\arg\min L_{\text{train}}(\mathbf{w},\lambda)$, differentiate validation loss through $\mathbf{w}^*$.
- Differentiable optimization layers (OptNet, cvxpylayers), meta-learning (iMAML).
- Geometry: slopes of curves defined by equations; sensitivity of equilibria.

## 4. How does it work?

**Curves**: circle $x^2+y^2=1$: $2x+2yy'=0\Rightarrow y'=-x/y$.

**Argmin**: for $\mathbf{w}^*(\lambda)=\arg\min_{\mathbf{w}}L(\mathbf{w},\lambda)$, optimality $\nabla_{\mathbf{w}}L(\mathbf{w}^*,\lambda)=0$. Differentiate in $\lambda$: $H\,\dfrac{d\mathbf{w}^*}{d\lambda}+\dfrac{\partial^2L}{\partial\mathbf{w}\partial\lambda}=0\Rightarrow\dfrac{d\mathbf{w}^*}{d\lambda}=-H^{-1}\dfrac{\partial^2L}{\partial\mathbf{w}\partial\lambda}$.

**Hypergradient**: $\dfrac{dL_{\text{val}}}{d\lambda}=-\nabla_{\mathbf{w}}L_{\text{val}}^\top H^{-1}\dfrac{\partial^2L_{\text{train}}}{\partial\mathbf{w}\partial\lambda}$ (solve a linear system with $H$ using conjugate gradients and Hessian-vector products; never form $H^{-1}$).

**Fixed points**: $\mathbf{z}^*=f(\mathbf{z}^*,\theta)$: $\dfrac{d\mathbf{z}^*}{d\theta}=(I-\partial_{\mathbf{z}}f)^{-1}\partial_\theta f$; backward pass solves $(I-\partial_{\mathbf{z}}f)^\top\mathbf{u}=\bar{\mathbf{z}}$ iteratively.

**Contrast**: unrolled differentiation backpropagates through every solver iteration (memory grows, may be inexact if the solver has not converged).

## 5. Syntax, rules and mathematics

- Implicit function theorem: if $F(\mathbf{a},\mathbf{b})=0$ and $F_{\mathbf{y}}(\mathbf{a},\mathbf{b})$ invertible then a unique smooth $\mathbf{y}(\mathbf{x})$ exists near $\mathbf{a}$ with $J_{\mathbf{y}}=-F_{\mathbf{y}}^{-1}F_{\mathbf{x}}$.
- Reverse mode: $\bar{\mathbf{x}}=-F_{\mathbf{x}}^\top F_{\mathbf{y}}^{-\top}\bar{\mathbf{y}}$ (one linear solve with the transpose).
- Cost: one linear solve independent of solver iterations.
- Requires accurate solutions (otherwise errors in the derivative).
- Conditioning: $\|F_{\mathbf{y}}^{-1}\|$ large means sensitive solutions (near bifurcations).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Implementation: custom autograd functions (`torch.autograd.Function`), `jax.custom_vjp`/`jaxopt.implicit_diff`; solve the adjoint system with CG/GMRES using HVPs.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.sparse.linalg import cg, LinearOperator

x, y = sp.symbols('x y')
F = x**2 + y**2 - 1
print("circle: dy/dx =", sp.simplify(-sp.diff(F, x) / sp.diff(F, y)), "(= -x/y)")
F2 = x**3 + y**3 - 3 * x * y   # folium of Descartes
print("folium: dy/dx =", sp.simplify(-sp.diff(F2, x) / sp.diff(F2, y)))

# argmin sensitivity: ridge regression w*(lambda); hypergradient of the validation loss
rng = np.random.default_rng(0)
Xt, Xv = rng.normal(size=(60, 5)), rng.normal(size=(40, 5)); wt = rng.normal(size=5)
yt, yv = Xt @ wt + 0.5 * rng.normal(size=60), Xv @ wt + 0.5 * rng.normal(size=40)
wstar = lambda lam: np.linalg.solve(Xt.T @ Xt + lam * np.eye(5), Xt.T @ yt)
Lval = lambda lam: 0.5 * np.mean((Xv @ wstar(lam) - yv) ** 2)
lam = 3.0; w = wstar(lam); H = Xt.T @ Xt + lam * np.eye(5)
dw_dlam = -np.linalg.solve(H, w)                             # -H^-1 * d(grad)/d(lambda) = -H^-1 w
gval = Xv.T @ (Xv @ w - yv) / len(yv)
hypergrad = gval @ dw_dlam
print("implicit hypergradient:", np.round(hypergrad, 8), "| numeric:", np.round((Lval(lam + 1e-6) - Lval(lam - 1e-6)) / 2e-6, 8))

# Same hypergradient using only Hessian-vector products and conjugate gradients (no matrix inverse)
hvp = lambda v: Xt.T @ (Xt @ v) + lam * v
sol, info = cg(LinearOperator((5, 5), matvec=hvp), gval, rtol=1e-12)
print("CG-based hypergradient:", np.round(-sol @ w, 8), "(converged:", info == 0, ")")

# fixed-point (deep-equilibrium) layer: z* = tanh(W z* + U x), gradient via implicit differentiation
n = 4; W = rng.normal(size=(n, n)) * 0.3; U = rng.normal(size=(n, 3)); xin = rng.normal(size=3)
def solve_fp(W, tol=1e-14):
    z = np.zeros(n)
    for _ in range(500):
        zn = np.tanh(W @ z + U @ xin)
        if np.linalg.norm(zn - z) < tol: break
        z = zn
    return zn
zs = solve_fp(W); Dm = np.diag(1 - zs ** 2)                  # tanh'
c = rng.normal(size=n); Ls = lambda W_: c @ solve_fp(W_)
# dL/dW via the adjoint of (I - D W)
u = np.linalg.solve((np.eye(n) - Dm @ W).T, c); gW = np.outer(Dm @ u, zs)
numW = np.zeros_like(W)
for i, j in np.ndindex(n, n):
    E = np.zeros_like(W); E[i, j] = 1e-6; numW[i, j] = (Ls(W + E) - Ls(W - E)) / 2e-6
print("DEQ implicit gradient vs numeric:", np.abs(gW - numW).max())

# unrolled differentiation through a truncated solver is inexact; implicit is exact at convergence
def unrolled_grad(k):
    z = np.zeros(n); J = np.zeros((n, n * n))               # d z / d vec(W)
    for _ in range(k):
        pre = W @ z + U @ xin; D = np.diag(1 - np.tanh(pre) ** 2)
        dpre = np.kron(np.eye(n), z[None, :]) + W @ J         # d pre / d vec(W)
        J = D @ dpre; z = np.tanh(pre)
    return (c @ J).reshape(n, n)
for k in (3, 10, 60): print(f"unrolled {k:>2} steps: error {np.abs(unrolled_grad(k) - gW).max():.2e}")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Differentiating through an unconverged solver and calling it exact.
- Forming and inverting the Hessian for large problems.
- Ignoring the invertibility condition (singular $F_{\mathbf{y}}$ means no unique implicit function).
- Mixing partial and total derivatives.
- Forgetting the transposed solve in reverse mode.

## 9. Edge cases

- Singular Jacobian at bifurcations: solution branches, derivatives blow up.
- Multiple solutions: the implicit function is only local.
- Non-smooth fixed points (ReLU): subgradients.
- Inaccurate inner solves bias hypergradients; use tight tolerances or analyze the error.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobians in the implicit function theorem
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/26 - Derivative of Matrix Inverse|Derivative of Matrix Inverse]] — derivative of the inverse enables the formula
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/37 - Higher-Order Derivatives|Higher-Order Derivatives]] — second derivatives appear in argmin sensitivities
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — VJPs and adjoint solves
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/39 - Lagrange Multipliers|Lagrange Multipliers]] — Lagrange multipliers are implicit optimality conditions
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — linear systems are solved at each step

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/37 - Higher-Order Derivatives|Higher-Order Derivatives]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/39 - Lagrange Multipliers|Lagrange Multipliers]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
