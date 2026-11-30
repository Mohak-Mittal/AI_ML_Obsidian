---
title: "Calculus of Variations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Calculus of Variations

## 1. What is it?

The **calculus of variations** optimizes **functionals**, functions of functions such as $J[y]=\int_a^bF(x,y(x),y'(x))\,dx$, over a space of functions $y(x)$ (usually with fixed endpoints). The fundamental necessary condition for an extremum is the **Euler-Lagrange equation**: $\dfrac{\partial F}{\partial y}-\dfrac d{dx}\dfrac{\partial F}{\partial y'}=0$.

Intuition: ordinary calculus finds the *point* that minimizes a function; calculus of variations finds the *curve or function* that minimizes an integral: the shortest path (geodesic), the shape of a hanging chain, the path of light, the trajectory of a mechanical system (least action).

## 2. Why does it exist?

Variational thinking underlies much of ML: **variational inference** optimizes a functional over distributions ($\operatorname{ELBO}[q]$, KL divergence); **maximum entropy** distributions solve constrained variational problems; **Gaussian processes and splines** minimize smoothness functionals (RKHS norms); **optimal transport** (Benamou-Brenier) is a variational problem; **physics-informed** and **Hamiltonian/Lagrangian networks** use action principles; **neural ODE** training and optimal control apply Euler-Lagrange/Pontryagin; **diffusion models** have variational (ELBO/score matching) interpretations.

## 3. When should I use it?

- Variational inference and maximum-entropy derivations over distributions.
- Smoothing splines and regularized function fitting (minimize $\sum(y_i-f(x_i))^2+\lambda\int f''^2$).
- Geodesics and shortest paths; Lagrangian/Hamiltonian mechanics.
- Optimal control and trajectory optimization.

## 4. How does it work?

**Derivation sketch**: perturb $y\to y+\varepsilon\eta$ with $\eta(a)=\eta(b)=0$; the first variation $\delta J=\int(F_y\eta+F_{y'}\eta')dx=\int(F_y-\tfrac d{dx}F_{y'})\eta\,dx$ (integrate by parts); vanishing for all $\eta$ gives Euler-Lagrange.

**Examples**: (1) Shortest path: $F=\sqrt{1+y'^2}$: $\frac d{dx}\frac{y'}{\sqrt{1+y'^2}}=0\Rightarrow y'$ constant: a straight line. (2) Brachistochrone: cycloid. (3) Mechanics: $L=T-V$, EL gives Newton's equations.

**Maximum entropy** as a functional: maximize $H[p]=-\int p\log p$ subject to $\int p=1$, mean and variance constraints $\Rightarrow$ Gaussian. Functional derivative: $\delta H/\delta p=-\log p-1$.

**Variational inference**: $\operatorname{ELBO}[q]=\mathbb{E}_q[\log p(x,z)]-\mathbb{E}_q[\log q]$; stationary condition (mean-field): $\log q_j^*(z_j)=\mathbb{E}_{q_{-j}}[\log p(x,z)]+\text{const}$.

**Smoothing spline**: minimize $\sum(y_i-f(x_i))^2+\lambda\int f''(x)^2dx$; EL gives a piecewise cubic polynomial.

**Constraints**: isoperimetric problems use Lagrange multipliers for functionals.

## 5. Syntax, rules and mathematics

- Euler-Lagrange: $F_y-\frac d{dx}F_{y'}=0$ (with natural boundary conditions if endpoints are free).
- Higher-order: $F_y-\frac d{dx}F_{y'}+\frac{d^2}{dx^2}F_{y''}=0$.
- Several functions: one EL equation per component.
- Beltrami identity (no explicit $x$): $F-y'F_{y'}=\text{const}$.
- Functional derivative: $\frac{\delta J}{\delta y}=F_y-\frac d{dx}F_{y'}$.
- Second variation (Legendre condition) $F_{y'y'}\ge0$ for a minimum.
- Convex functionals have a unique minimizer (when it exists).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Numerics: discretize the functional on a grid (finite elements/differences) and optimize the finite-dimensional problem; or solve the EL ODE as a boundary value problem (`scipy.integrate.solve_bvp`).

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.optimize import minimize
from scipy.integrate import solve_bvp

# symbolic Euler-Lagrange equation for the arc length functional
x = sp.symbols('x'); y = sp.Function('y')
def euler_lagrange(F):
    return sp.simplify(sp.diff(F, y(x)) - sp.diff(sp.diff(F, y(x).diff(x)), x))
print("arc length EL equation:", euler_lagrange(sp.sqrt(1 + y(x).diff(x) ** 2)))
print("harmonic oscillator action EL:", euler_lagrange(sp.Rational(1, 2) * y(x).diff(x) ** 2 - sp.Rational(1, 2) * y(x) ** 2))

# discretize J[y] = ∫ sqrt(1 + y'^2) dx with y(0)=0, y(1)=1: the minimizer is the straight line
n = 40; xs = np.linspace(0, 1, n + 2); hh = xs[1] - xs[0]
def J(inner): yv = np.r_[0.0, inner, 1.0]; return np.sum(np.sqrt(hh ** 2 + np.diff(yv) ** 2))
res = minimize(J, np.random.default_rng(0).normal(size=n) * 0.2)
print("discretized minimizer deviates from the line by", np.round(np.abs(res.x - xs[1:-1]).max(), 6), "| length", np.round(res.fun, 6), "(sqrt 2 =", np.round(np.sqrt(2), 6), ")")

# smoothing spline as a variational problem: min sum (y_i - f_i)^2 + lam * ∫ f''^2 (on a grid)
rng = np.random.default_rng(1); N = 60; xg = np.linspace(0, 1, N); yobs = np.sin(2 * np.pi * xg) + 0.3 * rng.normal(size=N); hs = xg[1] - xg[0]
D2 = np.zeros((N - 2, N))
for i in range(N - 2): D2[i, i:i + 3] = [1, -2, 1]
D2 /= hs ** 2
for lam in (1e-9, 1e-7, 1e-5):
    fhat = np.linalg.solve(np.eye(N) + lam * D2.T @ D2, yobs)
    print(f"lambda={lam:.0e}: roughness {np.sum((D2 @ fhat) ** 2) * hs:10.2f}, error vs truth {np.sqrt(np.mean((fhat - np.sin(2 * np.pi * xg)) ** 2)):.3f}")

# maximum entropy given mean and variance is Gaussian: compare entropies on a grid
grid = np.linspace(-12, 12, 4001); dx = grid[1] - grid[0]
gauss = np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi)
laplace = np.exp(-np.abs(grid) * np.sqrt(2)) * np.sqrt(2) / 2                    # same variance 1
unif = np.where(np.abs(grid) < np.sqrt(3), 1 / (2 * np.sqrt(3)), 0.0)
ent = lambda p: -np.sum(p[p > 0] * np.log(p[p > 0])) * dx
print("entropies (unit variance): Gaussian", np.round(ent(gauss), 4), "| Laplace", np.round(ent(laplace), 4), "| uniform", np.round(ent(unif), 4))

# boundary value problem: the Euler-Lagrange equation of F = (y'^2 + y^2)/2 is y'' = y, with y(0)=0, y(1)=1
sol = solve_bvp(lambda t, Y: np.vstack([Y[1], Y[0]]), lambda ya, yb: np.array([ya[0], yb[0] - 1]), np.linspace(0, 1, 11), np.zeros((2, 11)))
print("solve_bvp vs sinh(x)/sinh(1):", np.round(np.abs(sol.sol(0.5)[0] - np.sinh(0.5) / np.sinh(1)), 8))

# mean-field variational inference as a functional optimization: KL(q||p) minimized over Gaussian q on a bimodal target
tgt = lambda t: 0.5 * np.exp(-0.5 * (t + 2) ** 2) / np.sqrt(2 * np.pi) + 0.5 * np.exp(-0.5 * (t - 2) ** 2) / np.sqrt(2 * np.pi)
def KL(params):
    m, ls = params; s = np.exp(ls); q = np.exp(-0.5 * ((grid - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    mask = q > 1e-300; return np.sum(q[mask] * (np.log(q[mask]) - np.log(tgt(grid[mask]) + 1e-300))) * dx
r = minimize(KL, [1.0, 0.0], method='Nelder-Mead'); print("best Gaussian q (reverse KL): mean", np.round(r.x[0], 3), "std", np.round(np.exp(r.x[1]), 3), "-> locks onto one mode")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting boundary conditions on the variation $\eta$.
- Confusing the Euler-Lagrange condition (necessary) with sufficiency (second variation).
- Treating the functional derivative like an ordinary partial derivative without integrating by parts.
- Ignoring constraints (use Lagrange multipliers for functionals).
- Assuming a minimizer exists in the chosen function space (regularity issues).

## 9. Edge cases

- Free endpoints lead to natural boundary conditions.
- Non-convex functionals have multiple extremals; EL solutions may be saddles.
- Discontinuous minimizers (shocks, phase boundaries) need weak formulations.
- Numerical discretizations may introduce spurious solutions or instability.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/17 - Fundamental Theorem of Calculus|Fundamental Theorem of Calculus]] — integration by parts and the fundamental theorem
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/18 - Differential Equations Basics|Differential Equations Basics]] — EL equations are differential equations
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/39 - Lagrange Multipliers|Lagrange Multipliers]] — Lagrange multipliers for constrained functionals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/19 - Ordinary Differential Equations|Ordinary Differential Equations]] — boundary value problems
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/46 - Special Functions|Special Functions]] — special functions appear in solutions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/42 - Score Function Estimator|Score Function Estimator]] — variational objectives with sampling estimators
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]] — quadratic forms as discretized quadratic functionals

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/49 - Sigmoid and Tanh Derivatives|Sigmoid and Tanh Derivatives]]
- **Next concept:** — (end of topic; next topic: 003 - Probability Theory)
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
