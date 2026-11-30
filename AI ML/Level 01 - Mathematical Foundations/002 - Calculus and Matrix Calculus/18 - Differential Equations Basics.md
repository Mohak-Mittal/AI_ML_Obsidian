---
title: "Differential Equations Basics"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Differential Equations Basics

## 1. What is it?

A **differential equation (DE)** is an equation relating a function to its derivatives. An **ordinary** DE (ODE) involves derivatives with respect to one variable (e.g. $y'=ky$); a **partial** DE (PDE) involves several (e.g. $u_t=u_{xx}$). The **order** is the highest derivative present; a DE is **linear** if the unknown and its derivatives appear only to the first power and are not multiplied together. A **solution** is a function that satisfies the equation; a **general solution** contains arbitrary constants; an **initial value problem (IVP)** fixes them with initial conditions $y(t_0)=y_0$.

Intuition: instead of describing a quantity directly, describe how it changes; the solution is the quantity's whole trajectory.

## 2. Why does it exist?

Dynamics are described by DEs: population growth, radioactive decay, physical laws, pharmacokinetics, circuit analysis, diffusion. In ML: gradient flow $\dot{\boldsymbol\theta}=-\nabla L(\boldsymbol\theta)$ (continuous-time view of training), neural ODEs, diffusion/score-based generative models (SDE/ODE), state-space models and Kalman filters, physics-informed neural networks, and continuous-time RNNs.

## 3. When should I use it?

- Modeling dynamical systems and time evolution.
- Analyzing optimization as the gradient-flow ODE.
- Continuous-depth/continuous-time neural models.
- Diffusion model sampling and stochastic differential equations.

## 4. How does it work?

**Classification**: order, linearity, homogeneity, autonomous ($\dot y=f(y)$) vs non-autonomous, ODE vs PDE, deterministic vs stochastic.

**Separable ODEs** $y'=g(x)h(y)$: $\int\frac{dy}{h(y)}=\int g(x)dx$. Example: $y'=ky\Rightarrow y=y_0e^{kt}$ (exponential growth/decay).

**First-order linear** $y'+p(t)y=q(t)$: multiply by the integrating factor $\mu(t)=e^{\int p}$: $(\mu y)'=\mu q$.

**Logistic equation** $y'=ry(1-y/K)$: sigmoid solution, saturating growth. **Harmonic oscillator** $y''+\omega^2y=0$: $y=A\cos\omega t+B\sin\omega t$.

**Equilibria and stability**: $f(y^*)=0$; stable if $f'(y^*)<0$. **Gradient flow** on a quadratic converges to the minimum like $e^{-\lambda t}$ along each Hessian eigendirection.

**Existence and uniqueness (Picard-Lindelöf)**: if $f$ is Lipschitz in $y$, the IVP $y'=f(t,y),\ y(t_0)=y_0$ has a unique local solution.

## 5. Syntax, rules and mathematics

- Linear superposition: solutions of a linear homogeneous DE form a vector space; general solution of a nonhomogeneous DE $=$ particular $+$ homogeneous.
- Characteristic equation for $ay''+by'+cy=0$: roots $r$ give $e^{rt}$; complex roots give oscillations.
- Euler's method: $y_{k+1}=y_k+hf(t_k,y_k)$ (global error $O(h)$); RK4 error $O(h^4)$.
- Stiffness: widely separated time scales force tiny steps in explicit solvers.
- Gradient flow vs gradient descent: GD with step $\eta$ is Euler for $\dot\theta=-\nabla L$.
- Nonlinear systems: linearize at equilibria using the Jacobian; eigenvalues decide stability.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.integrate.solve_ivp(fun, t_span, y0, method='RK45'|'LSODA'|'Radau', t_eval, rtol, atol)`; `sp.dsolve(eq, y(x))` for symbolic solutions.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

t = sp.symbols('t'); y = sp.Function('y')
print("y' = k y         :", sp.dsolve(sp.Eq(y(t).diff(t), 2 * y(t)), y(t)))
print("y' + y = sin t   :", sp.dsolve(sp.Eq(y(t).diff(t) + y(t), sp.sin(t)), y(t)))
print("y'' + 4y = 0     :", sp.dsolve(sp.Eq(y(t).diff(t, 2) + 4 * y(t), 0), y(t)))
print("logistic         :", sp.dsolve(sp.Eq(y(t).diff(t), y(t) * (1 - y(t))), y(t)))

# Euler vs exact solution of y' = -2y, y(0)=1
for h in (0.2, 0.1, 0.05):
    n = int(2 / h); yy = 1.0
    for _ in range(n): yy += h * (-2 * yy)
    print(f"Euler h={h}: error at t=2 {abs(yy - np.exp(-4)):.2e}")

# SciPy solver: harmonic oscillator conserves energy
osc = solve_ivp(lambda tt, s: [s[1], -s[0]], [0, 20], [1.0, 0.0], rtol=1e-10, atol=1e-12, t_eval=np.linspace(0, 20, 5))
print("energy along the trajectory:", (osc.y[0] ** 2 + osc.y[1] ** 2).round(8))

# gradient flow = continuous-time gradient descent
A = np.array([[3.0, 1.0], [1.0, 2.0]]); b = np.array([1.0, -1.0])
flow = solve_ivp(lambda tt, w: -(A @ w - b), [0, 10], [4.0, 4.0], rtol=1e-9)
print("gradient flow endpoint:", flow.y[:, -1].round(5), "| minimizer:", np.linalg.solve(A, b).round(5))
w = np.array([4.0, 4.0])
for _ in range(1000): w = w - 0.01 * (A @ w - b)
print("gradient descent (eta=0.01, 1000 steps = time 10):", w.round(5))

# stability by linearization: Lotka-Volterra equilibrium
def lv(tt, s, a=1.0, b_=0.5, c=0.5, d=0.2): return [a * s[0] - b_ * s[0] * s[1], -c * s[1] + d * s[0] * s[1]]
xe, ye = 0.5 / 0.2, 1.0 / 0.5
Jeq = np.array([[1.0 - 0.5 * ye, -0.5 * xe], [0.2 * ye, -0.5 + 0.2 * xe]]); print("equilibrium eigenvalues:", np.linalg.eigvals(Jeq).round(4), "(purely imaginary: centre)")

# stiff equation needs an implicit method
stiff = lambda tt, s: [-1000 * (s[0] - np.cos(tt))]
for m in ("RK45", "Radau"):
    sol = solve_ivp(stiff, [0, 2], [0.0], method=m, rtol=1e-6); print(f"{m}: function evaluations {sol.nfev}")

# existence/uniqueness failure: y' = sqrt|y| has non-unique solutions from y(0)=0 (not Lipschitz at 0)
print("y=0 and y=t^2/4 both solve y'=sqrt(y), y(0)=0:", np.isclose(2 * 1.5 / 4, np.sqrt(1.5**2 / 4)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mixing up order and degree, or ODE and PDE.
- Forgetting initial conditions (general solution has constants).
- Using explicit Euler with a step that is too large (instability).
- Using non-stiff solvers on stiff problems.
- Dividing by $h(y)$ in separable equations and losing constant solutions ($h(y^*)=0$).
- Treating gradient descent as exactly equal to gradient flow.

## 9. Edge cases

- Non-Lipschitz right-hand sides can have multiple solutions.
- Solutions can blow up in finite time ($y'=y^2$).
- Chaotic systems (Lorenz) are sensitive to initial conditions; numerical solutions diverge from the true trajectory quickly.
- Stiff systems require implicit methods.
- Discontinuous forcing needs event handling.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/19 - Ordinary Differential Equations|Ordinary Differential Equations]] — ordinary differential equations in detail
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/20 - Partial Differential Equations Basics|Partial Differential Equations Basics]] — partial differential equations
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/17 - Fundamental Theorem of Calculus|Fundamental Theorem of Calculus]] — solutions use the fundamental theorem
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/13 - Integrals|Integrals]] — integration solves separable equations
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic gradient noise gives SDE models
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient flow follows the negative gradient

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/17 - Fundamental Theorem of Calculus|Fundamental Theorem of Calculus]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/19 - Ordinary Differential Equations|Ordinary Differential Equations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
