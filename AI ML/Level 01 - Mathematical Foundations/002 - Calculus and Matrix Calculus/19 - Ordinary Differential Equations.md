---
title: "Ordinary Differential Equations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Ordinary Differential Equations

## 1. What is it?

An **ordinary differential equation (ODE)** relates an unknown function $\mathbf{y}(t)$ of one variable to its derivatives. The standard form is a first-order system $\dot{\mathbf{y}}=\mathbf{f}(t,\mathbf{y})$, $\mathbf{y}(t_0)=\mathbf{y}_0$ (any higher-order ODE can be rewritten this way by adding variables). **Linear constant-coefficient systems** $\dot{\mathbf{y}}=A\mathbf{y}$ have the closed-form solution $\mathbf{y}(t)=e^{tA}\mathbf{y}_0$, whose behaviour is governed by the eigenvalues of $A$: $\operatorname{Re}\lambda<0$ decays, $\operatorname{Re}\lambda>0$ grows, imaginary parts oscillate.

Intuition: an ODE is a vector field; the solution is the path you trace by following the arrows.

## 2. Why does it exist?

ODEs model continuous-time dynamics: physics, epidemiology (SIR), chemical kinetics, control, pharmacology. In ML: gradient flow, **neural ODEs** (continuous-depth models where a network defines $\dot{\mathbf{h}}=f_\theta(\mathbf{h},t)$), continuous normalizing flows, diffusion-model probability-flow ODEs, state-space models (S4/Mamba use linear ODEs), neural controlled differential equations for irregular time series, and stability analysis of recurrent networks.

## 3. When should I use it?

- Simulating dynamical systems and fitting their parameters.
- Neural ODEs and continuous normalizing flows.
- Analyzing training dynamics as gradient flow.
- Linear state-space models and control.

## 4. How does it work?

**Linear systems**: $\dot{\mathbf{y}}=A\mathbf{y}$, with $A=V\Lambda V^{-1}$: $\mathbf{y}(t)=Ve^{\Lambda t}V^{-1}\mathbf{y}_0$. Complex eigenvalues $\alpha\pm i\omega$ give spirals; real parts give growth/decay. Stability: all $\operatorname{Re}\lambda_i<0$.

**Second-order to first-order**: $m\ddot x+c\dot x+kx=0$ becomes $\dot{\mathbf{y}}=\begin{pmatrix}0&1\\-k/m&-c/m\end{pmatrix}\mathbf{y}$ with $\mathbf{y}=(x,\dot x)$.

**Numerical solution**: explicit Euler $\mathbf{y}_{k+1}=\mathbf{y}_k+h\mathbf{f}$; Runge-Kutta (RK4: four slope evaluations per step, error $O(h^4)$); adaptive step (Dormand-Prince RK45); implicit methods (backward Euler, BDF/Radau) for stiff systems; symplectic integrators (leapfrog) for Hamiltonian systems.

**Neural ODE training**: the **adjoint sensitivity method** solves a backward ODE for $\mathbf{a}(t)=\partial L/\partial\mathbf{h}(t)$: $\dot{\mathbf{a}}=-\mathbf{a}^\top\partial_{\mathbf{h}}f$, giving gradients with $O(1)$ memory in depth.

**Nonlinear stability**: linearize at an equilibrium $\mathbf{f}(\mathbf{y}^*)=0$ using the Jacobian; eigenvalues decide local stability (Hartman-Grobman).

## 5. Syntax, rules and mathematics

- Existence/uniqueness: Lipschitz $\mathbf{f}$ (Picard-Lindelöf).
- Matrix exponential: $e^{tA}=\sum_k\frac{(tA)^k}{k!}$; $\frac d{dt}e^{tA}=Ae^{tA}$.
- Variation of constants: $\dot{\mathbf{y}}=A\mathbf{y}+\mathbf{g}(t)\Rightarrow\mathbf{y}(t)=e^{tA}\mathbf{y}_0+\int_0^te^{(t-s)A}\mathbf{g}(s)ds$.
- Local error of a method of order $p$: $O(h^{p+1})$; global $O(h^p)$.
- Euler stability on $\dot y=\lambda y$: need $|1+h\lambda|<1$ (so $h<2/|\lambda|$ for $\lambda<0$).
- Energy/Lyapunov functions $V(\mathbf{y})$ with $\dot V\le0$ prove stability.
- Hamiltonian systems conserve $H$; symplectic integrators nearly conserve it.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`solve_ivp(fun, t_span, y0, method, rtol, atol, t_eval, events, dense_output)`. `scipy.linalg.expm(A*t)` for linear systems. Tolerances `rtol=1e-6`, `atol=1e-9` are typical defaults for moderate accuracy.

## 7. My practical examples

```python
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

# linear system: closed form vs numerical solution
A = np.array([[0.0, 1.0], [-2.0, -0.3]]); y0 = np.array([1.0, 0.0]); T = 10.0
exact = expm(T * A) @ y0
num = solve_ivp(lambda t, y: A @ y, [0, T], y0, rtol=1e-10, atol=1e-12).y[:, -1]
print("expm(tA) y0 =", np.round(exact, 6), "| solve_ivp:", np.round(num, 6), "| eigenvalues:", np.round(np.linalg.eigvals(A), 3))

# method order: error vs step size for Euler and RK4
f = lambda t, y: -y + np.sin(t); y_ref = solve_ivp(f, [0, 5], [1.0], rtol=1e-12, atol=1e-14).y[0, -1]
def euler(h):
    y, t = 1.0, 0.0
    while t < 5 - 1e-12: y += h * f(t, y); t += h
    return y
def rk4(h):
    y, t = 1.0, 0.0
    while t < 5 - 1e-12:
        k1 = f(t, y); k2 = f(t + h / 2, y + h / 2 * k1); k3 = f(t + h / 2, y + h / 2 * k2); k4 = f(t + h, y + h * k3)
        y += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += h
    return y
for h in (0.1, 0.05, 0.025): print(f"h={h}: Euler error {abs(euler(h) - y_ref):.2e} | RK4 error {abs(rk4(h) - y_ref):.2e}")

# Euler stability limit h < 2/|lambda|
for h in (0.15, 0.25):
    y = 1.0
    for _ in range(100): y = y + h * (-10 * y)
    print(f"y'=-10y, h={h}: |y| after 100 steps = {abs(y):.2e}")

# SIR epidemic model
def sir(t, s, beta=0.4, gamma=0.1): S, I, R = s; return [-beta * S * I, beta * S * I - gamma * I, gamma * I]
sol = solve_ivp(sir, [0, 120], [0.99, 0.01, 0.0], t_eval=np.linspace(0, 120, 7), rtol=1e-8)
print("SIR infected fraction over time:", np.round(sol.y[1], 4), "| total conserved:", np.round(sol.y.sum(axis=0), 8)[:3])

# neural-ODE-style continuous depth: the flow of a small network
rng = np.random.default_rng(0); W = rng.normal(size=(2, 2)) * 0.8; b = rng.normal(size=2)
field = lambda t, h: np.tanh(W @ h + b)
traj = solve_ivp(field, [0, 3], [1.0, -1.0], dense_output=True, rtol=1e-8)
print("h(t) at t=0,1,2,3:", np.round(traj.sol(np.array([0, 1, 2, 3])).T, 4).tolist())

# adjoint sensitivity: gradient of L = h(T)^2 w.r.t. the decay rate theta in dh/dt = -theta h
theta, h0, T = 0.7, 2.0, 1.5
loss = lambda th: (h0 * np.exp(-th * T)) ** 2
analytic = 2 * (h0 * np.exp(-theta * T)) * (-T * h0 * np.exp(-theta * T))
print("analytic dL/dtheta:", np.round(analytic, 6), "| finite difference:", np.round((loss(theta + 1e-6) - loss(theta - 1e-6)) / 2e-6, 6))

# symplectic vs non-symplectic integrators on a harmonic oscillator
def energy_after(method, h=0.1, steps=2000):
    q, p = 1.0, 0.0
    for _ in range(steps):
        if method == "euler": q, p = q + h * p, p - h * q
        else: p -= h * q; q += h * p                  # symplectic Euler
    return 0.5 * (q * q + p * p)
print("energy after 2000 steps (start 0.5): euler", np.round(energy_after("euler"), 3), "| symplectic", np.round(energy_after("symp"), 4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using too large a step with explicit methods on fast-decaying components.
- Ignoring stiffness (thousands of tiny steps).
- Choosing tolerances too loose for chaotic or long-horizon problems.
- Forgetting to convert higher-order ODEs to first-order systems.
- Assuming numerical solutions of chaotic systems are accurate at long times.
- Mixing up initial value and boundary value problems.

## 9. Edge cases

- Finite-time blow-up ($y'=y^2$).
- Non-unique solutions when $\mathbf{f}$ is not Lipschitz.
- Discontinuous right-hand sides (switching) need event detection.
- Neural ODE solver steps vary with input, complicating batching and timing.
- Conservative systems drift in energy with non-symplectic schemes.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/18 - Differential Equations Basics|Differential Equations Basics]] — differential equation basics
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/20 - Partial Differential Equations Basics|Partial Differential Equations Basics]] — partial differential equations extend ODEs
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/17 - Fundamental Theorem of Calculus|Fundamental Theorem of Calculus]] — solutions are integrals of the rate
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobians linearize nonlinear ODEs
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition gives $e^{tA}$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — eigenvalues determine stability
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]] — the adjoint method is reverse-mode differentiation in continuous time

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/18 - Differential Equations Basics|Differential Equations Basics]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/20 - Partial Differential Equations Basics|Partial Differential Equations Basics]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
