---
title: "Partial Differential Equations Basics"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Partial Differential Equations Basics

## 1. What is it?

A **partial differential equation (PDE)** relates a function $u(x_1,\dots,x_n)$ of several variables to its partial derivatives. Canonical second-order linear PDEs: **heat/diffusion** $u_t=\alpha u_{xx}$ (parabolic), **wave** $u_{tt}=c^2u_{xx}$ (hyperbolic), **Laplace/Poisson** $\nabla^2u=0$ or $=\rho$ (elliptic). Solutions require **boundary conditions** (Dirichlet: value; Neumann: derivative; periodic) and, for time-dependent problems, initial conditions.

Intuition: ODEs describe change in time at one location; PDEs describe how a field varies in space and time together, with every point influenced by its neighbours.

## 2. Why does it exist?

PDEs describe diffusion, waves, fluids, electromagnetism and quantum mechanics. In ML: **score-based/diffusion generative models** (Fokker-Planck PDE for density evolution), physics-informed neural networks (PINNs: loss includes the PDE residual), neural operators (Fourier Neural Operator learns solution maps), graph diffusion (heat equation on graphs), image processing (anisotropic diffusion, denoising), Hamilton-Jacobi-Bellman in control and RL, and optimal transport (continuity equation).

## 3. When should I use it?

- Modelling spatiotemporal fields (heat, fluids, waves).
- PINNs and neural operators for scientific ML.
- Diffusion processes: heat kernel, Fokker-Planck, forward/reverse diffusion.
- Image smoothing/denoising and graph Laplacian smoothing.

## 4. How does it work?

**Heat equation** on $[0,\pi]$ with $u(0)=u(\pi)=0$: separation of variables gives $u(x,t)=\sum_nb_ne^{-\alpha n^2t}\sin(nx)$; high frequencies decay faster (smoothing).

**Numerical solution (finite differences)**: discretize $x_j=j\Delta x$; explicit scheme $u_j^{k+1}=u_j^k+r(u_{j+1}^k-2u_j^k+u_{j-1}^k)$ with $r=\alpha\Delta t/\Delta x^2$; stable iff $r\le\tfrac12$ (CFL-type condition). Implicit (Crank-Nicolson) is unconditionally stable.

**Poisson equation** $\nabla^2u=f$ discretizes to the linear system $Lu=f$ with the Laplacian matrix (the same operator as the graph Laplacian on a grid); solve with sparse/iterative methods.

**PINNs**: minimize $\sum|\mathcal{N}[u_\theta](x_i)|^2+\sum|u_\theta(x_b)-g|^2$ using autodiff to compute derivatives of the network w.r.t. inputs.

**Fokker-Planck/diffusion models**: $dx=f\,dt+g\,dW$ has density evolution $\partial_tp=-\nabla\cdot(fp)+\tfrac12g^2\nabla^2p$; the reverse process uses the score $\nabla\log p_t$.

## 5. Syntax, rules and mathematics

- Linear PDEs obey superposition.
- Well-posedness (Hadamard): existence, uniqueness, continuous dependence on data (the backward heat equation is ill-posed).
- Fourier/eigenfunction expansions solve linear PDEs on simple domains.
- Heat kernel: $u(x,t)=\int G(x-y,t)u_0(y)dy$, $G=\frac1{\sqrt{4\pi\alpha t}}e^{-x^2/(4\alpha t)}$ (a Gaussian).
- Wave equation d'Alembert: $u=f(x-ct)+g(x+ct)$.
- Maximum principle for Laplace/heat equations.
- Discrete Laplacian: $\frac{u_{j+1}-2u_j+u_{j-1}}{\Delta x^2}$ with error $O(\Delta x^2)$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Grid size $\Delta x,\Delta t$, scheme (explicit/implicit), boundary conditions, solver tolerance. Libraries: `scipy.sparse.linalg.spsolve`, FEniCS, `py-pde`, DeepXDE/PINN frameworks.

## 7. My practical examples

```python
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

# 1-D heat equation: explicit finite differences vs exact Fourier solution
alpha, L, nx = 1.0, np.pi, 101; dx = L / (nx - 1); x = np.linspace(0, L, nx)
u0 = np.sin(x) + 0.5 * np.sin(5 * x); T = 0.2
exact = np.exp(-alpha * T) * np.sin(x) + 0.5 * np.exp(-alpha * 25 * T) * np.sin(5 * x)
def explicit(r_target):
    dt = r_target * dx**2 / alpha; steps = int(round(T / dt)); u = u0.copy(); r = alpha * dt / dx**2
    for _ in range(steps): u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2]); u[0] = u[-1] = 0
    return u, r
for r in (0.4, 0.5, 0.52):
    u, rr = explicit(r); print(f"r={rr:.2f}: max error {np.max(np.abs(u - exact)):.2e}" + ("  (unstable!)" if np.max(np.abs(u)) > 10 else ""))

# implicit (backward Euler) is stable for large time steps
n = nx - 2; Lap = sp.diags([1, -2, 1], [-1, 0, 1], shape=(n, n)) / dx**2
dt = 0.01; M = (sp.eye(n) - alpha * dt * Lap).tocsc(); u = u0[1:-1].copy()
for _ in range(int(T / dt)): u = spsolve(M, u)
print("implicit error with dt = 0.01 (r ≈", np.round(alpha * dt / dx**2, 1), "):", np.round(np.max(np.abs(u - exact[1:-1])), 4))

# smoothing: high frequencies decay faster
print("mode amplitudes after time", T, ":", np.round([np.exp(-alpha * k * k * T) for k in (1, 5)], 6))

# Poisson equation in 2-D on a unit square (Dirichlet 0), solution of -Δu = 2π² sin(πx) sin(πy)
N = 50; h = 1 / (N + 1); I = sp.eye(N); T1 = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(N, N))
Lap2 = (sp.kron(I, T1) + sp.kron(T1, I)) / h**2
xs = np.linspace(h, 1 - h, N); X, Y = np.meshgrid(xs, xs, indexing='ij')
f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
U = spsolve(Lap2.tocsc(), f.ravel()).reshape(N, N)
print("Poisson max error vs sin(πx)sin(πy):", np.round(np.abs(U - np.sin(np.pi * X) * np.sin(np.pi * Y)).max(), 6))

# heat kernel: diffusion of a delta is a Gaussian with variance 2 alpha t
xs = np.linspace(-10, 10, 2001); t_ = 0.5; G = np.exp(-xs**2 / (4 * t_)) / np.sqrt(4 * np.pi * t_)
print("kernel integrates to 1:", np.round(np.trapezoid(G, xs), 6), "| variance:", np.round(np.trapezoid(xs**2 * G, xs), 4), "(2αt = 1.0)")

# graph heat diffusion = smoothing with the graph Laplacian
A = np.zeros((6, 6)); 
for i in range(5): A[i, i + 1] = A[i + 1, i] = 1
Lg = np.diag(A.sum(1)) - A; sig = np.array([1.0, -1, 1, -1, 1, -1])
from scipy.linalg import expm
print("signal energy before/after diffusion t=0.5:", np.round(np.linalg.norm(sig), 3), np.round(np.linalg.norm(expm(-0.5 * Lg) @ sig), 3))

# ill-posedness: the backward heat equation amplifies noise
noise = 1e-6 * np.sin(20 * x); amp = np.exp(alpha * 400 * 0.2)
print("noise amplification when running the heat equation backward for T=0.2:", f"{amp:.1e}")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Violating the stability condition of explicit schemes ($r\le1/2$).
- Ignoring or mis-specifying boundary conditions.
- Confusing ODE and PDE solvers (method of lines turns PDEs into stiff ODE systems).
- Training PINNs with poorly balanced loss terms.
- Applying the backward heat equation (ill-posed).
- Using too coarse a grid for sharp features/shocks.

## 9. Edge cases

- Nonlinear PDEs (Burgers, Navier-Stokes) can develop shocks or singularities.
- Boundary layers and discontinuities demand adaptive grids/upwinding.
- Non-smooth initial data are smoothed instantly by parabolic equations.
- Neural operators generalize across resolutions only within trained regimes.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/18 - Differential Equations Basics|Differential Equations Basics]] — differential equation basics
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/19 - Ordinary Differential Equations|Ordinary Differential Equations]] — ODEs are the one-variable case
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/06 - Partial Derivatives|Partial Derivatives]] — partial derivatives define PDEs
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient and Laplacian operators
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/41 - Reparameterization and Pathwise Derivatives|Reparameterization and Pathwise Derivatives]] — reparameterized sampling of diffusion processes
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — SDE view of stochastic gradients
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]] — sparse matrices discretize PDE operators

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/19 - Ordinary Differential Equations|Ordinary Differential Equations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/21 - Gradient of Scalar Functions|Gradient of Scalar Functions]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
