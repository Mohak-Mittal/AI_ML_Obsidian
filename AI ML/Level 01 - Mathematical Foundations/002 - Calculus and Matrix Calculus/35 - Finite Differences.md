---
title: "Finite Differences"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Finite Differences

## 1. What is it?

**Finite differences** approximate derivatives by combining function values at nearby grid points with weights derived from Taylor expansions. The classic stencils: forward $\frac{f(x+h)-f(x)}h$, backward $\frac{f(x)-f(x-h)}h$, central $\frac{f(x+h)-f(x-h)}{2h}$ (first derivative) and $\frac{f(x+h)-2f(x)+f(x-h)}{h^2}$ (second derivative). Higher accuracy uses wider stencils; the same weights discretize derivatives in PDE solvers (Laplacian, gradient) and image processing (Sobel, Laplacian filters).

A finite-difference formula is characterized by its **stencil** (which points), **weights** and **order of accuracy** $p$ (error $O(h^p)$).

## 2. Why does it exist?

They are the basis of numerical PDE solvers (heat, wave, Poisson), derivative-free gradient estimation, image gradients/edges, discretized differential operators in physics-informed models, and the stencil view of convolution (a convolution kernel $[1,-2,1]$ is the second derivative). Knowing orders of accuracy and stability conditions is essential when simulating dynamics or validating gradients.

## 3. When should I use it?

- Discretizing derivatives on grids (PDEs, ODE integrators).
- Image gradient/edge/Laplacian filters.
- Hessian/Jacobian approximation when AD is not available.
- Deriving schemes via Taylor series and undetermined coefficients.

## 4. How does it work?

**Deriving weights**: to get $f'(x)\approx\sum_jw_jf(x+jh)$, impose the Taylor conditions: $\sum w_j=0$, $\sum jw_j=1/h$, $\sum j^kw_j=0$ for higher $k$ up to the desired order. Solve the small linear (Vandermonde) system.

**Common stencils**
- Forward, $O(h)$: $[-1,1]/h$ at $\{0,1\}$.
- Central, $O(h^2)$: $[-1,0,1]/(2h)$.
- 5-point central, $O(h^4)$: $[1,-8,0,8,-1]/(12h)$.
- Second derivative, $O(h^2)$: $[1,-2,1]/h^2$; $O(h^4)$: $[-1,16,-30,16,-1]/(12h^2)$.
- Laplacian (2-D 5-point): $\frac{u_{i+1,j}+u_{i-1,j}+u_{i,j+1}+u_{i,j-1}-4u_{ij}}{h^2}$.

**Boundaries**: use one-sided stencils of the same order.

**Convergence check**: halving $h$ should reduce error by $2^p$; the observed order (slope on a log-log plot) validates the implementation.

**Stability for time-dependent PDEs**: explicit schemes need CFL-type conditions ($\Delta t\le\Delta x^2/(2\alpha)$ for 1-D heat).

## 5. Syntax, rules and mathematics

- Forward/backward: first order; central: second order.
- Error constants: central first-derivative $\tfrac{h^2}6f'''$; forward $\tfrac h2f''$.
- Stencil weights from the Vandermonde system $\sum_jw_jj^k=k!\,\delta_{k,m}/h^m$.
- Matrix form: differentiation matrix $D$ (banded Toeplitz) so $\mathbf{f}'\approx D\mathbf{f}$; $D^2$ approximates the second derivative.
- Round-off amplification $\propto\varepsilon/h^m$ for the $m$-th derivative.
- Convolution view: applying the stencil is a cross-correlation with the weight vector.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.gradient(f, h, edge_order=2)` for samples; `scipy.ndimage.convolve` with stencil kernels; `findiff`, `scipy.differentiate`. Specify grid spacing $h$ explicitly to avoid unit errors.

## 7. My practical examples

```python
import numpy as np
from math import factorial
from scipy.ndimage import convolve1d, convolve

f = lambda x: np.sin(3 * x) * np.exp(-x); fp = lambda x: np.exp(-x) * (3 * np.cos(3 * x) - np.sin(3 * x))
fpp = lambda x: np.exp(-x) * (-9 * np.sin(3 * x) - 6 * np.cos(3 * x) + np.sin(3 * x))

def stencil_weights(offsets, order):
    # solve sum_j w_j * j^k = k! * delta(k, order)  for k = 0..len-1
    j = np.array(offsets, float); V = np.vander(j, len(j), increasing=True).T
    rhs = np.zeros(len(j)); rhs[order] = factorial(order)
    return np.linalg.solve(V, rhs)
print("central 3-point  d/dx  :", stencil_weights([-1, 0, 1], 1))
print("central 5-point  d/dx  :", np.round(stencil_weights([-2, -1, 0, 1, 2], 1) * 12, 6), "(/12)")
print("central 3-point  d2/dx2:", stencil_weights([-1, 0, 1], 2))
print("central 5-point  d2/dx2:", np.round(stencil_weights([-2, -1, 0, 1, 2], 2) * 12, 6), "(/12)")

# observed order of accuracy
x0 = 0.7; ws = {"forward": ([0, 1], 1), "central-3": ([-1, 0, 1], 1), "central-5": ([-2, -1, 0, 1, 2], 1)}
for name, (off, o) in ws.items():
    errs = []
    for h in (0.1, 0.05, 0.025):
        w = stencil_weights(off, o); errs.append(abs(sum(wj * f(x0 + j * h) for wj, j in zip(w, off)) / h - fp(x0)))
    print(f"{name:>10}: errors {np.array(errs)} | observed order {np.log2(errs[0] / errs[1]):.2f}, {np.log2(errs[1] / errs[2]):.2f}")

# np.gradient on sampled data, including one-sided accurate boundaries
xs = np.linspace(0, 2, 201); h = xs[1] - xs[0]
for eo in (1, 2): print(f"np.gradient edge_order={eo}: max error {np.abs(np.gradient(f(xs), h, edge_order=eo) - fp(xs)).max():.2e}")

# differentiation matrix: banded Toeplitz acting on samples
n = 101; xs = np.linspace(0, 2, n); h = xs[1] - xs[0]
D = (np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)) / (2 * h);
D[0, :3] = np.array([-3, 4, -1]) / (2 * h); D[-1, -3:] = np.array([1, -4, 3]) / (2 * h)
print("matrix derivative max error:", np.abs(D @ f(xs) - fp(xs)).max().round(6), "| D^2 vs f'' (interior):", np.abs((D @ D @ f(xs) - fpp(xs))[3:-3]).max().round(5))

# image gradients: Sobel/central stencil as a convolution, Laplacian stencil
img = np.fromfunction(lambda i, j: np.sin(i / 8) + np.cos(j / 5), (64, 64))
gx = convolve1d(img, [-0.5, 0, 0.5], axis=1, mode='nearest'); gy = convolve1d(img, [-0.5, 0, 0.5], axis=0, mode='nearest')
lap = convolve(img, np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]]), mode='nearest')
print("gradient magnitude range:", np.round([np.hypot(gx, gy).min(), np.hypot(gx, gy).max()], 3), "| Laplacian mean:", np.round(lap.mean(), 4))

# stability of the explicit heat scheme depends on r = alpha dt / dx^2
for r in (0.4, 0.6):
    u = np.zeros(51); u[25] = 1.0
    for _ in range(200): u[1:-1] += r * (u[2:] - 2 * u[1:-1] + u[:-2])
    print(f"r={r}: max |u| after 200 steps = {np.abs(u).max():.2e}")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using a step size that is too small/large for the formula's order.
- Applying central stencils at the boundary without one-sided corrections.
- Forgetting to divide by $h^m$ for the $m$-th derivative.
- Mixing units/grid spacing (pass the actual spacing to `np.gradient`).
- Using explicit time stepping beyond the stability limit.
- Expecting high order on non-smooth data (accuracy drops near discontinuities).

## 9. Edge cases

- Non-uniform grids need generalized weights.
- High-order stencils produce oscillations near shocks (Gibbs-like); use limiters/WENO.
- Round-off error grows like $\varepsilon/h^m$ for high derivatives.
- Periodic boundaries make $D$ circulant (diagonalized by FFT, spectral methods).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/34 - Numerical Differentiation|Numerical Differentiation]] — numerical differentiation concepts
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]] — Taylor series derive the stencils
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/20 - Partial Differential Equations Basics|Partial Differential Equations Basics]] — PDE discretization uses finite differences
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/36 - Gradient Checking|Gradient Checking]] — gradient checking applies central differences
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/25 - Banded and Toeplitz Matrices|Banded and Toeplitz Matrices]] — banded and Toeplitz differentiation matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]] — sparse operators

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/34 - Numerical Differentiation|Numerical Differentiation]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/36 - Gradient Checking|Gradient Checking]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
