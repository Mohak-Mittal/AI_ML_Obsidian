---
title: "Numerical Differentiation"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Numerical Differentiation

## 1. What is it?

**Numerical differentiation** approximates derivatives from function *values* only, usually with difference quotients such as $f'(x)\approx\dfrac{f(x+h)-f(x)}h$. It needs no formula for $f$ and works with black-box programs, simulators and experiments, but it is approximate and its accuracy depends delicately on the step size $h$: too large gives **truncation error**, too small gives **round-off (cancellation) error**.

Intuition: the derivative is a limit; numerically we cannot take $h\to0$ because floating-point subtraction of nearly equal numbers destroys precision.

## 2. Why does it exist?

Derivative-free settings (black-box models, legacy code, hardware-in-the-loop, simulators) require numerical derivatives; they are also the standard ground truth for validating analytic and autodiff gradients (gradient checking). Understanding the error trade-off prevents misleading checks (e.g. declaring a correct gradient wrong because $h$ was too small) and motivates better formulas (central differences, complex step, Richardson extrapolation).

## 3. When should I use it?

- Gradient checking of hand-written backward passes.
- Differentiating black-box functions (simulators, compiled code).
- Estimating Jacobians/Hessians when AD is unavailable.
- Zeroth-order optimization (finite-difference gradient estimates, SPSA, evolution strategies).

## 4. How does it work?

**Error analysis (forward difference)**: Taylor: $f(x+h)=f(x)+hf'+\tfrac{h^2}2f''+\dots$, so truncation error $\approx\tfrac h2|f''|$. Rounding error $\approx\varepsilon_{\text{mach}}|f|/h$. Total error minimized at $h\approx\sqrt{\varepsilon_{\text{mach}}}\approx10^{-8}$ (float64), giving accuracy $\sim10^{-8}$.

**Central difference**: $\frac{f(x+h)-f(x-h)}{2h}$ has truncation error $\tfrac{h^2}6|f'''|$ and optimal $h\approx\varepsilon_{\text{mach}}^{1/3}\approx10^{-5}$ with accuracy $\sim10^{-10}$.

**Complex-step**: $f'(x)\approx\operatorname{Im}f(x+ih)/h$ has no subtractive cancellation, so $h=10^{-30}$ works and gives machine-precision derivatives (needs complex-analytic code).

**Richardson extrapolation**: combine estimates at $h$ and $h/2$ to cancel leading error terms.

**Cost**: one extra evaluation per input dimension; gradient of an $n$-parameter function costs $n$ (forward) or $2n$ (central) evaluations: impractical for large models but fine for checks.

**Noise**: with noisy $f$ (stochastic simulators) larger $h$ and averaging (common random numbers) are needed.

## 5. Syntax, rules and mathematics

- Forward: $f'(x)=\frac{f(x+h)-f(x)}h+O(h)$.
- Central: $f'(x)=\frac{f(x+h)-f(x-h)}{2h}+O(h^2)$.
- Second derivative: $f''(x)\approx\frac{f(x+h)-2f(x)+f(x-h)}{h^2}$, $O(h^2)$.
- Optimal $h$: forward $\sim\sqrt\varepsilon\,|x|$, central $\sim\varepsilon^{1/3}|x|$ (scale with $|x|$).
- Complex step: $f'(x)=\operatorname{Im}f(x+ih)/h+O(h^2)$.
- Gradient in $n$ dimensions: $n$ (or $2n$) function evaluations.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Choose $h=\sqrt{\varepsilon}\max(|x|,1)$ (forward) or $\varepsilon^{1/3}\max(|x|,1)$ (central). `scipy.optimize.approx_fprime`, `numdifftools`, `scipy.differentiate.derivative`.

## 7. My practical examples

```python
import numpy as np

f = lambda x: np.exp(x) * np.sin(x); fp = lambda x: np.exp(x) * (np.sin(x) + np.cos(x)); x0 = 1.0
print(f"{'h':>8} {'forward':>10} {'central':>10} {'complex-step':>13}")
for h in [1e-1, 1e-3, 1e-5, 1e-8, 1e-11, 1e-14]:
    fw = abs((f(x0 + h) - f(x0)) / h - fp(x0)); ce = abs((f(x0 + h) - f(x0 - h)) / (2 * h) - fp(x0))
    cs = abs(np.imag(np.exp(x0 + 1j * h) * np.sin(x0 + 1j * h)) / h - fp(x0))
    print(f"{h:8.0e} {fw:10.2e} {ce:10.2e} {cs:13.2e}")

# optimal step sizes
eps = np.finfo(float).eps
print("optimal forward h ~", f"{np.sqrt(eps):.1e}", "| optimal central h ~", f"{eps ** (1 / 3):.1e}")

# Richardson extrapolation of the central difference: (4 D(h/2) - D(h)) / 3 has error O(h^4)
D = lambda h: (f(x0 + h) - f(x0 - h)) / (2 * h)
for h in (0.2, 0.1, 0.05): print(f"h={h}: central {abs(D(h) - fp(x0)):.2e} | Richardson {abs((4 * D(h / 2) - D(h)) / 3 - fp(x0)):.2e}")

# second derivative
exact2 = 2 * np.exp(x0) * np.cos(x0)
for h in (1e-2, 1e-4, 1e-6): print(f"h={h:.0e}: second-derivative error {abs((f(x0 + h) - 2 * f(x0) + f(x0 - h)) / h**2 - exact2):.2e}")

# gradient of a multivariate function: n central differences
rng = np.random.default_rng(0); A = rng.normal(size=(6, 6)); g = lambda v: np.sum(np.sin(A @ v) ** 2); v0 = rng.normal(size=6)
grad_exact = (A.T @ (2 * np.sin(A @ v0) * np.cos(A @ v0)))
h = 1e-5; grad_fd = np.array([(g(v0 + h * e) - g(v0 - h * e)) / (2 * h) for e in np.eye(6)])
print("relative gradient error:", np.linalg.norm(grad_fd - grad_exact) / np.linalg.norm(grad_exact))

# noisy function: tiny h is useless, larger h with averaging helps
rng2 = np.random.default_rng(1); noisy = lambda x: np.sin(x) + 1e-4 * rng2.normal()
for h in (1e-3, 1e-1): print(f"noise 1e-4, h={h}: derivative estimate {(noisy(1 + h) - noisy(1 - h)) / (2 * h):.4f} (true {np.cos(1):.4f})")

# zeroth-order optimization with random-direction (SPSA-style) estimates
w = np.array([3.0, -2.0]); Lq = lambda v: (v[0] - 1) ** 2 + 5 * (v[1] + 0.5) ** 2
for _ in range(3000):
    u = rng.choice([-1.0, 1.0], size=2); gh = (Lq(w + 0.01 * u) - Lq(w - 0.01 * u)) / (0.02) * u; w -= 0.02 * gh
print("SPSA optimum:", np.round(w, 3), "(true [1, -0.5])")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Choosing $h$ as small as possible (round-off dominates).
- Using a fixed $h$ regardless of the scale of $x$.
- Using forward differences when central differences are affordable.
- Comparing relative errors with a gradient whose magnitude is near zero.
- Ignoring noise/discontinuities (kinks, ReLU) near the evaluation point.
- Evaluating non-deterministic functions without fixing the random seed.

## 9. Edge cases

- Non-differentiable points (ReLU at 0, abs) give meaningless derivatives.
- Functions evaluated in low precision (float32/float16) need larger $h$ ($\sim10^{-3}$) and looser tolerances.
- Discontinuous functions (rounding, argmax) have zero/inf difference quotients.
- High dimension: $n$ evaluations per gradient are prohibitive beyond checks.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/35 - Finite Differences|Finite Differences]] — finite difference formulas
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/36 - Gradient Checking|Gradient Checking]] — gradient checking applies numerical derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]] — automatic differentiation is exact
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/33 - Symbolic Differentiation|Symbolic Differentiation]] — symbolic differentiation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]] — Taylor series explain truncation error
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]] — floating-point cancellation and numerical stability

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/33 - Symbolic Differentiation|Symbolic Differentiation]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/35 - Finite Differences|Finite Differences]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
