---
title: "Numerical Stability"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Numerical Stability

## 1. What is it?

**Numerical stability** describes how errors (rounding, truncation, data noise) propagate through a computation. An algorithm is **backward stable** if the computed answer is the exact answer to a slightly perturbed problem: $\hat y=f(x+\delta x)$ with $\|\delta x\|/\|x\|=O(\varepsilon_{\text{mach}})$. The final accuracy then depends on the problem's conditioning: forward error $\lesssim\kappa\cdot\varepsilon_{\text{mach}}$.

Intuition: *conditioning* is a property of the problem (how sensitive the answer is to input changes); *stability* is a property of the algorithm (does it add avoidable error). A stable algorithm on a well-conditioned problem is accurate; an unstable algorithm can ruin even an easy problem.

## 2. Why does it exist?

Floating-point arithmetic is approximate, and ML runs billions of operations in float32/16. Stability explains why we avoid explicit inverses and normal equations, use log-sum-exp, add $\epsilon$ to denominators, pivot in LU, orthogonalize with Householder, and keep variances positive with Cholesky + jitter. Mixed-precision training relies on loss scaling to keep gradients representable.

## 3. When should I use it?

- Choosing stable formulas (log-sum-exp, stable softmax, `log1p`, `expm1`).
- Choosing stable algorithms (QR vs normal equations, Householder vs classical GS, pivoted LU).
- Diagnosing NaN/Inf and exploding losses.
- Mixed-precision training and accumulation strategies.

## 4. How does it work?

**Sources of error**: rounding (relative error up to $\varepsilon\approx1.1\times10^{-16}$ float64, $6\times10^{-8}$ float32), overflow/underflow, **catastrophic cancellation** (subtracting nearly equal numbers), accumulated error in long sums, loss of orthogonality.

**Stable rewrites**
- softmax: subtract $\max$ before exponentiating.
- log-sum-exp: $m+\log\sum e^{x_i-m}$.
- variance: Welford/two-pass instead of $E[x^2]-E[x]^2$.
- quadratic roots: use $q=-\tfrac12(b+\operatorname{sign}(b)\sqrt{b^2-4ac})$ then $x_1=q/a$, $x_2=c/q$.
- `log1p(x)`, `expm1(x)` for small $x$.
- Sums: pairwise/Kahan summation; accumulate in higher precision.

**Linear algebra**: avoid $A^{-1}$ (solve instead), avoid $A^\top A$ (QR/SVD), use pivoting, use `eigh` for symmetric matrices, add jitter for covariance/kernels.

## 5. Syntax, rules and mathematics

- Machine epsilon: float16 $\approx10^{-3}$, bfloat16 $\approx8\times10^{-3}$, float32 $\approx1.2\times10^{-7}$, float64 $\approx2.2\times10^{-16}$.
- Forward error $\lesssim\kappa\,\varepsilon$ for backward stable algorithms.
- Naive summation error $O(n\varepsilon)$; pairwise $O(\varepsilon\log n)$; Kahan $O(\varepsilon)$.
- Householder QR: backward stable; classical Gram-Schmidt: loss of orthogonality $\sim\kappa^2\varepsilon$.
- LU with partial pivoting: backward stable in practice (growth factor).
- IEEE 754: special values `inf`, `nan`, signed zero, subnormals.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.finfo(dtype)` gives `eps`, `max`, `tiny`. `scipy.special.logsumexp`, `softmax`, `np.log1p`, `np.expm1`, `math.fsum` (exact-ish sum). Check with `np.seterr(all='raise')` to trap overflow.

## 7. My practical examples

```python
import numpy as np
from scipy.special import logsumexp

print("eps:", {t.__name__: float(np.finfo(t).eps) for t in (np.float16, np.float32, np.float64)})

# catastrophic cancellation
x = 1e-8
print("(1 - cos x)/x^2 naive:", (1 - np.cos(x)) / x ** 2, "| stable 2 sin^2(x/2)/x^2:", 2 * np.sin(x / 2) ** 2 / x ** 2, "(true 0.5)")
print("log(1+x) naive:", np.log(1 + 1e-17), "| log1p:", np.log1p(1e-17))

# stable softmax / log-sum-exp
z = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(all='ignore'):
    naive = np.exp(z) / np.exp(z).sum()
stable = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
print("naive softmax:", naive, "| stable:", stable.round(4), "| logsumexp:", logsumexp(z).round(4))

# variance: naive formula vs two-pass
data = 1e9 + np.random.default_rng(0).normal(size=10000)
naive_var = np.mean(data ** 2) - np.mean(data) ** 2
print("naive variance:", naive_var, "| two-pass:", np.var(data), "| true ~1")

# summation order
v = np.float32(1.0) * np.ones(10 ** 7, dtype=np.float32)
acc = np.float32(0)
for chunk in np.array_split(v, 1000): acc += chunk.sum(dtype=np.float32)
print("float32 np.sum:", v.sum(), "| float64 accumulate:", v.sum(dtype=np.float64))
s = np.float32(0)
for _ in range(10 ** 6): s += np.float32(0.1)
print("sequential float32 sum of 1e6 * 0.1 =", s, "(true 100000)")

# solving linear systems: inverse vs solve on an ill-conditioned matrix
from scipy.linalg import hilbert
H = hilbert(12); b = H @ np.ones(12)
print("solve error:", np.linalg.norm(np.linalg.solve(H, b) - 1).round(4), "| inv error:", np.linalg.norm(np.linalg.inv(H) @ b - 1).round(4))

# stable quadratic formula
a, b_, c = 1.0, 1e8, 1.0
naive_r = (-b_ + np.sqrt(b_ ** 2 - 4 * a * c)) / (2 * a)
q = -0.5 * (b_ + np.sign(b_) * np.sqrt(b_ ** 2 - 4 * a * c)); stable_r = c / q
print("small root naive:", naive_r, "| stable:", stable_r, "(true ~ -1e-8)")

# float16 overflow and loss scaling
g = np.float16(1e-8)
print("float16 underflow:", g, "| scaled by 1024 first:", np.float16(1e-8 * 1024))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Computing $E[x^2]-E[x]^2$ for variance with large means.
- Exponentiating large logits directly.
- Using `inv` and normal equations by default.
- Comparing floats with `==`.
- Believing higher precision fixes an ill-conditioned *problem* (it only buys digits).
- Ignoring NaNs that silently propagate.

## 9. Edge cases

- Subnormal numbers reduce precision and slow computation.
- `nan` compares unequal to itself; `np.isnan` needed.
- Different hardware may give different summation orders, causing non-reproducible results.
- Overflow in intermediate quantities even when the final answer is representable (e.g. $\sqrt{a^2+b^2}$; use `hypot`).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — conditioning is the problem-side counterpart
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/01 - Scalars|Scalars]] — floating-point scalars are the root of rounding error
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/54 - Gram-Schmidt Process|Gram-Schmidt Process]] — Gram-Schmidt stability issues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/55 - Householder Reflections|Householder Reflections]] — Householder QR is backward stable
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/64 - LU Decomposition|LU Decomposition]] — LU pivoting for stability
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/71 - Normal Equations|Normal Equations]] — normal equations are unstable for ill-conditioned problems
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]] — iterative solvers trade accuracy and speed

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
