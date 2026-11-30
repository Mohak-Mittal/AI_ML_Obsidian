---
title: "Gradient of Vector Functions"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Gradient of Vector Functions

## 1. What is it?

The **gradient (derivative) of a vector function** $\mathbf{f}:\mathbb{R}^n\to\mathbb{R}^m$ is its Jacobian $J\in\mathbb{R}^{m\times n}$ with $J_{ij}=\partial f_i/\partial x_j$. For functions of matrices ($f:\mathbb{R}^{p\times q}\to\mathbb{R}^m$) the derivative is a 3-tensor, usually handled through vectorization. This note focuses on the vector-valued case: how to compute Jacobians of common layers (affine maps, elementwise nonlinearities, softmax, normalization, attention) and how they compose along a network.

Shape rule: $J$ has one row per *output* and one column per *input*; $df=J\,d\mathbf{x}$.

## 2. Why does it exist?

Every layer of a network is a vector function, and backprop is the repeated application of its Jacobian (transposed) to the incoming gradient. Knowing the Jacobian structure (diagonal, low-rank, block-diagonal) tells you how to implement the backward pass without ever materializing $J$, and which layers lose information (rank-deficient Jacobians) or distort signal norms (singular values).

## 3. When should I use it?

- Deriving backward passes for custom layers.
- Analyzing signal propagation and sensitivity via Jacobian spectra.
- Computing Jacobians of constraints/residuals for Newton and Gauss-Newton.
- Implicit differentiation and sensitivity analysis.

## 4. How does it work?

**Layer Jacobians**
- Affine $\mathbf{y}=W\mathbf{x}+\mathbf{b}$: $J_{\mathbf{x}}=W$.
- Elementwise $\mathbf{y}=\phi(\mathbf{x})$: $J=\operatorname{diag}(\phi'(\mathbf{x}))$ (so VJP is an elementwise product).
- Softmax: $J=\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$.
- Normalization $\mathbf{x}/\|\mathbf{x}\|$: $\frac1{\|\mathbf{x}\|}(I-\hat{\mathbf{x}}\hat{\mathbf{x}}^\top)$.
- $\mathbf{y}=W\mathbf{x}$ w.r.t. $W$ (vectorized, row-major): $J=I_m\otimes\mathbf{x}^\top$.
- Residual block $\mathbf{y}=\mathbf{x}+F(\mathbf{x})$: $J=I+J_F$ (identity path keeps gradients alive).
- Concatenation/splitting: stacking/slicing blocks.

**Product of Jacobians** along a network: $J=J_L\cdots J_1$. Singular values of $J$ describe stretching; condition number of the input-output Jacobian relates to trainability ("dynamical isometry" aims for singular values near 1).

**Attention** $\mathbf{o}=\operatorname{softmax}(\mathbf{q}^\top K/\sqrt d)V$: Jacobian through softmax times keys/values; cost dominated by matrix products.

**Efficient products**: for large $m,n$ compute $J\mathbf{v}$ (forward mode) or $\mathbf{u}^\top J$ (reverse mode) without forming $J$.

## 5. Syntax, rules and mathematics

- $d\mathbf{f}=J\,d\mathbf{x}$; chain $J_{\mathbf{f}\circ\mathbf{g}}=J_{\mathbf{f}}J_{\mathbf{g}}$.
- For $\mathbf{f}=A\mathbf{x}$: $J=A$; for $\mathbf{f}=\mathbf{x}\circ\mathbf{c}$: $J=\operatorname{diag}(\mathbf{c})$.
- $\operatorname{rank}J\le\min(m,n)$; rank-deficient $J$ means directions with no first-order effect (e.g. softmax: constant shift).
- $\|J\|_2$ is the local Lipschitz constant; $\sqrt{\det(J^\top J)}$ is the local volume change of an injective map.
- Layout conventions: numerator layout (used here) vs denominator layout (transposed); be consistent.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`jax.jacfwd` / `jax.jacrev`, `torch.autograd.functional.jacobian`. Memory: full Jacobian is $m\times n$ floats; for a $10^3\to10^3$ layer that is $10^6$, for $10^6\to10^6$ it is $10^{12}$ (infeasible).

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
def num_jac(f, v, h=1e-6):
    return np.column_stack([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))])

x = rng.normal(size=5); W = rng.normal(size=(3, 5)); b = rng.normal(size=3)
chk = lambda name, J, f, v: print(f"{name:>16}: max error {np.abs(J - num_jac(f, v)).max():.2e}")

chk("affine", W, lambda v: W @ v + b, x)
chk("elementwise tanh", np.diag(1 - np.tanh(x) ** 2), np.tanh, x)
p = np.exp(x) / np.exp(x).sum(); chk("softmax", np.diag(p) - np.outer(p, p), lambda v: np.exp(v) / np.exp(v).sum(), x)
n = np.linalg.norm(x); chk("normalize", (np.eye(5) - np.outer(x, x) / n**2) / n, lambda v: v / np.linalg.norm(v), x)
print("softmax Jacobian rank:", np.linalg.matrix_rank(np.diag(p) - np.outer(p, p)), "(n-1, constant-shift invariance)")

# Jacobian w.r.t. the weights: y = W x, vec(W) row-major -> kron(I, x^T)
Jw = np.kron(np.eye(3), x[None, :])
chk("wrt W (row-major)", Jw, lambda wv: wv.reshape(3, 5) @ x, W.ravel())

# residual block: identity path keeps singular values near 1
Wr = rng.normal(size=(50, 50)) * 0.05
J_plain = Wr; J_res = np.eye(50) + Wr
print("singular values (plain, residual):", np.round(np.linalg.svd(J_plain, compute_uv=False)[[0, -1]], 3), np.round(np.linalg.svd(J_res, compute_uv=False)[[0, -1]], 3))

# product of Jacobians through depth: with variance-preserving init the norm stays stable
def depth_gain(scale, depth=30, width=100):
    v = rng.normal(size=width); v /= np.linalg.norm(v); J = np.eye(width)
    for _ in range(depth):
        Wd = rng.normal(size=(width, width)) * scale / np.sqrt(width); z = Wd @ v
        J = np.diag(1 - np.tanh(z) ** 2) @ Wd @ J; v = np.tanh(z)
    return np.linalg.norm(J, 2)
for s in (0.5, 1.0, 2.0): print(f"init scale {s}: ||input-output Jacobian||_2 after 30 tanh layers = {depth_gain(s):.2e}")

# Jacobian-vector and vector-Jacobian products without forming J
Jfull = W; v = rng.normal(size=5); u = rng.normal(size=3)
print("J v (forward mode):", np.allclose(Jfull @ v, (np.tanh((W @ (x + 1e-6 * v) + b)) - np.tanh(W @ (x - 1e-6 * v) + b)) / 2e-6 / (1 - np.tanh(W @ x + b) ** 2)))
print("u^T J (reverse mode, shape):", (u @ Jfull).shape)

# local volume change of an injective map R^2 -> R^3
f2 = lambda t: np.array([t[0], t[1], t[0] * t[1]]); t0 = np.array([0.5, -0.3]); Jt = num_jac(f2, t0)
print("sqrt(det(J^T J)) =", np.round(np.sqrt(np.linalg.det(Jt.T @ Jt)), 6), "| analytic sqrt(1+x²+y²) =", np.round(np.sqrt(1 + t0[0]**2 + t0[1]**2), 6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Wrong layout (transposed Jacobian) in the chain rule.
- Materializing the full Jacobian for large layers instead of using JVP/VJP.
- Dropping the off-diagonal terms of softmax/normalization Jacobians.
- Forgetting that elementwise Jacobians are diagonal (compute with elementwise multiplication).
- Mixing row-major and column-major vectorization when differentiating w.r.t. matrices.

## 9. Edge cases

- Rank-deficient Jacobians (softmax, layer norm) project gradients onto constraint tangent spaces.
- ReLU Jacobian: 0/1 diagonal matrix; undefined at 0.
- Batch dimension: Jacobian is block diagonal across independent samples (except batch-norm).
- Non-square Jacobians: no inverse; use pseudoinverse for least-squares updates.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobian matrix definition
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/21 - Gradient of Scalar Functions|Gradient of Scalar Functions]] — gradient of scalar functions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/23 - Matrix Calculus Notation|Matrix Calculus Notation]] — matrix calculus notation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — vector-Jacobian products implement backprop
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]] — Jacobian-vector products
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]] — reverse-mode autodiff
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — singular values of Jacobians control signal propagation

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/21 - Gradient of Scalar Functions|Gradient of Scalar Functions]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/23 - Matrix Calculus Notation|Matrix Calculus Notation]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
