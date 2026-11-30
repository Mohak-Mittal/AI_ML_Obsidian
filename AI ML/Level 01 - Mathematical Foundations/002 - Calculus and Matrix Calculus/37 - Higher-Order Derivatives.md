---
title: "Higher-Order Derivatives"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Higher-Order Derivatives

## 1. What is it?

**Higher-order derivatives** are derivatives of derivatives: $f''=\frac{d^2f}{dx^2}$, $f^{(n)}=\frac{d^nf}{dx^n}$. For multivariate $f:\mathbb{R}^n\to\mathbb{R}$ the second derivative is the **Hessian** $H_{ij}=\partial_i\partial_jf$ (a symmetric matrix under Schwarz); the third is a symmetric 3-tensor $T_{ijk}=\partial_i\partial_j\partial_kf$, and so on. The $k$-th order derivative of a function $\mathbb{R}^n\to\mathbb{R}$ has $\binom{n+k-1}k$ independent entries.

Interpretation: $f'$ is slope, $f''$ is curvature (rate of change of slope), $f'''$ is the rate of change of curvature (jerk in kinematics).

## 2. Why does it exist?

Second-order information drives Newton and quasi-Newton optimizers, curvature-aware training (K-FAC, Shampoo), Laplace approximations, loss-landscape analysis, influence functions, meta-learning (MAML differentiates through gradient steps), gradient penalties (WGAN-GP differentiates the gradient norm), physics-informed networks (PDE residuals contain $u_{xx}$) and Taylor-mode analysis of smoothness.

## 3. When should I use it?

- Second-order optimization and curvature estimation.
- Gradient penalties and meta-learning (derivatives of derivatives).
- PINNs: PDE residuals with second derivatives of the network.
- Error analysis (Taylor remainders) and smoothness constants.

## 4. How does it work?

**Computing them**: symbolic (`sp.diff(f, x, n)`); AD by nesting (`jacfwd(jacrev(f))` for the Hessian; Hessian-vector products via forward-over-reverse); Taylor mode (propagate truncated series for exact order-$k$ derivatives in one pass); finite differences (error grows as $\varepsilon/h^k$).

**Hessian-vector product** in $O(\text{grad cost})$: $H\mathbf{v}=\nabla(\nabla f\cdot\mathbf{v})$. Avoid forming $H$ for $n$ large.

**Example**: $f(x)=e^{ax}$: $f^{(n)}=a^ne^{ax}$. $f=\sin x$: derivatives cycle with period 4.

**Leibniz rule for products**: $(fg)^{(n)}=\sum_{k=0}^n\binom nkf^{(k)}g^{(n-k)}$.

**Meta-learning**: for inner step $\theta'=\theta-\alpha\nabla L_{\text{train}}(\theta)$ and outer loss $L_{\text{val}}(\theta')$: $\nabla_\theta L_{\text{val}}(\theta')=(I-\alpha H_{\text{train}})\nabla L_{\text{val}}(\theta')$, a Hessian-vector product.

**WGAN-GP**: penalty $(\|\nabla_{\mathbf{x}}D(\mathbf{x})\|-1)^2$ requires the gradient of a gradient with respect to parameters ("double backprop").

## 5. Syntax, rules and mathematics

- Schwarz: $\partial_i\partial_jf=\partial_j\partial_if$ for $C^2$ functions.
- Number of entries of the $k$-th derivative tensor grows like $n^k/k!$.
- Hessian cost: $n$ HVPs (columns) or $O(n)$ reverse sweeps; $O(n^2)$ memory.
- Taylor: $f(x+h)=\sum_{k=0}^K\frac{f^{(k)}(x)}{k!}h^k+R_K$.
- Finite-difference error for the $k$-th derivative $\propto\varepsilon/h^k$ (use AD instead).
- Faà di Bruno gives the chain rule for higher derivatives.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`torch.autograd.grad(..., create_graph=True)` for double backprop; `jax.hessian`, `jax.jvp(grad(f), ...)`; `sp.diff(f, x, n)`; `torch.func.hessian`, `hvp`.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x = sp.symbols('x')
print("d^n/dx^n e^{3x}:", [sp.diff(sp.exp(3 * x), x, n) for n in (1, 2, 3)])
print("sin derivatives cycle:", [sp.diff(sp.sin(x), x, n) for n in (1, 2, 3, 4)])

# Leibniz rule for the 5th derivative
f, g = x**2, sp.exp(x)
lhs = sp.diff(f * g, x, 5); rhs = sum(sp.binomial(5, k) * sp.diff(f, x, k) * sp.diff(g, x, 5 - k) for k in range(6))
print("Leibniz rule:", sp.simplify(lhs - rhs) == 0)

# Hessian by AD-like composition: gradient is exact, Hessian-vector product from the gradient
A = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.3], [0.0, 0.3, 3.0]]); b = np.array([1.0, -1.0, 0.5])
fq = lambda w: 0.5 * w @ A @ w + b @ w + np.sum(np.log(1 + np.exp(w)))
gq = lambda w: A @ w + b + 1 / (1 + np.exp(-w)); sig = lambda w: 1 / (1 + np.exp(-w))
Hq = lambda w: A + np.diag(sig(w) * (1 - sig(w)))
w0 = np.array([0.3, -0.4, 0.8]); v = np.array([1.0, 2.0, -1.0]); h = 1e-6
print("HVP from the gradient:", np.allclose((gq(w0 + h * v) - gq(w0 - h * v)) / (2 * h), Hq(w0) @ v, atol=1e-6))
print("Hessian symmetric:", np.allclose(Hq(w0), Hq(w0).T), "| entries of 3rd-order derivative tensor for n=100:", 100 * 101 * 102 // 6)

# finite-difference error for high derivatives grows like eps/h^k
f5 = np.sin; true = [np.cos(1.0), -np.sin(1.0), -np.cos(1.0)]
for k, h_ in ((1, 1e-5), (2, 1e-4), (3, 1e-3)):
    if k == 1: est = (f5(1 + h_) - f5(1 - h_)) / (2 * h_)
    if k == 2: est = (f5(1 + h_) - 2 * f5(1) + f5(1 - h_)) / h_ ** 2
    if k == 3: est = (f5(1 + 2 * h_) - 2 * f5(1 + h_) + 2 * f5(1 - h_) - f5(1 - 2 * h_)) / (2 * h_ ** 3)
    print(f"order {k}: finite-difference error {abs(est - true[k - 1]):.1e}")

# meta-learning gradient through one inner SGD step (closed-form for quadratics)
Atr = np.array([[2.0, 0.3], [0.3, 1.0]]); btr = np.array([1.0, -1.0]); Aval = np.array([[1.0, -0.2], [-0.2, 3.0]]); bval = np.array([0.0, 2.0]); alpha = 0.1
Ltr_g = lambda t: Atr @ t - btr; Lval = lambda t: 0.5 * t @ Aval @ t - bval @ t; Lval_g = lambda t: Aval @ t - bval
def outer(theta): return Lval(theta - alpha * Ltr_g(theta))
theta = np.array([0.5, 0.5]); tp = theta - alpha * Ltr_g(theta)
meta_grad = (np.eye(2) - alpha * Atr) @ Lval_g(tp)
num = np.array([(outer(theta + 1e-6 * e) - outer(theta - 1e-6 * e)) / 2e-6 for e in np.eye(2)])
print("MAML gradient (I - αH) ∇L_val:", np.round(meta_grad, 6), "| numeric:", np.round(num, 6))

# gradient penalty: gradient of the gradient norm with respect to parameters of a tiny critic D(x)=tanh(w·x)
w = np.array([0.7, -0.3]); xin = np.array([0.5, 1.5])
def Dgrad_norm(w_): z = w_ @ xin; return np.linalg.norm((1 - np.tanh(z) ** 2) * w_)
pen = lambda w_: (Dgrad_norm(w_) - 1) ** 2
print("penalty value:", np.round(pen(w), 5), "| d penalty / d w (numeric):", np.round([(pen(w + 1e-6 * e) - pen(w - 1e-6 * e)) / 2e-6 for e in np.eye(2)], 5))

# PINN-style residual: u'' + u for u = sin(x) is zero
xs = sp.symbols('xs'); u = sp.sin(xs); print("PDE/ODE residual u'' + u =", sp.simplify(sp.diff(u, xs, 2) + u))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Trying to build the full Hessian for millions of parameters instead of using HVPs.
- Using finite differences for second/third derivatives of noisy or float32 code.
- Forgetting `create_graph=True` (second-order gradients come out as zero/None).
- Assuming mixed partials are always equal (needs continuity).
- Ignoring the order of operations in nested AD (perturbation confusion).

## 9. Edge cases

- ReLU networks have zero second derivatives almost everywhere (curvature comes from the loss).
- Non-smooth functions have undefined higher derivatives at kinks.
- Memory of the Hessian is $O(n^2)$; use Kronecker-factored, diagonal or low-rank approximations.
- Higher-order derivatives of floating-point programs amplify round-off.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian as the second derivative
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/12 - Multivariate Taylor Expansion|Multivariate Taylor Expansion]] — multivariate Taylor expansion
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]] — Hessian-vector products via JVP/VJP
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/30 - Forward Mode Autodiff|Forward Mode Autodiff]] — forward mode and Taylor mode
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]] — Taylor series
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/38 - Implicit Differentiation|Implicit Differentiation]] — implicit differentiation uses higher-order structure
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — curvature and stochastic optimization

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/36 - Gradient Checking|Gradient Checking]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/38 - Implicit Differentiation|Implicit Differentiation]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
