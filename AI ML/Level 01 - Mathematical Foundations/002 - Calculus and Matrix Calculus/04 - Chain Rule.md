---
title: "Chain Rule"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Chain Rule

## 1. What is it?

The **chain rule** differentiates a composition: if $y=f(g(x))$ then $\dfrac{dy}{dx}=f'(g(x))\cdot g'(x)$. In Leibniz notation with $u=g(x)$: $\dfrac{dy}{dx}=\dfrac{dy}{du}\cdot\dfrac{du}{dx}$. For several variables the chain rule multiplies **Jacobians**: if $\mathbf{y}=f(\mathbf{u})$ and $\mathbf{u}=g(\mathbf{x})$ then $J_{f\circ g}(\mathbf{x})=J_f(g(\mathbf{x}))\,J_g(\mathbf{x})$.

Intuition: rates of change multiply. If a gear turns 3 times as fast as another and the next turns 2 times as fast as that, the last turns $6\times$ as fast.

## 2. Why does it exist?

The chain rule *is* backpropagation: a neural network is a long composition of functions, and the gradient of the loss with respect to any parameter is a product of local Jacobians along the path from that parameter to the loss. Reverse-mode autodiff evaluates that product from the output backwards in time proportional to one forward pass. Vanishing/exploding gradients are products of many factors less than or greater than 1.

## 3. When should I use it?

- Backpropagation through any network.
- Differentiating compositions like $\log(\sigma(\mathbf{w}^\top\mathbf{x}))$.
- Change of variables, related rates, implicit differentiation.
- Deriving gradients of loss functions with respect to inner parameters.

## 4. How does it work?

**Single variable**: $\frac{d}{dx}\sin(x^2)=\cos(x^2)\cdot2x$.

**Multivariate (scalar-valued outer)**: $L(\mathbf{w})=\ell(h(\mathbf{w}))$ with $h:\mathbb{R}^n\to\mathbb{R}^m$ and $\ell:\mathbb{R}^m\to\mathbb{R}$: $\nabla_{\mathbf{w}}L=J_h(\mathbf{w})^\top\nabla\ell(h(\mathbf{w}))$.

**Deep composition**: for $L=\ell(f_L(\dots f_2(f_1(\mathbf{x}))))$, $\nabla_{\mathbf{x}}L=J_{f_1}^\top J_{f_2}^\top\cdots J_{f_L}^\top\nabla\ell$. Evaluate right-to-left (reverse mode): each step is a vector-Jacobian product, never forming full Jacobians.

**Backprop for an MLP layer** $\mathbf{z}=W\mathbf{a}+\mathbf{b}$, $\mathbf{a}'=\sigma(\mathbf{z})$: $\boldsymbol\delta=\boldsymbol\delta'\circ\sigma'(\mathbf{z})$, $\nabla_W=\boldsymbol\delta\mathbf{a}^\top$, $\nabla_{\mathbf{b}}=\boldsymbol\delta$, $\nabla_{\mathbf{a}}=W^\top\boldsymbol\delta$.

**Total derivative** with several paths: $\frac{dz}{dt}=\sum_i\frac{\partial z}{\partial x_i}\frac{dx_i}{dt}$.

## 5. Syntax, rules and mathematics

- $(f\circ g)'=(f'\circ g)\,g'$; for $n$ functions, product of $n$ derivatives.
- Multivariate: $J_{f\circ g}=J_fJ_g$ (matrix multiplication, order matters).
- Gradient of a scalar composition: $\nabla(\ell\circ h)=J_h^\top\nabla\ell$.
- Total derivative sums over all paths from input to output.
- Higher-order: Faà di Bruno's formula; second-order chain rule $H_{f\circ g}=J_g^\top H_fJ_g+\sum_k\partial_kf\,H_{g_k}$.
- Vanishing gradients: $|\prod\sigma'(z_i)w_i|$ shrinks/grows geometrically with depth.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Hyperparameters do not appear; implementation details do: store intermediate activations in the forward pass (memory) or recompute them (gradient checkpointing).

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x = sp.symbols('x')
f = sp.sin(x**2)
print("chain rule symbolic:", sp.diff(f, x), "= cos(x^2)*2x:", sp.simplify(sp.diff(f, x) - sp.cos(x**2) * 2 * x) == 0)

# a tiny 2-layer network by hand, verified against finite differences
rng = np.random.default_rng(0)
W1, b1, W2, b2 = rng.normal(size=(4, 3)), rng.normal(size=4), rng.normal(size=(1, 4)), rng.normal(size=1)
x_in, target = rng.normal(size=3), np.array([0.7])
sig = lambda z: 1 / (1 + np.exp(-z))

def forward(W1, b1, W2, b2):
    z1 = W1 @ x_in + b1; a1 = np.tanh(z1); z2 = W2 @ a1 + b2; yhat = sig(z2)
    return z1, a1, z2, yhat, 0.5 * np.sum((yhat - target) ** 2)

z1, a1, z2, yhat, loss = forward(W1, b1, W2, b2)
d2 = (yhat - target) * yhat * (1 - yhat)           # dL/dz2
gW2, gb2 = np.outer(d2, a1), d2
d1 = (W2.T @ d2) * (1 - a1 ** 2)                    # dL/dz1  (chain rule through tanh)
gW1, gb1 = np.outer(d1, x_in), d1

def num_grad(idx, arr, h=1e-6):
    g = np.zeros_like(arr)
    for i in np.ndindex(arr.shape):
        arr[i] += h; lp = forward(W1, b1, W2, b2)[-1]; arr[i] -= 2 * h; lm = forward(W1, b1, W2, b2)[-1]; arr[i] += h
        g[i] = (lp - lm) / (2 * h)
    return g
for name, g, arr in (("W1", gW1, W1), ("b1", gb1, b1), ("W2", gW2, W2), ("b2", gb2, b2)):
    print(f"{name}: backprop vs numeric max diff {np.abs(g - num_grad(0, arr)).max():.2e}")

# vanishing gradients: product of local derivatives through depth
for depth in (5, 20, 50):
    g = 1.0; z = rng.normal()
    for _ in range(depth): g *= (1 - np.tanh(z) ** 2) * 0.9; z = np.tanh(z) * 0.9 + rng.normal() * 0.1
    print(f"depth {depth:>2}: gradient magnitude ~ {abs(g):.2e}")

# multivariate chain rule with Jacobians
g_fn = lambda v: np.array([v[0] * v[1], v[0] + v[1] ** 2]); f_fn = lambda u: np.array([np.sin(u[0]) + u[1]])
v = np.array([0.5, 1.5]); u = g_fn(v)
Jg = np.array([[v[1], v[0]], [1.0, 2 * v[1]]]); Jf = np.array([[np.cos(u[0]), 1.0]])
J_chain = Jf @ Jg
J_num = np.array([[(f_fn(g_fn(v + 1e-6 * e))[0] - f_fn(g_fn(v - 1e-6 * e))[0]) / 2e-6 for e in np.eye(2)]])
print("J_f J_g vs numeric:", J_chain.round(6), J_num.round(6))

# total derivative along a curve: z = x*y, x = cos t, y = sin t
t = sp.symbols('t'); z = sp.cos(t) * sp.sin(t)
print("dz/dt:", sp.simplify(sp.diff(z, t)), "| via partials:", sp.simplify(sp.sin(t) * (-sp.sin(t)) + sp.cos(t) * sp.cos(t)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the inner derivative factor.
- Multiplying Jacobians in the wrong order (matrix products do not commute).
- Treating the chain rule as "derivative of outer times derivative of inner at the same point" (the outer derivative is evaluated at the *inner function value*).
- Confusing $\frac{\partial L}{\partial\mathbf{a}}$ (shape of $\mathbf{a}$) with its transpose when using Jacobians.
- Dropping a path in the total derivative when a variable influences the output through several routes.

## 9. Edge cases

- Non-differentiable inner/outer functions (ReLU at 0, abs, max): use subgradients.
- Shared parameters (weight tying, RNNs): gradients sum over all uses.
- Long chains: numerical underflow/overflow; gradient clipping and residual connections mitigate.
- Compositions with discrete steps (argmax, sampling) have zero or undefined gradients; need estimators.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/03 - Differentiation Rules|Differentiation Rules]] — basic rules
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobian matrices in the multivariate chain rule
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — vector-Jacobian products implement backprop
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]] — reverse-mode autodiff
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/32 - Computational Graphs|Computational Graphs]] — computational graphs
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/38 - Implicit Differentiation|Implicit Differentiation]] — implicit differentiation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/49 - Sigmoid and Tanh Derivatives|Sigmoid and Tanh Derivatives]] — sigmoid and tanh derivatives in backprop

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/03 - Differentiation Rules|Differentiation Rules]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/05 - Product and Quotient Rules|Product and Quotient Rules]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
