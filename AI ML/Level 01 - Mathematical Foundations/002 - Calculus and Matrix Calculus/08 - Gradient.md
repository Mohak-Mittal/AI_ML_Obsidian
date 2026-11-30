---
title: "Gradient"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Gradient

## 1. What is it?

The **gradient** of a differentiable scalar function $f:\mathbb{R}^n\to\mathbb{R}$ is the vector of all its partial derivatives: $\nabla f(\mathbf{x})=\bigl(\tfrac{\partial f}{\partial x_1},\dots,\tfrac{\partial f}{\partial x_n}\bigr)^\top$. It points in the direction of steepest ascent, its length is the maximal rate of increase, and it is orthogonal to level sets $\{f=c\}$. It is the unique vector such that $f(\mathbf{x}+\mathbf{h})=f(\mathbf{x})+\nabla f(\mathbf{x})^\top\mathbf{h}+o(\|\mathbf{h}\|)$.

Intuition: on a mountain map, the gradient is the arrow pointing straight uphill, perpendicular to the contour lines.

## 2. Why does it exist?

The gradient is the central object of machine learning: **gradient descent** updates $\mathbf{w}\leftarrow\mathbf{w}-\eta\nabla L(\mathbf{w})$. All first-order optimizers (SGD, momentum, Adam) use gradients; convergence analysis uses their norm; saliency maps are input gradients; physics uses gradient fields (force $=-\nabla$ potential); score-based models learn $\nabla_{\mathbf{x}}\log p(\mathbf{x})$.

## 3. When should I use it?

- Training by gradient descent and its variants.
- Finding critical points: $\nabla f=0$.
- Input-gradient attributions and adversarial examples.
- Constrained optimization (Lagrange multipliers use parallel gradients).

## 4. How does it work?

**Common gradients** (column-vector convention): $\nabla(\mathbf{a}^\top\mathbf{x})=\mathbf{a}$; $\nabla(\mathbf{x}^\top A\mathbf{x})=(A+A^\top)\mathbf{x}$; $\nabla\|\mathbf{x}\|^2=2\mathbf{x}$; $\nabla\|\mathbf{x}\|=\mathbf{x}/\|\mathbf{x}\|$; $\nabla\tfrac12\|A\mathbf{x}-\mathbf{b}\|^2=A^\top(A\mathbf{x}-\mathbf{b})$; $\nabla\log\sum e^{x_i}=\operatorname{softmax}(\mathbf{x})$.

**Gradient descent**: $\mathbf{x}_{k+1}=\mathbf{x}_k-\eta\nabla f(\mathbf{x}_k)$. For $L$-smooth $f$ and $\eta\le1/L$ the loss decreases: $f(\mathbf{x}_{k+1})\le f(\mathbf{x}_k)-\tfrac\eta2\|\nabla f(\mathbf{x}_k)\|^2$.

**Level sets**: along a tangent direction $f$ is constant to first order, so $\nabla f\perp$ tangent.

**Gradient vs derivative convention**: the gradient is a column vector; the derivative (Jacobian) of a scalar function is the row vector $\nabla f^\top$ (numerator layout).

## 5. Syntax, rules and mathematics

- $\nabla(af+bg)=a\nabla f+b\nabla g$; product: $\nabla(fg)=f\nabla g+g\nabla f$; chain: $\nabla(\ell\circ\mathbf{h})=J_{\mathbf{h}}^\top\nabla\ell$.
- Steepest ascent: $\arg\max_{\|\mathbf{u}\|=1}D_{\mathbf{u}}f=\nabla f/\|\nabla f\|$.
- Necessary condition for an interior minimum: $\nabla f=0$.
- For convex $f$: $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ (first-order characterization).
- $L$-smoothness: $\|\nabla f(\mathbf{x})-\nabla f(\mathbf{y})\|\le L\|\mathbf{x}-\mathbf{y}\|$.
- Gradient is norm-dependent: steepest descent in a different norm changes the direction (natural gradient: $F^{-1}\nabla$).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Learning rate $\eta$, gradient clipping threshold, momentum $\beta$, preconditioner. Verify with finite differences (Gradient Checking).

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x, y = sp.symbols('x y')
f = x**2 * y + sp.exp(x - y)
grad_sym = [sp.diff(f, v) for v in (x, y)]
print("symbolic gradient:", grad_sym)

# standard gradients checked numerically
def num_grad(fn, v, h=1e-6):
    return np.array([(fn(v + h * e) - fn(v - h * e)) / (2 * h) for e in np.eye(len(v))])
rng = np.random.default_rng(0)
A = rng.normal(size=(4, 4)); a = rng.normal(size=4); b = rng.normal(size=4); v = rng.normal(size=4)
checks = {"a^T x": (lambda u: a @ u, a), "x^T A x": (lambda u: u @ A @ u, (A + A.T) @ v), "||x||^2": (lambda u: u @ u, 2 * v),
          "||x||": (lambda u: np.linalg.norm(u), v / np.linalg.norm(v)), "0.5||Ax-b||^2": (lambda u: 0.5 * np.sum((A @ u - b) ** 2), A.T @ (A @ v - b)),
          "logsumexp": (lambda u: np.log(np.exp(u).sum()), np.exp(v) / np.exp(v).sum())}
for name, (fn, g) in checks.items():
    print(f"{name:>14}: max error {np.abs(num_grad(fn, v) - g).max():.2e}")

# gradient descent on an ill-conditioned quadratic
Q = np.diag([1.0, 20.0]); fq = lambda w: 0.5 * w @ Q @ w; gq = lambda w: Q @ w
for eta in (0.01, 0.09, 0.11):
    w = np.array([1.0, 1.0])
    for _ in range(200): w = w - eta * gq(w)
    print(f"eta={eta}: |w| after 200 steps = {np.linalg.norm(w):.3e}")

# gradient is perpendicular to level sets
c = np.array([1.0, 0.5]); r0 = np.sqrt(c @ Q @ c * 2)
th = 0.7; pt = np.array([np.cos(th), np.sin(th)]) * np.sqrt(2 * fq(c) / (Q[0, 0] * np.cos(th)**2 + Q[1, 1] * np.sin(th)**2))
tangent = np.array([-Q[1, 1] * pt[1], Q[0, 0] * pt[0]])
print("gradient · tangent on a level set:", (gq(pt) @ tangent).round(10))

# descent lemma: with eta = 1/L the loss decreases by >= eta/2 ||g||^2
L_ = 20.0; w = np.array([1.0, 1.0]); eta = 1 / L_
print("descent lemma holds:", fq(w - eta * gq(w)) <= fq(w) - eta / 2 * gq(w) @ gq(w) + 1e-12)

# input-gradient saliency for a tiny logistic model
wts = np.array([2.0, -1.0, 0.0]); xin = np.array([0.5, 0.3, 0.9]); p_ = 1 / (1 + np.exp(-(wts @ xin)))
print("saliency d p / d x:", (p_ * (1 - p_) * wts).round(4), "(feature 3 has weight 0 -> no influence)")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Moving along $+\nabla f$ when minimizing (sign error).
- Confusing gradient (column) with row-vector derivative in shape-sensitive code.
- Forgetting that the gradient depends on the metric/norm (steepest in Euclidean norm only).
- Using the gradient at a non-differentiable point without a subgradient convention.
- Choosing learning rates larger than $2/L$ (divergence on quadratics).
- Treating a vanishing gradient as proof of a minimum (it may be a saddle).

## 9. Edge cases

- $\nabla f=0$ at minima, maxima and saddles.
- Non-smooth functions need subgradients (ReLU, hinge, $\ell_1$).
- Gradient of a function with constraints must be projected.
- Exploding/vanishing gradients in deep or recurrent networks.
- Gradient of a function defined only on a manifold is the Riemannian gradient.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/06 - Partial Derivatives|Partial Derivatives]] — partial derivatives are its components
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/07 - Directional Derivatives|Directional Derivatives]] — directional derivatives are projections of the gradient
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobian generalizes it to vector outputs
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian is the Jacobian of the gradient
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/21 - Gradient of Scalar Functions|Gradient of Scalar Functions]] — gradients of scalar functions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/36 - Gradient Checking|Gradient Checking]] — gradient checking validates it
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/45 - Convex Functions and Derivatives|Convex Functions and Derivatives]] — convexity via gradients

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/07 - Directional Derivatives|Directional Derivatives]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
