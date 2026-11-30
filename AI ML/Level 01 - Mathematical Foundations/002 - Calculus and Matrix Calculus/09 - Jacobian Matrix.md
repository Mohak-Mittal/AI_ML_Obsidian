---
title: "Jacobian Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Jacobian Matrix

## 1. What is it?

The **Jacobian matrix** of a differentiable vector function $\mathbf{f}:\mathbb{R}^n\to\mathbb{R}^m$ is the $m\times n$ matrix of all first partial derivatives: $J_{ij}=\dfrac{\partial f_i}{\partial x_j}$, i.e. rows are the gradients of the output components: $J=\begin{pmatrix}\nabla f_1^\top\\\vdots\\\nabla f_m^\top\end{pmatrix}$. It is the best linear approximation of $\mathbf{f}$: $\mathbf{f}(\mathbf{x}+\mathbf{h})\approx\mathbf{f}(\mathbf{x})+J(\mathbf{x})\mathbf{h}$. For $m=n$ the **Jacobian determinant** $\det J$ gives the local volume scaling factor.

Intuition: the Jacobian is the "derivative" of a vector map: how a tiny cube of inputs is stretched, rotated and sheared into a tiny parallelepiped of outputs.

## 2. Why does it exist?

Each layer of a network is a vector function; backprop multiplies Jacobians. The Jacobian's singular values govern signal/gradient propagation and sensitivity (adversarial robustness, Lipschitz bounds). $|\det J|$ is the change-of-variables term in normalizing flows and probability density transformations; Jacobians appear in Newton's method for systems, robotics (kinematics), and implicit differentiation.

## 3. When should I use it?

- Backpropagation: vector-Jacobian products.
- Normalizing flows: $\log p(\mathbf{y})=\log p(\mathbf{x})-\log|\det J|$.
- Newton's method for nonlinear systems $\mathbf{f}(\mathbf{x})=0$.
- Sensitivity/robustness analysis: $\|J\|_2$ bounds output change.
- Change of variables in integrals.

## 4. How does it work?

**Examples**: polar-to-Cartesian $(r,\theta)\mapsto(r\cos\theta,r\sin\theta)$: $J=\begin{pmatrix}\cos\theta&-r\sin\theta\\\sin\theta&r\cos\theta\end{pmatrix}$, $\det J=r$. Linear map $\mathbf{f}(\mathbf{x})=A\mathbf{x}$: $J=A$. Elementwise activation $\sigma(\mathbf{z})$: $J=\operatorname{diag}(\sigma'(z_i))$. Softmax: $J=\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$.

**Chain rule**: $J_{\mathbf{f}\circ\mathbf{g}}=J_{\mathbf{f}}J_{\mathbf{g}}$.

**Newton for systems**: solve $J(\mathbf{x}_k)\boldsymbol\delta=-\mathbf{f}(\mathbf{x}_k)$, $\mathbf{x}_{k+1}=\mathbf{x}_k+\boldsymbol\delta$.

**Inverse function theorem**: if $\det J(\mathbf{a})\ne0$ then $\mathbf{f}$ is locally invertible and $J_{\mathbf{f}^{-1}}=J_{\mathbf{f}}^{-1}$.

## 5. Syntax, rules and mathematics

- Shape: $\mathbb{R}^{m\times n}$ (numerator layout: output index = row).
- $\mathbf{f}(\mathbf{x}+\mathbf{h})=\mathbf{f}(\mathbf{x})+J\mathbf{h}+o(\|\mathbf{h}\|)$.
- Scalar function: $J=\nabla f^\top$ (a $1\times n$ row).
- Square case: volume scale $|\det J|$; orientation sign of $\det J$.
- Singular values of $J$: local stretch factors; $\|J\|_2$ is the local Lipschitz constant.
- Change of variables: $\int f(\mathbf{y})d\mathbf{y}=\int f(\mathbf{g}(\mathbf{x}))|\det J_{\mathbf{g}}(\mathbf{x})|d\mathbf{x}$.
- Autodiff: forward mode computes $J\mathbf{v}$, reverse mode computes $\mathbf{u}^\top J$; full Jacobian needs $n$ forward or $m$ reverse passes.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.optimize.approx_fprime`, `jax.jacfwd/jacrev`, `torch.autograd.functional.jacobian`. For large dimensions never form $J$; use JVP/VJP.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

# symbolic Jacobian of polar -> Cartesian
r, th = sp.symbols('r theta', positive=True)
F = sp.Matrix([r * sp.cos(th), r * sp.sin(th)])
J = F.jacobian([r, th])
print("Jacobian:\n", J, "\ndet:", sp.simplify(J.det()))

def num_jac(f, v, h=1e-6):
    return np.column_stack([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))])
rng = np.random.default_rng(0)

# elementwise activation and softmax Jacobians
z = rng.normal(size=4)
print("tanh Jacobian diagonal:", np.allclose(num_jac(np.tanh, z), np.diag(1 - np.tanh(z) ** 2), atol=1e-6))
p = np.exp(z) / np.exp(z).sum()
print("softmax Jacobian:", np.allclose(num_jac(lambda u: np.exp(u) / np.exp(u).sum(), z), np.diag(p) - np.outer(p, p), atol=1e-6))

# Jacobian of a layer: tanh(W x + b)
W, b = rng.normal(size=(3, 4)), rng.normal(size=3); layer = lambda u: np.tanh(W @ u + b); xx = rng.normal(size=4)
Jl = np.diag(1 - layer(xx) ** 2) @ W
print("layer Jacobian shape:", Jl.shape, "| matches numeric:", np.allclose(Jl, num_jac(layer, xx), atol=1e-6))
print("local Lipschitz constant (spectral norm):", np.linalg.norm(Jl, 2).round(4))

# Newton's method for a nonlinear system: x^2 + y^2 = 4, x*y = 1
def Fsys(v): return np.array([v[0] ** 2 + v[1] ** 2 - 4, v[0] * v[1] - 1])
def Jsys(v): return np.array([[2 * v[0], 2 * v[1]], [v[1], v[0]]])
v = np.array([2.0, 0.5])
for _ in range(8): v = v - np.linalg.solve(Jsys(v), Fsys(v))
print("Newton solution:", v.round(8), "| residual:", np.linalg.norm(Fsys(v)).round(12))

# change of variables: area of a unit disk via the polar Jacobian
rs = np.linspace(0, 1, 2001); area = np.trapezoid(2 * np.pi * rs, rs)
print("disk area via det J = r:", area.round(6), "(pi =", round(np.pi, 6), ")")

# normalizing flow: density of y = exp(x), x ~ N(0,1)  ->  log-normal
xs = np.linspace(0.2, 3, 5); y_ = np.exp(xs)
log_py = -0.5 * xs ** 2 - 0.5 * np.log(2 * np.pi) - np.log(np.abs(np.exp(xs)))
from scipy.stats import lognorm
print("flow density equals lognormal:", np.allclose(np.exp(log_py), lognorm.pdf(y_, s=1)))

# volume scaling of a linear map
A = rng.normal(size=(3, 3)); print("det J of linear map = det A:", np.isclose(np.linalg.det(num_jac(lambda u: A @ u, np.zeros(3))), np.linalg.det(A)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mixing up layout: rows = outputs, columns = inputs (numerator layout); transposed in denominator layout.
- Using the Jacobian when only the gradient (scalar output) is needed.
- Forming the full Jacobian for high-dimensional maps (memory $O(mn)$).
- Forgetting the absolute value in $|\det J|$ for densities.
- Multiplying Jacobians in the wrong order in the chain rule.

## 9. Edge cases

- Non-square Jacobians have no determinant (use pseudo-determinant/Gram determinant $\sqrt{\det J^\top J}$ for injective maps).
- Singular Jacobians ($\det J=0$) indicate local non-invertibility (collapse).
- ReLU networks: Jacobian is piecewise constant, undefined at kinks.
- Jacobian of a softmax/normalization is rank-deficient.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient is the Jacobian of a scalar function
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian is the Jacobian of the gradient
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/16 - Change of Variables|Change of Variables]] — change of variables uses $|\det J|$
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — vector-Jacobian products
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]] — Jacobian-vector products
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/38 - Implicit Differentiation|Implicit Differentiation]] — implicit differentiation uses Jacobians
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinant gives volume scaling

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
