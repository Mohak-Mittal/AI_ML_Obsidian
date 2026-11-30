---
title: "Product and Quotient Rules"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Product and Quotient Rules

## 1. What is it?

The **product rule** $(fg)'=f'g+fg'$ and the **quotient rule** $\left(\dfrac fg\right)'=\dfrac{f'g-fg'}{g^2}$ ($g\ne0$) give derivatives of products and ratios of differentiable functions. For vector and matrix-valued functions the product rule has analogues: $\nabla(\mathbf{u}^\top\mathbf{v})=J_{\mathbf{u}}^\top\mathbf{v}+J_{\mathbf{v}}^\top\mathbf{u}$ and $d(AB)=dA\,B+A\,dB$ (order preserved).

Intuition (product): a rectangle with sides $f,g$ changes in area by the change in $f$ times $g$ plus $f$ times the change in $g$ (the tiny corner $\Delta f\Delta g$ vanishes in the limit).

## 2. Why does it exist?

Products appear in gated architectures (LSTM/GRU gates multiply), attention weights times values, bilinear layers and loss functions with weights; quotients appear in normalization (batch/layer norm, softmax, cosine similarity). Getting these derivatives right by hand is a core skill for custom layers.

## 3. When should I use it?

- Gradients of normalization layers and softmax.
- Gated units: $\mathbf{c}_t=\mathbf{f}\circ\mathbf{c}_{t-1}+\mathbf{i}\circ\mathbf{g}$.
- Cosine similarity and normalized vectors: $\mathbf{x}/\|\mathbf{x}\|$.
- Rational functions and ratios of expectations.

## 4. How does it work?

**Product**: $\frac d{dx}(x^2e^x)=2xe^x+x^2e^x$.
**Quotient**: $\frac d{dx}\frac{\sin x}{x}=\frac{x\cos x-\sin x}{x^2}$.

**Derivation of the quotient rule**: $\frac fg=f\cdot g^{-1}$; product plus chain: $f'g^{-1}+f\cdot(-g^{-2}g')=\frac{f'g-fg'}{g^2}$.

**Normalization example**: $\hat{\mathbf{x}}=\mathbf{x}/\|\mathbf{x}\|$ has Jacobian $\frac1{\|\mathbf{x}\|}\bigl(I-\hat{\mathbf{x}}\hat{\mathbf{x}}^\top\bigr)$ (projection orthogonal to $\mathbf{x}$; scaling does not change the direction).

**Softmax Jacobian** $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$ comes from the quotient rule applied to $e^{z_i}/\sum e^{z_k}$.

**Layer norm**: $y_i=(x_i-\mu)/\sigma$ requires differentiating through $\mu$ and $\sigma$: $\partial y/\partial x=\frac1\sigma\bigl(I-\frac1nJ-\frac1n\mathbf{y}\mathbf{y}^\top\bigr)$ ($J$ = ones matrix).

## 5. Syntax, rules and mathematics

- Product: $(fg)'=f'g+fg'$; $(fgh)'=f'gh+fg'h+fgh'$.
- Quotient: $(f/g)'=(f'g-fg')/g^2$; reciprocal: $(1/g)'=-g'/g^2$.
- Dot product: $\nabla_{\mathbf{x}}(\mathbf{a}(\mathbf{x})^\top\mathbf{b}(\mathbf{x}))=J_{\mathbf{a}}^\top\mathbf{b}+J_{\mathbf{b}}^\top\mathbf{a}$.
- Scalar times vector: $\nabla(f\mathbf{v})$: $J=\mathbf{v}\nabla f^\top+fJ_{\mathbf{v}}$.
- Matrix product: $d(AB)=(dA)B+A(dB)$; $d(A^{-1})=-A^{-1}(dA)A^{-1}$.
- Hadamard: $d(\mathbf{u}\circ\mathbf{v})=d\mathbf{u}\circ\mathbf{v}+\mathbf{u}\circ d\mathbf{v}$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

No parameters. Validate by finite differences: `(f(x+h)-f(x-h))/(2h)`.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x = sp.symbols('x')
print("product :", sp.simplify(sp.diff(x**2 * sp.exp(x), x)))
print("quotient:", sp.simplify(sp.diff(sp.sin(x) / x, x)))

def num_jac(f, v, h=1e-6):
    return np.column_stack([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))])

rng = np.random.default_rng(0)
# normalization Jacobian
v = rng.normal(size=4); n = np.linalg.norm(v); vh = v / n
J = (np.eye(4) - np.outer(vh, vh)) / n
print("normalize Jacobian ok:", np.allclose(J, num_jac(lambda u: u / np.linalg.norm(u), v), atol=1e-6))
print("J v = 0 (scaling invariance):", np.allclose(J @ v, 0))

# softmax Jacobian = diag(p) - p p^T
z = rng.normal(size=5); p = np.exp(z) / np.exp(z).sum()
Jsm = np.diag(p) - np.outer(p, p)
print("softmax Jacobian ok:", np.allclose(Jsm, num_jac(lambda u: np.exp(u) / np.exp(u).sum(), z), atol=1e-6), "| rows sum to 0:", np.allclose(Jsm.sum(1), 0))

# layer norm Jacobian
def ln(u, eps=0.0): return (u - u.mean()) / np.sqrt(u.var() + eps)
xx = rng.normal(size=6); y = ln(xx); sd = xx.std()
Jln = (np.eye(6) - np.ones((6, 6)) / 6 - np.outer(y, y) / 6) / sd
print("layer-norm Jacobian ok:", np.allclose(Jln, num_jac(ln, xx), atol=1e-5))

# dot-product rule: grad of a(x)^T b(x)
A = rng.normal(size=(3, 3)); B = rng.normal(size=(3, 3)); xv = rng.normal(size=3)
a_fn, b_fn = lambda u: np.tanh(A @ u), lambda u: B @ u ** 2
Ja = num_jac(a_fn, xv); Jb = num_jac(b_fn, xv)
grad_rule = Ja.T @ b_fn(xv) + Jb.T @ a_fn(xv)
grad_num = num_jac(lambda u: np.array([a_fn(u) @ b_fn(u)]), xv).ravel()
print("dot product rule ok:", np.allclose(grad_rule, grad_num, atol=1e-5))

# matrix product rule: d(AB)
t = 1e-6; At = lambda s: A + s * np.eye(3); Bt = lambda s: B + s * np.ones((3, 3))
d_num = (At(t) @ Bt(t) - At(-t) @ Bt(-t)) / (2 * t); d_rule = np.eye(3) @ B + A @ np.ones((3, 3))
print("matrix product rule ok:", np.allclose(d_num, d_rule, atol=1e-5))

# cosine similarity gradient from product/quotient rules
a, b = rng.normal(size=4), rng.normal(size=4)
cos = lambda u: (u @ b) / (np.linalg.norm(u) * np.linalg.norm(b))
g_rule = b / (np.linalg.norm(a) * np.linalg.norm(b)) - (a @ b) * a / (np.linalg.norm(a) ** 3 * np.linalg.norm(b))
print("cosine gradient ok:", np.allclose(g_rule, num_jac(lambda u: np.array([cos(u)]), a).ravel(), atol=1e-6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using $(fg)'=f'g'$ or reversing the sign in the quotient numerator.
- Forgetting to differentiate the normalization constant in $\mathbf{x}/\|\mathbf{x}\|$ and layer norm.
- Dropping the $-p_ip_j$ term in the softmax Jacobian (diagonal-only approximation).
- Changing order in matrix products when applying the product rule.
- Dividing by a $g$ that may be zero.

## 9. Edge cases

- Quotient rule requires $g\ne0$; near zero derivatives blow up (use $\epsilon$ in denominators).
- Layer norm Jacobian is singular (outputs lie on a constrained subspace: zero mean, fixed norm).
- Softmax Jacobian is singular (rows sum to zero) because probabilities sum to 1.
- Hadamard products with masks produce zero gradient where the mask is 0.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/03 - Differentiation Rules|Differentiation Rules]] — basic differentiation rules
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/04 - Chain Rule|Chain Rule]] — chain rule combines with these rules
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobians of vector functions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/42 - Score Function Estimator|Score Function Estimator]] — log-derivative trick builds on product/quotient rules
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/48 - Softmax and Log-Sum-Exp Derivatives|Softmax and Log-Sum-Exp Derivatives]] — softmax derivative
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/26 - Derivative of Matrix Inverse|Derivative of Matrix Inverse]] — derivative of the matrix inverse uses the matrix product rule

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/04 - Chain Rule|Chain Rule]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/06 - Partial Derivatives|Partial Derivatives]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
