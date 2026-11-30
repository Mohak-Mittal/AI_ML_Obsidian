---
title: "Vector-Jacobian Products"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Vector-Jacobian Products

## 1. What is it?

A **vector-Jacobian product (VJP)** computes $\mathbf{u}^\top J$ for a vector $\mathbf{u}\in\mathbb{R}^m$ and the Jacobian $J\in\mathbb{R}^{m\times n}$ of $\mathbf{f}:\mathbb{R}^n\to\mathbb{R}^m$, *without forming $J$*. In reverse-mode autodiff, $\mathbf{u}$ is the "cotangent" (gradient of the final scalar w.r.t. the outputs $\bar{\mathbf{y}}=\partial L/\partial\mathbf{y}$) and the VJP returns the gradient w.r.t. the inputs: $\bar{\mathbf{x}}=J^\top\bar{\mathbf{y}}$ (as a column vector). Every differentiable primitive in a framework registers a VJP ("backward") rule.

Intuition: instead of asking "how does a perturbation of the input change every output" (the full Jacobian), ask the transposed question: "how does each input affect the one scalar I care about".

## 2. Why does it exist?

For a scalar loss ($m=1$) a single VJP gives the entire gradient w.r.t. millions of parameters, at a cost comparable to one forward pass; this is why backpropagation scales. VJPs also compute Hessian-vector products (with forward-over-reverse), enable adjoint methods (neural ODEs), implicit differentiation, and gradient-based sensitivity of simulators.

## 3. When should I use it?

- Backpropagation: reverse-mode chain of VJPs.
- Efficient Hessian-vector products and influence functions.
- Adjoint sensitivity analysis for ODEs/PDEs.
- Differentiating through linear solves, optimizers, and physics simulators.

## 4. How does it work?

**VJP rules for common primitives** (given cotangent $\bar{\mathbf{y}}$):
- Linear $\mathbf{y}=W\mathbf{x}$: $\bar{\mathbf{x}}=W^\top\bar{\mathbf{y}}$, $\bar W=\bar{\mathbf{y}}\mathbf{x}^\top$.
- Elementwise $\mathbf{y}=\phi(\mathbf{x})$: $\bar{\mathbf{x}}=\bar{\mathbf{y}}\circ\phi'(\mathbf{x})$.
- Sum: $y=\sum x_i\Rightarrow\bar{\mathbf{x}}=\bar y\mathbf{1}$; mean: $\bar{\mathbf{x}}=\bar y\mathbf{1}/n$.
- Softmax: $\bar{\mathbf{z}}=\mathbf{p}\circ(\bar{\mathbf{y}}-\mathbf{p}^\top\bar{\mathbf{y}})$.
- Matmul $C=AB$: $\bar A=\bar CB^\top$, $\bar B=A^\top\bar C$.
- Layer norm, attention: composed similarly.

**Cost**: one VJP costs a small constant times evaluating $\mathbf{f}$ (the "cheap gradient principle", Baur-Strassen). The price: memory to store intermediate values from the forward pass (or recomputation via checkpointing).

**Jacobian by VJPs**: $m$ VJPs with $\mathbf{u}=\mathbf{e}_i$ give the rows of $J$; good when $m\ll n$.

## 5. Syntax, rules and mathematics

- $\mathrm{VJP}_{\mathbf{f}}(\mathbf{x},\mathbf{u})=J(\mathbf{x})^\top\mathbf{u}$.
- Chain: $\mathrm{VJP}_{\mathbf{f}\circ\mathbf{g}}(\mathbf{x},\mathbf{u})=\mathrm{VJP}_{\mathbf{g}}(\mathbf{x},\mathrm{VJP}_{\mathbf{f}}(\mathbf{g}(\mathbf{x}),\mathbf{u}))$.
- Fan-out (a variable used several times): cotangents add.
- Transpose relation: VJP is the transpose (adjoint) of the JVP.
- Hessian-vector product: $H\mathbf{v}=\nabla(\nabla f^\top\mathbf{v})$ = VJP of the gradient function applied to $\mathbf{v}$ (reverse-over-reverse) or JVP of the gradient (forward-over-reverse, cheaper).
- Cost: $O(1)\times$ forward pass per VJP.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`jax.vjp(f, x)` returns `(y, vjp_fn)`; `torch.autograd.functional.vjp(f, x, v)`; `torch.autograd.grad(outputs, inputs, grad_outputs=v)`.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
def num_jac(f, v, h=1e-6):
    return np.column_stack([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))])

# explicit VJP rules for primitives, each verified against the explicit Jacobian
W = rng.normal(size=(3, 5)); x = rng.normal(size=5); u = rng.normal(size=3)
def vjp_linear(x, u): return W.T @ u
def vjp_tanh(x, u): return u * (1 - np.tanh(x) ** 2)
def vjp_softmax(z, u): p = np.exp(z - z.max()) / np.exp(z - z.max()).sum(); return p * (u - p @ u)
checks = [("linear", lambda v: W @ v, vjp_linear, x, u), ("tanh", np.tanh, vjp_tanh, x, rng.normal(size=5)),
          ("softmax", lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum(), vjp_softmax, x, rng.normal(size=5))]
for name, f, vjp, xv, uv in checks:
    print(f"{name:>8}: VJP = u^T J ->", np.allclose(vjp(xv, uv), num_jac(f, xv).T @ uv, atol=1e-6))

# chained VJPs = backprop through f(x) = softmax(tanh(W x)), L = c^T y
c = rng.normal(size=3); y1 = W @ x; y2 = np.tanh(y1); y3 = np.exp(y2) / np.exp(y2).sum()
g3 = c; g2 = vjp_softmax(y2, g3); g1 = vjp_tanh(y1, g2); g0 = vjp_linear(x, g1)
loss = lambda v: c @ (lambda z: np.exp(z) / np.exp(z).sum())(np.tanh(W @ v))
print("backprop gradient:", np.allclose(g0, num_jac(lambda v: np.array([loss(v)]), x).ravel(), atol=1e-6))

# fan-out: cotangents add (f(x) = x * x elementwise product of the same variable)
fan = lambda v: v * np.sin(v); vj = lambda v, uu: uu * (np.sin(v) + v * np.cos(v))
print("fan-out accumulation:", np.allclose(vj(x, np.ones(5)), num_jac(fan, x).T @ np.ones(5), atol=1e-6))

# Hessian-vector product as a VJP/JVP of the gradient, without forming H
A = rng.normal(size=(5, 5)); fq = lambda v: np.sin(v).sum() + v @ A @ v
gq = lambda v: np.cos(v) + (A + A.T) @ v
vv = rng.normal(size=5); hvp = (gq(x + 1e-6 * vv) - gq(x - 1e-6 * vv)) / 2e-6
H = -np.diag(np.sin(x)) + A + A.T
print("Hessian-vector product matches H v:", np.allclose(hvp, H @ vv, atol=1e-5))

# computing a full Jacobian by VJPs (rows) is cheap when outputs are few; by JVPs (columns) when inputs are few
m, n = 3, 5; Jrows = np.vstack([vjp_linear(x, e) for e in np.eye(m)])
print("Jacobian rows from m VJPs equals W:", np.allclose(Jrows, W))
print("cost for loss with 1 output: 1 VJP for", n, "gradient entries; forward mode would need", n, "JVPs")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forming the full Jacobian when a VJP is enough.
- Mixing up VJP ($J^\top\mathbf{u}$) with JVP ($J\mathbf{v}$) dimensions.
- Forgetting to accumulate (add) cotangents for variables used multiple times.
- Applying the VJP with the wrong cotangent shape.
- Ignoring memory: reverse mode stores the forward activations.

## 9. Edge cases

- Non-differentiable primitives (argmax, sorting indices) have zero/undefined VJPs; use straight-through or relaxations.
- In-place operations can corrupt saved tensors.
- Custom VJPs are needed for numerically stable fused ops (log-softmax, normalization) and for implicit layers.
- Checkpointing trades compute for memory by recomputing forward segments inside the backward pass.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]] — JVPs are the transpose operation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]] — reverse-mode autodiff is a chain of VJPs
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobian being multiplied
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/04 - Chain Rule|Chain Rule]] — the chain rule
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/32 - Computational Graphs|Computational Graphs]] — computational graphs organize VJPs
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian-vector products via VJPs/JVPs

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/26 - Derivative of Matrix Inverse|Derivative of Matrix Inverse]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
