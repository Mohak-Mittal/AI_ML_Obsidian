---
title: "Reverse Mode Autodiff"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Reverse Mode Autodiff

## 1. What is it?

**Reverse mode automatic differentiation** computes gradients in two phases. The **forward pass** evaluates the function and records the operations (the *tape* / computational graph) together with the intermediate values needed later. The **backward pass** sweeps the tape in reverse order, propagating the **adjoint** $\bar v_i=\partial L/\partial v_i$ from the output (seeded with $\bar L=1$) to the inputs, accumulating contributions wherever a value is used more than once. One backward pass yields the gradient with respect to *all* inputs and parameters at a cost comparable to a few forward evaluations.

**Backpropagation** is reverse-mode AD applied to a neural network's loss.

## 2. Why does it exist?

It is the reason training networks with billions of parameters is feasible: a scalar loss with $n$ inputs needs one reverse sweep instead of $n$ forward ones. Understanding its mechanics (adjoint accumulation, saved activations, memory use, in-place pitfalls, gradient checkpointing, custom backward functions) is needed to debug training, reduce memory, and implement novel layers.

## 3. When should I use it?

- Training neural networks and any model with a scalar loss.
- Gradients of simulators/renderers/physics with many parameters.
- Hessian-vector products (reverse inside forward or vice versa).
- Meta-learning/hyperparameter gradients (differentiating through training).

## 4. How does it work?

**Algorithm**: let the computation be $v_i=\phi_i(v_{\text{pa}(i)})$ for $i=1..N$ with $v_N=L$. Initialize $\bar v_N=1$, others 0. For $i=N$ down to 1: for each parent $j$ of $i$, $\bar v_j\mathrel{+=}\bar v_i\,\partial\phi_i/\partial v_j$.

**Worked example**: $L=(wx+b-y)^2$ with $x=2,w=3,b=1,y=4$: $a=wx=6$, $z=a+b=7$, $r=z-y=3$, $L=r^2=9$. Backward: $\bar L=1$; $\bar r=2r=6$; $\bar z=6$; $\bar y=-6$; $\bar a=6$, $\bar b=6$; $\bar w=\bar a\,x=12$, $\bar x=\bar a\,w=18$.

**Memory vs compute**: the backward pass needs forward intermediates. **Gradient checkpointing** stores only some activations and recomputes the rest, cutting memory to $O(\sqrt T)$ for $\sim33\%$ more compute.

**Mini-batches** and **shared parameters** simply accumulate adjoints (sum over uses). **Custom backward** rules replace the default for stability/efficiency (e.g. fused log-softmax, straight-through estimators, implicit differentiation).

**Reverse over reverse** gives Hessian-vector products; **forward over reverse** is cheaper.

## 5. Syntax, rules and mathematics

- Adjoint recursion: $\bar v_j=\sum_{i:\,j\in\text{pa}(i)}\bar v_i\,\partial v_i/\partial v_j$.
- Cost: $\text{time}(\nabla L)\le c\cdot\text{time}(L)$ with $c\approx3$-$5$ (cheap gradient principle).
- Memory: $O(T)$ stored values (checkpointing: $O(\sqrt T)$).
- Reverse mode of a map $\mathbb{R}^n\to\mathbb{R}^m$ costs $m$ sweeps for the Jacobian.
- Linear layer: $\bar W=\bar{\mathbf{y}}\mathbf{x}^\top$ (outer product), $\bar{\mathbf{x}}=W^\top\bar{\mathbf{y}}$.
- Gradient accumulation across micro-batches equals the full-batch gradient (for sums of per-sample losses).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Framework switches: `loss.backward()`, `torch.autograd.grad`, `retain_graph`, `detach`, `torch.no_grad`, `requires_grad_`, `jax.grad`, `jax.checkpoint`. Zero gradients between steps (PyTorch accumulates into `.grad`).

## 7. My practical examples

```python
import numpy as np

# reverse-mode engine for NumPy arrays (supports +, *, @, tanh, sum, mean, exp, log)
class T:
    def __init__(self, data, parents=(), back=None): self.data = np.asarray(data, float); self.grad = np.zeros_like(self.data); self.parents, self.back = parents, back
    def _w(o): return o if isinstance(o, T) else T(o)
    def __add__(s, o): o = T._w(o); return T(s.data + o.data, (s, o), lambda g: [unbroadcast(g, s.data.shape), unbroadcast(g, o.data.shape)])
    __radd__ = __add__
    def __sub__(s, o): o = T._w(o); return T(s.data - o.data, (s, o), lambda g: [unbroadcast(g, s.data.shape), unbroadcast(-g, o.data.shape)])
    def __mul__(s, o): o = T._w(o); return T(s.data * o.data, (s, o), lambda g: [unbroadcast(g * o.data, s.data.shape), unbroadcast(g * s.data, o.data.shape)])
    __rmul__ = __mul__
    def __matmul__(s, o): o = T._w(o); return T(s.data @ o.data, (s, o), lambda g: [g @ o.data.T, s.data.T @ g])
    def tanh(s): t = np.tanh(s.data); return T(t, (s,), lambda g: [g * (1 - t ** 2)])
    def exp(s): e = np.exp(s.data); return T(e, (s,), lambda g: [g * e])
    def log(s): return T(np.log(s.data), (s,), lambda g: [g / s.data])
    def sum(s): return T(s.data.sum(), (s,), lambda g: [np.ones_like(s.data) * g])
    def mean(s): return T(s.data.mean(), (s,), lambda g: [np.ones_like(s.data) * g / s.data.size])
    def backward(self):
        order, seen = [], set()
        def topo(v):
            if id(v) in seen: return
            seen.add(id(v)); [topo(p) for p in v.parents]; order.append(v)
        topo(self); self.grad = np.ones_like(self.data)
        for v in reversed(order):
            if v.back:
                for p, g in zip(v.parents, v.back(v.grad)): p.grad = p.grad + g          # accumulate for fan-out
def unbroadcast(g, shape):
    while g.ndim > len(shape): g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1: g = g.sum(i, keepdims=True)
    return g

# worked example: L = (w x + b - y)^2
x, w, b, y = T(2.0), T(3.0), T(1.0), T(4.0); r = w * x + b - y; L = r * r; L.backward()
print("L =", L.data, "| dL/dw =", w.grad, "(12) | dL/dx =", x.grad, "(18) | dL/db =", b.grad, "(6) | dL/dy =", y.grad, "(-6)")

# an MLP with batch data, checked against finite differences
rng = np.random.default_rng(0)
X = T(rng.normal(size=(16, 3))); Y = rng.normal(size=(16, 1))
W1, b1, W2, b2 = T(rng.normal(size=(3, 5)) * 0.5), T(np.zeros((1, 5))), T(rng.normal(size=(5, 1)) * 0.5), T(np.zeros((1, 1)))
def forward(W1, b1, W2, b2):
    h = (X @ W1 + b1).tanh(); err = (h @ W2 + b2) - Y; return (err * err).mean()
loss = forward(W1, b1, W2, b2); loss.backward()
def numgrad(param, i, h=1e-6):
    g = np.zeros_like(param.data)
    for idx in np.ndindex(*param.data.shape):
        param.data[idx] += h; lp = forward(W1, b1, W2, b2).data; param.data[idx] -= 2 * h; lm = forward(W1, b1, W2, b2).data; param.data[idx] += h
        g[idx] = (lp - lm) / (2 * h)
    return g
for name, p in (("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)): print(f"{name}: max |autograd - numeric| = {np.abs(p.grad - numgrad(p, 0)).max():.2e}")

# train with the autograd engine
for step in range(300):
    for p in (W1, b1, W2, b2): p.grad = np.zeros_like(p.data)
    loss = forward(W1, b1, W2, b2); loss.backward()
    for p in (W1, b1, W2, b2): p.data -= 0.1 * p.grad
print("loss after 300 steps:", np.round(float(loss.data), 4))

# gradient accumulation over micro-batches equals the full-batch gradient
def batch_grad(rows):
    for p in (W1, b1, W2, b2): p.grad = np.zeros_like(p.data)
    h = (T(X.data[rows]) @ W1 + b1).tanh(); e = (h @ W2 + b2) - Y[rows]; (e * e).sum().backward(); return W2.grad.copy()
full = batch_grad(np.arange(16)); acc = batch_grad(np.arange(8)) + batch_grad(np.arange(8, 16))
print("micro-batch accumulation equals full batch:", np.allclose(full, acc))

# memory model for a deep chain: stored activations with and without checkpointing
L_ = 1024; print("activations stored:", L_, "| with sqrt checkpointing:", int(2 * np.sqrt(L_)), "(+1 extra forward pass)")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting to zero gradients between steps (PyTorch accumulates).
- Calling `backward()` twice without `retain_graph`.
- Breaking the graph with `detach()`/NumPy conversions and silently getting zero gradients.
- In-place operations that overwrite values needed for the backward pass.
- Assuming reverse mode is cheap in memory.
- Not summing adjoints for shared variables/broadcast dimensions.

## 9. Edge cases

- Non-differentiable ops (argmax, round): gradient zero or undefined; use surrogates.
- NaNs in backward from $\log0$, $\sqrt0$, division by 0, or overflowing $\exp$ even when the forward value is finite.
- Large graphs: use checkpointing, reversible layers, or activation offloading.
- Second-order derivatives require `create_graph=True` or composing JVP/VJP.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]] — automatic differentiation overview
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/30 - Forward Mode Autodiff|Forward Mode Autodiff]] — forward mode is the complement
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — vector-Jacobian products
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/32 - Computational Graphs|Computational Graphs]] — computational graphs underlie the tape
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/04 - Chain Rule|Chain Rule]] — the chain rule
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic gradients use backprop gradients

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/30 - Forward Mode Autodiff|Forward Mode Autodiff]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/32 - Computational Graphs|Computational Graphs]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
