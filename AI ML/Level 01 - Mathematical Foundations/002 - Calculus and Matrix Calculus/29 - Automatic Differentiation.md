---
title: "Automatic Differentiation"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Automatic Differentiation

## 1. What is it?

**Automatic differentiation (AD, autodiff)** computes exact derivatives of functions *defined by programs* by applying the chain rule systematically to the elementary operations the program executes. It is neither numerical differentiation (finite differences, approximate, step-size dependent) nor symbolic differentiation (manipulates expressions, can cause expression swell). AD yields derivatives accurate to machine precision at a small constant-factor cost over evaluating the function.

There are two modes: **forward mode** (propagates tangents with the computation; efficient for few inputs) and **reverse mode** (record the computation, then propagate cotangents backwards; efficient for few outputs, i.e. gradients of scalar losses). Backpropagation is reverse-mode AD.

## 2. Why does it exist?

AD is the engine of deep learning frameworks (PyTorch, JAX, TensorFlow): you write the forward computation, derivatives come for free, even through loops, conditionals and user-defined functions. It enables rapid experimentation with novel architectures, differentiable physics/rendering/optimization, probabilistic programming (HMC, variational inference) and scientific machine learning.

## 3. When should I use it?

- Training any gradient-based model.
- Hessian-vector products, Jacobians, higher-order derivatives.
- Differentiable simulators, rendering, optimization layers.
- Sensitivity analysis and gradient-based hyperparameter optimization.

## 4. How does it work?

**Idea**: any program is a composition of elementary operations ($+,\times,\sin,\exp,\ldots$) whose derivatives are known; evaluate them numerically (not symbolically) and combine with the chain rule.

**Cost model**: forward mode: one JVP $\approx2$-$3\times$ evaluation; full Jacobian $n$ passes. Reverse mode: one VJP $\approx2$-$4\times$ evaluation (cheap-gradient principle); full Jacobian $m$ passes; memory $O(\text{ops})$ for the tape unless checkpointed.

**Implementation strategies**: operator overloading on a tape (PyTorch), source transformation / tracing and compilation (JAX/XLA, Tapenade), define-by-run vs define-then-run graphs.

**Primitives and custom rules**: each primitive defines its JVP/VJP; users can register custom ones (stable fused ops, implicit layers, straight-through estimators).

**Higher order**: compose modes: Hessian = forward-over-reverse (`jacfwd(jacrev(f))`), HVP cheaper.

**Limitations**: control-flow, in-place mutation, non-differentiable ops, numerical issues (overflow in intermediate values), memory for long computations.

## 5. Syntax, rules and mathematics

- Exactness: derivatives of the *implemented* function (including its floating-point quirks), accurate to $O(\varepsilon_{\text{mach}})$.
- Cheap gradient: $\text{cost}(\nabla f)\le c\cdot\text{cost}(f)$ with $c\approx3$-$5$.
- Forward mode computes $J\mathbf{v}$; reverse mode computes $\mathbf{u}^\top J$.
- Reverse memory: $O(T)$ for $T$ operations (stored intermediates).
- Checkpointing: memory $O(\sqrt T)$ with one extra forward pass, or $O(\log T)$ with $O(\log T)$ recomputation.
- AD of an iterative solver differentiates the iterations (or use the implicit function theorem for fixed points).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Practical settings: `requires_grad`, `torch.no_grad()`, `detach()`, `retain_graph`, `create_graph=True` (higher-order), gradient checkpointing, mixed precision with loss scaling.

## 7. My practical examples

```python
import numpy as np

# a minimal reverse-mode AD engine (scalar tape)
class Var:
    def __init__(self, val, parents=(), grad_fns=()): self.val, self.parents, self.grad_fns, self.grad = val, parents, grad_fns, 0.0
    def _w(o): return o if isinstance(o, Var) else Var(o)
    def __add__(s, o): o = Var._w(o); return Var(s.val + o.val, (s, o), (lambda g: g, lambda g: g))
    __radd__ = __add__
    def __mul__(s, o): o = Var._w(o); return Var(s.val * o.val, (s, o), (lambda g: g * o.val, lambda g: g * s.val))
    __rmul__ = __mul__
    def __sub__(s, o): o = Var._w(o); return Var(s.val - o.val, (s, o), (lambda g: g, lambda g: -g))
    def __truediv__(s, o): o = Var._w(o); return Var(s.val / o.val, (s, o), (lambda g: g / o.val, lambda g: -g * s.val / o.val ** 2))
    def __pow__(s, p): return Var(s.val ** p, (s,), (lambda g: g * p * s.val ** (p - 1),))
    def backward(self):
        order, seen = [], set()
        def topo(v):
            if id(v) in seen: return
            seen.add(id(v)); [topo(p) for p in v.parents]; order.append(v)
        topo(self); self.grad = 1.0
        for v in reversed(order):
            for p, fn in zip(v.parents, v.grad_fns): p.grad += fn(v.grad)       # accumulate (fan-out)
def vsin(a): return Var(np.sin(a.val), (a,), (lambda g: g * np.cos(a.val),))
def vexp(a): return Var(np.exp(a.val), (a,), (lambda g: g * np.exp(a.val),))
def vlog(a): return Var(np.log(a.val), (a,), (lambda g: g / a.val,))

# f(x,y) = sin(x*y) + exp(x)/(y^2+1) * x   (x is used several times)
def f(x, y): return vsin(x * y) + vexp(x) / (y * y + 1.0) * x
x, y = Var(0.7), Var(1.3); out = f(x, y); out.backward()
fnum = lambda a, b: np.sin(a * b) + np.exp(a) / (b ** 2 + 1) * a; h = 1e-6
print("reverse-mode gradient:", np.round([x.grad, y.grad], 8))
print("finite differences   :", np.round([(fnum(0.7 + h, 1.3) - fnum(0.7 - h, 1.3)) / (2 * h), (fnum(0.7, 1.3 + h) - fnum(0.7, 1.3 - h)) / (2 * h)], 8))

# AD works through loops and branches (it differentiates the executed path)
def program(x, n):
    acc = Var(1.0)
    for i in range(n):
        acc = acc * x + (1.0 if i % 2 == 0 else 0.5)
    return acc * acc if acc.val > 0 else acc
xv = Var(0.9); r = program(xv, 5); r.backward()
pn = lambda a: (lambda acc: acc * acc)(__import__('functools').reduce(lambda ac, i: ac * a + (1.0 if i % 2 == 0 else 0.5), range(5), 1.0))
print("loop program gradient:", np.round(xv.grad, 6), "| numeric:", np.round((pn(0.9 + h) - pn(0.9 - h)) / (2 * h), 6))

# AD vs finite differences accuracy: AD is exact up to rounding
g = lambda a: np.exp(np.sin(a ** 2)); xa = 1.234
exact = np.exp(np.sin(xa ** 2)) * np.cos(xa ** 2) * 2 * xa
for hh in (1e-4, 1e-8, 1e-12): print(f"finite-diff h={hh:.0e}: error {abs((g(xa + hh) - g(xa - hh)) / (2 * hh) - exact):.2e}")
t = Var(xa); o = vexp(vsin(t * t)); o.backward(); print("AD error:", f"{abs(t.grad - exact):.2e}")

# cost model: gradient of an n-input scalar function needs 1 reverse pass but n forward passes
for n in (10, 1000, 10**6): print(f"n={n:>7}: forward-mode passes {n}, reverse-mode passes 1")

# gradient checkpointing memory model: store sqrt(T) activations
T = 10000; print("tape memory units:", T, "| with sqrt-checkpointing:", int(2 * np.sqrt(T)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Calling finite differences "automatic differentiation".
- Forgetting that AD differentiates the implemented program (including bugs, truncation, and numerical instabilities).
- Detaching tensors accidentally (breaking the graph).
- Using reverse mode for many outputs/few inputs (or forward mode for the opposite).
- In-place modifications of tensors needed for the backward pass.
- Ignoring memory growth of long unrolled computations.

## 9. Edge cases

- Control flow depending on inputs yields piecewise derivatives; gradient is of the executed branch.
- Non-differentiable operations: argmax, rounding, sampling; derivatives are zero or undefined.
- Unstable intermediate values (overflow in $e^x$) produce NaN gradients even if the final function is finite.
- AD through fixed-point/optimization loops may be inefficient or wrong; use implicit differentiation.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/30 - Forward Mode Autodiff|Forward Mode Autodiff]] — forward mode in detail
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]] — reverse mode in detail
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — VJP primitives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]] — JVP primitives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/32 - Computational Graphs|Computational Graphs]] — the computational graph
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/33 - Symbolic Differentiation|Symbolic Differentiation]] — contrast: symbolic differentiation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/34 - Numerical Differentiation|Numerical Differentiation]] — contrast: numerical differentiation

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/30 - Forward Mode Autodiff|Forward Mode Autodiff]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
