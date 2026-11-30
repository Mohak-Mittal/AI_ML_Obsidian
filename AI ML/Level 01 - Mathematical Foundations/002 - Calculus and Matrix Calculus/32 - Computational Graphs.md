---
title: "Computational Graphs"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Computational Graphs

## 1. What is it?

A **computational graph** is a directed acyclic graph (DAG) representing a computation: nodes are values (inputs, parameters, intermediate results, outputs) or operations, and edges show data dependencies. Automatic differentiation operates on this graph: the forward pass evaluates nodes in topological order; the backward pass visits them in reverse, applying each operation's local derivative.

Two styles: **static** graphs (define then run: TensorFlow 1.x, `jax.jit` traced graphs) enabling global optimization; **dynamic** graphs (define by run: PyTorch eager) built on the fly, naturally supporting Python control flow.

## 2. Why does it exist?

Seeing a model as a graph clarifies gradient flow: which parameters influence the loss, where gradients can vanish or explode, how skip connections create parallel paths, where shared weights accumulate gradients, which operations dominate memory, and how a compiler can fuse operations. Graphs also support optimization (common-subexpression elimination, kernel fusion), parallelism, serialization (ONNX) and visualization for debugging.

## 3. When should I use it?

- Understanding backprop paths and gradient accumulation.
- Debugging shape/dtype/detach problems.
- Optimizing performance (fusion, memory planning, checkpointing).
- Exporting and deploying models (ONNX, TorchScript, XLA).

## 4. How does it work?

**Example**: $L=(wx+b-y)^2$ yields nodes $a=wx$, $z=a+b$, $r=z-y$, $L=r^2$, with edges $w,x\to a$; $a,b\to z$; $z,y\to r$; $r\to L$.

**Topological order** guarantees every node is computed after its inputs and every adjoint is complete before it is propagated further.

**Fan-out and fan-in**: a node used by several consumers receives the *sum* of the adjoints (multivariate chain rule). Residual connections create two paths from input to output; the gradient is the sum over paths: $\partial(x+F(x))/\partial x=I+J_F$.

**Graph transformations**: constant folding, common-subexpression elimination, operator fusion (e.g. matmul+bias+ReLU), dead-code elimination, memory planning (reuse buffers), rematerialization.

**Graph vs eager trade-offs**: eager is easy to debug; graph mode enables whole-program optimization; tracing captures only the executed control-flow path unless special constructs (`lax.cond`, `torch.cond`) are used.

## 5. Syntax, rules and mathematics

- Gradient w.r.t. node $v$: sum over paths from $v$ to the output of the product of local Jacobians along the path.
- Number of paths can grow exponentially with depth; the adjoint recursion computes the sum in linear time (dynamic programming).
- Depth of the graph controls vanishing/exploding behaviour; width controls parallelism.
- Memory $\propto$ number of stored edges (activations).
- Acyclic requirement: recurrent computation is unrolled in time (BPTT) to stay a DAG.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Tools: `torch.fx`, `torchviz.make_dot`, `jax.make_jaxpr`, TensorBoard graph, ONNX export. Inspect `tensor.grad_fn` chains in PyTorch.

## 7. My practical examples

```python
import numpy as np

# explicit graph structure: nodes with operation, parents; compute topological order and visit
graph = {"w": [], "x": [], "b": [], "y": [], "a": ["w", "x"], "z": ["a", "b"], "r": ["z", "y"], "L": ["r"]}
def topo(graph):
    order, seen = [], set()
    def visit(n):
        if n in seen: return
        seen.add(n); [visit(p) for p in graph[n]]; order.append(n)
    for n in graph: visit(n)
    return order
order = topo(graph); print("topological order:", order)

# evaluate, then backprop by walking the graph in reverse
vals = {"w": 3.0, "x": 2.0, "b": 1.0, "y": 4.0}
ops = {"a": lambda v: v["w"] * v["x"], "z": lambda v: v["a"] + v["b"], "r": lambda v: v["z"] - v["y"], "L": lambda v: v["r"] ** 2}
local = {"a": {"w": lambda v: v["x"], "x": lambda v: v["w"]}, "z": {"a": lambda v: 1.0, "b": lambda v: 1.0},
         "r": {"z": lambda v: 1.0, "y": lambda v: -1.0}, "L": {"r": lambda v: 2 * v["r"]}}
for n in order:
    if n in ops: vals[n] = ops[n](vals)
adj = {n: 0.0 for n in graph}; adj["L"] = 1.0
for n in reversed(order):
    for p in graph[n]: adj[p] += adj[n] * local[n][p](vals)
print("values:", {k: vals[k] for k in ('a', 'z', 'r', 'L')}, "| adjoints:", {k: adj[k] for k in ('w', 'x', 'b', 'y')})

# paths and fan-out: f(x) = x * x + sin(x) has x feeding three nodes
xv = 1.3; df = 2 * xv + np.cos(xv)
print("sum over paths (x*x gives two paths, sin gives one):", np.round(df, 8), "| numeric:", np.round(((xv + 1e-6) ** 2 + np.sin(xv + 1e-6) - (xv - 1e-6) ** 2 - np.sin(xv - 1e-6)) / 2e-6, 8))

# residual connection: two paths from input to output
rng = np.random.default_rng(0); W = rng.normal(size=(4, 4)) * 0.1
F = lambda v: np.tanh(W @ v); JF = lambda v: np.diag(1 - np.tanh(W @ v) ** 2) @ W
v0 = rng.normal(size=4); J_res = np.eye(4) + JF(v0)
Jnum = np.column_stack([((v0 + 1e-6 * e) + F(v0 + 1e-6 * e) - (v0 - 1e-6 * e) - F(v0 - 1e-6 * e)) / 2e-6 for e in np.eye(4)])
print("Jacobian of x + F(x) = I + J_F:", np.allclose(J_res, Jnum, atol=1e-6))

# number of paths grows exponentially but the adjoint recursion is linear
depth = 30; paths = 1
for _ in range(depth): paths *= 2
print(f"a chain of {depth} residual blocks has {paths:,} input-output paths, yet backprop is {depth} steps")

# counting dependencies: which parameters influence the loss
dep = {"L": ["r"], "r": ["z", "y"], "z": ["a", "b"], "a": ["w", "x"], "w": [], "x": [], "b": [], "y": [], "unused": []}
def ancestors(n, g, acc=None):
    acc = acc if acc is not None else set()
    for p in g[n]:
        if p not in acc: acc.add(p); ancestors(p, g, acc)
    return acc
print("loss depends on:", sorted(ancestors("L", dep)), "| 'unused' never receives a gradient")

# fusing operations reduces memory traffic (conceptual): unfused stores 3 temporaries, fused stores 0
xs = rng.normal(size=1_000_000); unfused_tmp = 3 * xs.nbytes
print("temporary memory unfused (MB):", unfused_tmp / 1e6, "| fused: 0")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Assuming gradients exist for every parameter (unused parameters get no/zero gradient).
- Forgetting that tracing captures only one branch of Python control flow.
- Accidentally detaching a subgraph (data converted to NumPy or `.item()` calls).
- Holding references to the whole graph (memory leaks) when logging losses (use `.item()`/`.detach()`).
- Cycles in recurrent models must be unrolled; truncating BPTT cuts gradient flow.

## 9. Edge cases

- Shared parameters appear as multiple nodes; adjoints sum.
- Dynamic shapes/control flow complicate compilation.
- In-place ops mutate values the backward pass needs.
- Very deep or very wide graphs stress memory; checkpointing and sharding help.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]] — reverse-mode traversal of the graph
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]] — automatic differentiation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/04 - Chain Rule|Chain Rule]] — chain rule along paths
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — local VJPs at each node
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/30 - Forward Mode Autodiff|Forward Mode Autodiff]] — forward-mode traversal
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic training gradients flow through the graph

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/33 - Symbolic Differentiation|Symbolic Differentiation]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
