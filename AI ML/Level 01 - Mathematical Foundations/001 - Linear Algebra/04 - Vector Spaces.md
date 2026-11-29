---
title: "Vector Spaces"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Vector Spaces

## 1. What is it?

A **vector space** over a field $\mathbb{F}$ is a set $V$ (whose elements are called vectors) together with two operations, **vector addition** $+:V\times V\to V$ and **scalar multiplication** $\cdot:\mathbb{F}\times V\to V$, that satisfy eight axioms. It is the abstract container in which all of linear algebra happens.

Intuition: a vector space is any collection of objects where you can add any two and stretch any one and *never leave the collection*. $\mathbb{R}^n$ is the prototype, but so are: all polynomials of degree $\le d$, all $m\times n$ matrices, all continuous functions on $[0,1]$, all solutions of a homogeneous linear ODE.

## 2. Why does it exist?

Abstraction lets one theory cover many things. A theorem proved for "any vector space" applies simultaneously to feature vectors, to polynomials in kernel methods, and to infinite-dimensional function spaces (Hilbert spaces) that underlie kernel machines, Fourier analysis and Gaussian processes. It also tells you precisely what structure you can rely on: if a set is not closed under addition or scaling, linear techniques fail on it.

## 3. When should I use it?

- Checking whether a set of objects (e.g. all probability vectors) can be treated with linear tools. (Probability vectors are **not** a vector space: sums do not stay normalized.)
- Choosing a representation space for data: $\mathbb{R}^d$ for features, $\mathbb{R}^{m\times n}$ for images or weights, function spaces for kernels.
- Proving properties (dimension, basis, decomposition) in a general setting.
- Recognizing solution sets: all solutions of $A\mathbf{x}=\mathbf{0}$ form a vector space (the null space).

## 4. How does it work?

To prove a set $V$ with given operations is a vector space, verify closure and the axioms. In practice, for a **subset** of a known space, it is enough to check the subspace test (see Subspaces).

**Example**: $P_2=\{a+bx+cx^2\}$. Adding two such polynomials gives another one; scaling gives another one; the zero polynomial is the zero vector; $-p$ is the additive inverse. So $P_2$ is a 3-dimensional vector space with basis $\{1,x,x^2\}$ and is "the same as" $\mathbb{R}^3$ via coordinates $(a,b,c)$ (an *isomorphism*).

**Non-example**: $\{(x,y):x,y\ge0\}$ (first quadrant). Closed under addition, but $-1\cdot(1,1)=(-1,-1)$ leaves the set, so it fails scalar closure.

**Non-example**: $\{(x,y):x+y=1\}$ (a line not through the origin). It does not contain $\mathbf{0}$ and is not closed under addition.

## 5. Syntax, rules and mathematics

**The eight axioms** (for all $\mathbf{u,v,w}\in V$ and $a,b\in\mathbb{F}$), plus closure of both operations:

1. $\mathbf{u}+\mathbf{v}=\mathbf{v}+\mathbf{u}$
2. $(\mathbf{u}+\mathbf{v})+\mathbf{w}=\mathbf{u}+(\mathbf{v}+\mathbf{w})$
3. $\exists\,\mathbf{0}:\ \mathbf{v}+\mathbf{0}=\mathbf{v}$
4. $\forall\mathbf{v}\ \exists(-\mathbf{v}):\ \mathbf{v}+(-\mathbf{v})=\mathbf{0}$
5. $1\cdot\mathbf{v}=\mathbf{v}$
6. $a(b\mathbf{v})=(ab)\mathbf{v}$
7. $a(\mathbf{u}+\mathbf{v})=a\mathbf{u}+a\mathbf{v}$
8. $(a+b)\mathbf{v}=a\mathbf{v}+b\mathbf{v}$

**Consequences**: $\mathbf{0}$ is unique; $0\cdot\mathbf{v}=\mathbf{0}$; $(-1)\mathbf{v}=-\mathbf{v}$; $a\mathbf{0}=\mathbf{0}$.

**Common spaces**: $\mathbb{R}^n$, $\mathbb{C}^n$, $\mathbb{R}^{m\times n}$, $P_d$, $C[a,b]$, $\ell^2$ (square-summable sequences), $L^2$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

A vector space has no "parameters" but has two defining numbers: its **field** and its **dimension** $\dim V$ (the number of vectors in any basis). $\dim\mathbb{R}^n=n$, $\dim\mathbb{R}^{m\times n}=mn$, $\dim P_d=d+1$. Function spaces are typically infinite-dimensional.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(1)

def closed_under_ops(sampler, member, trials=1000):
    # empirically test closure under addition and scalar multiplication
    for _ in range(trials):
        u, v = sampler(), sampler()
        c = rng.normal()
        if not (member(u + v) and member(c * u)):
            return False
    return True

# R^3 is a vector space: everything stays in R^3 (always true)
# 1) plane through origin: x + y + z = 0   -> subspace (vector space)
def plane0():
    a = rng.normal(size=2); return np.array([a[0], a[1], -a[0] - a[1]])
print("plane x+y+z=0 closed:", closed_under_ops(plane0, lambda v: abs(v.sum()) < 1e-9))

# 2) plane NOT through origin: x + y + z = 1 -> NOT a vector space
def plane1():
    a = rng.normal(size=2); return np.array([a[0], a[1], 1 - a[0] - a[1]])
print("plane x+y+z=1 closed:", closed_under_ops(plane1, lambda v: abs(v.sum() - 1) < 1e-9))

# 3) first quadrant -> NOT a vector space
print("first quadrant closed:",
      closed_under_ops(lambda: rng.uniform(0, 1, 2), lambda v: np.all(v >= 0)))

# 4) polynomials as vectors: coefficients (a, b, c) <-> a + b x + c x^2
p = np.array([1.0, 2.0, 3.0]); q = np.array([0.0, -1.0, 4.0])
x = 2.0
ev = lambda c: c[0] + c[1] * x + c[2] * x**2
print("p(2)+q(2) == (p+q)(2):", np.isclose(ev(p) + ev(q), ev(p + q)))

# 5) matrices are vectors: dim R^{2x3} = 6
basis = [np.eye(6)[i].reshape(2, 3) for i in range(6)]
M = rng.normal(size=(2, 3))
coords = M.flatten()
print("reconstruct M from 6 coordinates:", np.allclose(sum(c * B for c, B in zip(coords, basis)), M))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting that the **zero vector must be in the set**; a quick test for non-membership.
- Checking only addition closure and forgetting scalar multiplication (the first quadrant fails only the second).
- Believing a set of "vector-looking" objects is a vector space (probability vectors, unit vectors, positive definite matrices are *not*).
- Mixing fields: a vector space over $\mathbb{C}$ is not the same structure as over $\mathbb{R}$ (e.g. $\mathbb{C}$ has dimension 1 over itself, 2 over $\mathbb{R}$).
- Confusing "vector" (any element of $V$) with "column of numbers" (only after choosing a basis).

## 9. Edge cases

- The **trivial space** $\{\mathbf{0}\}$ is a vector space of dimension 0.
- Over a finite field like $\mathbb{F}_2$ a vector space has finitely many vectors ($2^n$).
- Infinite-dimensional spaces need extra structure (norm, completeness) to do analysis.
- The same set can be a vector space under unusual operations (e.g. positive reals with $x\oplus y=xy$, $c\odot x=x^c$).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/01 - Scalars|Scalars]] — the scalar field is part of the definition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/02 - Vectors|Vectors]] — $\mathbb{R}^n$ is the main example
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/05 - Subspaces|Subspaces]] — subspaces are vector spaces inside vector spaces
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/09 - Basis and Dimension|Basis and Dimension]] — basis and dimension describe the size of a space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]] — linear transformations are the maps between vector spaces
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/84 - Tensors|Tensors]] — tensors live in tensor-product spaces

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/03 - Vector Operations|Vector Operations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/05 - Subspaces|Subspaces]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
