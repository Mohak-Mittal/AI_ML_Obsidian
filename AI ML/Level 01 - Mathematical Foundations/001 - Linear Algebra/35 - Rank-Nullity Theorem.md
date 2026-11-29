---
title: "Rank-Nullity Theorem"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Rank-Nullity Theorem

## 1. What is it?

The **Rank-Nullity Theorem** states that for a linear map $T:V\to W$ with $V$ finite-dimensional, $\dim V=\operatorname{rank}(T)+\operatorname{nullity}(T)$. For a matrix $A\in\mathbb{R}^{m\times n}$: $n=\operatorname{rank}A+\dim\mathcal{N}(A)$.

Intuition: the input dimensions are split into two groups: those that survive (map to independent outputs) and those that are crushed to zero. Nothing is lost or created in the bookkeeping.

## 2. Why does it exist?

It is the dimension-counting backbone of linear algebra: it tells you how many free variables a system has, whether a map is injective/surjective, whether square systems are invertible, and how many independent constraints exist. It also explains why wide matrices cannot be injective.

## 3. When should I use it?

- Counting solutions: free variables $=n-\operatorname{rank}$.
- Showing injective $\iff$ nullity 0; surjective $\iff$ rank $=m$.
- Deriving the fundamental theorem relating the four subspaces.
- Understanding bottleneck layers: a layer from $\mathbb{R}^{1000}$ to $\mathbb{R}^{10}$ must have nullity $\ge990$.

## 4. How does it work?

**Proof sketch**: pick a basis $\mathbf{k}_1..\mathbf{k}_p$ of the null space and extend it to a basis of $V$ by $\mathbf{v}_1..\mathbf{v}_r$. Then $A\mathbf{v}_1,\dots,A\mathbf{v}_r$ is a basis of the image: they span it (null-space vectors map to $\mathbf{0}$) and are independent (a dependence would give a combination in the null space). So $r=\operatorname{rank}$ and $\dim V=p+r$.

**Example**: $A\in\mathbb{R}^{3\times5}$ with rank 3: nullity $=5-3=2$ (a two-parameter family of solutions to every consistent system).

## 5. Syntax, rules and mathematics

- $\dim V=\operatorname{rank}T+\operatorname{nullity}T$.
- Matrix form: $n=r+(n-r)$ and for the transpose $m=r+(m-r)$.
- Injective $\iff\operatorname{nullity}=0\iff r=n$.
- Surjective $\iff r=m$.
- Bijective (square) $\iff r=n=m$.
- Corollary: $\operatorname{rank}A=\operatorname{rank}A^\top$.
- Consistency + uniqueness: solutions of $A\mathbf{x}=\mathbf{b}$ (if any) form an affine space of dimension $n-r$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Inputs: the matrix $A$. Outputs: `rank` from `matrix_rank`, `nullity = n - rank`, null space basis from `null_space`. No free parameters, but numerical rank uses a tolerance.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import null_space

def report(A):
    m, n = A.shape
    r = np.linalg.matrix_rank(A)
    nl = null_space(A).shape[1]
    kind = []
    if nl == 0: kind.append("injective")
    if r == m: kind.append("surjective")
    print(f"shape {A.shape}: rank={r}, nullity={nl}, rank+nullity={r + nl} (n={n}) ->", kind or ["neither"])

rng = np.random.default_rng(0)
report(rng.normal(size=(5, 3)))                              # tall full column rank: injective
report(rng.normal(size=(3, 5)))                              # wide full row rank: surjective
report(rng.normal(size=(4, 4)))                              # square invertible: bijective
report(np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]))         # rank 1: neither
report(rng.normal(size=(4, 2)) @ rng.normal(size=(2, 6)))   # rank 2 factorization

# bottleneck layer
W = rng.normal(size=(10, 1000))
print("bottleneck nullity:", 1000 - np.linalg.matrix_rank(W))

# solutions to a consistent system form an affine space of dimension n - r
A = rng.normal(size=(3, 5)); b = rng.normal(size=3)
xp = np.linalg.lstsq(A, b, rcond=None)[0]
N = null_space(A)
x = xp + N @ rng.normal(size=N.shape[1])
print("solution family dimension:", N.shape[1], "| residual:", np.linalg.norm(A @ x - b).round(10))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Applying it to the wrong dimension (it counts **input** dimension $n$ for $A\in\mathbb{R}^{m\times n}$).
- Thinking rank + nullity $=m$.
- Forgetting that nullity $\ge n-m$ for wide matrices.
- Assuming rank-nullity applies to non-linear maps.
- Confusing rank of $A$ and of $A^\top$ in nullity formulas.

## 9. Edge cases

- Infinite-dimensional spaces: rank-nullity holds only for finite-dimensional domains (otherwise injective maps can fail to be surjective).
- Zero map: rank 0, nullity $n$.
- Identity: rank $n$, nullity 0.
- Over finite fields, counting subspaces uses $q^{\text{dim}}$.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — rank is one of the two numbers in the theorem
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]] — nullity is the other
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — the four subspaces split $\mathbb{R}^n$ and $\mathbb{R}^m$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — free variables $=n-r$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]] — linear transformations are injective/surjective
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/09 - Basis and Dimension|Basis and Dimension]] — dimension of a space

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
