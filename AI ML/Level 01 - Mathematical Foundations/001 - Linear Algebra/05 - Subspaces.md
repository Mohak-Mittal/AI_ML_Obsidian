---
title: "Subspaces"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Subspaces

## 1. What is it?

A **subspace** $W$ of a vector space $V$ is a subset that is itself a vector space under the same operations. Geometrically, in $\mathbb{R}^3$ the subspaces are: the origin $\{\mathbf{0}\}$, any line through the origin, any plane through the origin, and all of $\mathbb{R}^3$. They are the "flat things that pass through the origin".

Intuition: a subspace is a set you can never escape by adding or scaling its members. It is "a smaller vector space sitting inside a bigger one".

## 2. Why does it exist?

Most of linear algebra consists of finding and describing subspaces: the **column space** (what outputs are reachable), the **null space** (what inputs are crushed to zero), the **span** of features, the **principal subspace** found by PCA. Solving $A\mathbf{x}=\mathbf{b}$, understanding rank, and low-rank approximation are all statements about subspaces. The manifold hypothesis in ML says data lie near a low-dimensional subspace (or curved analog) of a huge ambient space.

## 3. When should I use it?

- Describing the set of all solutions to a homogeneous system.
- Dimensionality reduction (PCA keeps the top-$k$ principal subspace).
- Understanding what a linear model can and cannot represent (its function space is a subspace).
- Understanding the effect of a matrix: its column space is the output subspace, its null space is the information it destroys.

## 4. How does it work?

**Subspace test**: a nonempty subset $W\subseteq V$ is a subspace iff
1. $\mathbf{0}\in W$ (or just nonempty),
2. $\mathbf{u,v}\in W\Rightarrow\mathbf{u}+\mathbf{v}\in W$,
3. $c\in\mathbb{F},\mathbf{u}\in W\Rightarrow c\mathbf{u}\in W$.

Equivalent single condition: $a\mathbf{u}+b\mathbf{v}\in W$ for all scalars $a,b$.

**Worked example**: $W=\{(x,y,z):x+2y-z=0\}$. If $\mathbf{u},\mathbf{v}\in W$ then $(u_1+v_1)+2(u_2+v_2)-(u_3+v_3)=0+0=0$, and scaling keeps 0, so $W$ is a subspace; it is a plane with normal $(1,2,-1)$, dimension 2.

**Ways subspaces arise**: span of vectors; null space of a matrix; column/row space; intersection of subspaces (always a subspace); sum $U+W$ (a subspace); but the **union** $U\cup W$ is usually *not* a subspace.

## 5. Syntax, rules and mathematics

**Dimension facts**: $\dim W\le\dim V$; $W=V$ iff $\dim W=\dim V$ (finite-dimensional).

**Operations**
- Intersection: $U\cap W$ is a subspace.
- Sum: $U+W=\{\mathbf{u}+\mathbf{w}\}$.
- Dimension formula: $\dim(U+W)=\dim U+\dim W-\dim(U\cap W)$.
- Direct sum $U\oplus W$ when $U\cap W=\{\mathbf{0}\}$; every vector then has a unique decomposition.
- Orthogonal complement: $W^\perp=\{\mathbf{v}:\mathbf{v}\cdot\mathbf{w}=0\ \forall\mathbf{w}\in W\}$, and $\dim W+\dim W^\perp=n$.

**NumPy / SciPy**: `scipy.linalg.null_space(A)`, `scipy.linalg.orth(A)`, `np.linalg.matrix_rank(A)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `scipy.linalg.null_space(A, rcond=None)`: returns an orthonormal basis (columns) of the null space; `rcond` sets the tolerance deciding which singular values count as zero.
- `scipy.linalg.orth(A)`: orthonormal basis of the column space.
- `np.linalg.matrix_rank(A, tol=None)`: dimension of the column space.
- Outputs are matrices whose **columns** span the subspace.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import null_space, orth

# subspace W = {x + 2y - z = 0} = null space of A = [1 2 -1]
A = np.array([[1.0, 2.0, -1.0]])
N = null_space(A)
print("basis of W (columns):\n", N, "\ndim W:", N.shape[1])

# any combination of basis vectors satisfies the equation
c = np.array([0.7, -1.3])
v = N @ c
print("A v =", A @ v)

# intersection of two planes through origin -> a line (dim 1)
B = np.array([[1.0, 2.0, -1.0], [1.0, 0.0, 1.0]])
print("dim of intersection:", null_space(B).shape[1])

# dimension formula: dim(U+W) = dim U + dim W - dim(U ∩ W)
U = orth(np.array([[1, 0, 0], [0, 1, 0]]).T)         # xy-plane
W = orth(np.array([[0, 1, 0], [0, 0, 1]]).T)         # yz-plane
dim_sum = np.linalg.matrix_rank(np.hstack([U, W]))
dim_int = U.shape[1] + W.shape[1] - dim_sum
print("dim(U+W) =", dim_sum, " dim(U∩W) =", dim_int)

# the union of two subspaces is not closed under addition
u = np.array([1.0, 0, 0]); w = np.array([0, 0, 1.0])
print("u+w in xy-plane?", abs((u + w)[2]) < 1e-12, "| in yz-plane?", abs((u + w)[0]) < 1e-12)

# orthogonal complement: dim W + dim W-perp = n
print("dim W + dim W_perp =", N.shape[1] + null_space(N.T).shape[1])
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Believing any plane or line is a subspace; it must pass through the origin.
- Believing the union of two subspaces is a subspace (it is only if one contains the other).
- Checking closure on a few examples instead of proving it for all elements.
- Confusing a subspace (contains $\mathbf{0}$) with an **affine subspace** (a shifted subspace, like the solution set of $A\mathbf{x}=\mathbf{b}$, $\mathbf{b}\neq\mathbf{0}$).
- Forgetting that the null space lives in the **input** space while the column space lives in the **output** space.

## 9. Edge cases

- $\{\mathbf{0}\}$ and $V$ itself are always subspaces (the trivial ones).
- A subspace of $\mathbb{R}^n$ can have any dimension from $0$ to $n$.
- Numerically, a "subspace" found by `null_space` depends on a tolerance; near-singular matrices give ambiguous dimension.
- Infinite-dimensional spaces: a subspace may be dense or not closed (needs analysis).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/04 - Vector Spaces|Vector Spaces]] — subspaces are vector spaces inside a bigger vector space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/07 - Span|Span]] — span of any set of vectors is a subspace
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — column and row spaces are subspaces of a matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]] — null space is a subspace of the input space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/51 - Orthogonality|Orthogonality]] — orthogonal complements are subspaces
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]] — low-rank approximation = best subspace fit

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/04 - Vector Spaces|Vector Spaces]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/06 - Linear Combinations|Linear Combinations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
