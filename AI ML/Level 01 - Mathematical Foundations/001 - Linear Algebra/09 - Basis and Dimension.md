---
title: "Basis and Dimension"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Basis and Dimension

## 1. What is it?

A **basis** of a vector space $V$ is a set of vectors that is both **linearly independent** and **spans** $V$. Every vector in $V$ can then be written as a linear combination of basis vectors in **exactly one** way. The number of vectors in a basis is the **dimension** $\dim V$, and it is the same for every basis.

Intuition: a basis is a coordinate system. It is the smallest set of "directions" you need to describe every point, with no wasted (redundant) direction. Dimension is the number of independent degrees of freedom.

## 2. Why does it exist?

Bases let us turn abstract vectors into numbers (coordinates) and abstract maps into matrices. Dimension counts parameters and degrees of freedom: a model with $d$ independent weights lives in a $d$-dimensional space. Choosing a good basis (orthonormal, eigenvectors, principal components, Fourier) makes problems simple; much of numerical linear algebra and ML is "find a better basis".

## 3. When should I use it?

- Defining coordinates for vectors and matrices for linear maps.
- Reducing dimension: keep only the most informative basis directions (PCA).
- Counting free parameters (e.g. symmetric $n\times n$ matrices have $n(n+1)/2$).
- Changing to a basis where an operator is diagonal (eigenbasis) or an orthonormal basis for stability.

## 4. How does it work?

**Standard basis** of $\mathbb{R}^n$: $\mathbf{e}_1,\dots,\mathbf{e}_n$. Other bases exist, e.g. $\{(1,1),(1,-1)\}$ for $\mathbb{R}^2$.

**Finding a basis**
- *From a spanning set*: row-reduce the matrix with the vectors as columns; the pivot columns form a basis of the span.
- *Of the null space*: solve $A\mathbf{x}=\mathbf{0}$, one basis vector per free variable.
- *Extend an independent set* to a basis by adding vectors not in the current span.

**Example**: $\dim\mathbb{R}^{2\times3}=6$; $\dim P_3=4$ (basis $1,x,x^2,x^3$); symmetric $3\times3$ matrices: dimension 6; solution space of $x+2y-z=0$: dimension 2.

## 5. Syntax, rules and mathematics

- Any independent set with $n$ vectors in an $n$-dimensional space is a basis; any spanning set with $n$ vectors is a basis.
- More than $n$ vectors $\Rightarrow$ dependent; fewer than $n$ $\Rightarrow$ cannot span.
- Unique representation: $\mathbf{v}=\sum_ic_i\mathbf{b}_i$, with coordinates $[\mathbf{v}]_B=(c_1,\dots,c_n)^\top$.
- $\dim(U+W)=\dim U+\dim W-\dim(U\cap W)$.
- $\dim\mathbb{R}^{m\times n}=mn$; $\dim\operatorname{Sym}_n=\tfrac{n(n+1)}2$; $\dim\operatorname{Skew}_n=\tfrac{n(n-1)}2$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `np.linalg.matrix_rank` gives the dimension of a span.
- `scipy.linalg.orth`, `scipy.linalg.null_space` return orthonormal bases as columns.
- `sympy.Matrix.columnspace()`, `.nullspace()`, `.rowspace()` return exact bases.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.linalg import orth, null_space

# coordinates in a non-standard basis: solve B c = v
B = np.array([[1.0, 1.0], [1.0, -1.0]])      # columns are basis vectors
v = np.array([3.0, 1.0])
c = np.linalg.solve(B, v)
print("coordinates:", c, "-> back:", B @ c)

# basis from a spanning set (pivot columns)
M = sp.Matrix([[1, 2, 3, 1], [2, 4, 6, 3], [1, 1, 1, 0]])
print("column space basis:", [list(col) for col in M.columnspace()])
print("null space basis  :", [list(col) for col in M.nullspace()])
print("rank + nullity    :", M.rank(), "+", len(M.nullspace()), "=", M.shape[1])

# basis of symmetric 3x3 matrices has dimension 6
basis = []
for i in range(3):
    for j in range(i, 3):
        E = np.zeros((3, 3)); E[i, j] = E[j, i] = 1; basis.append(E)
print("dim Sym_3 =", len(basis))

# polynomial basis: fit coefficients in basis {1, x, x^2}
xs = np.linspace(-1, 1, 5); ys = 1 + 2 * xs - 3 * xs**2
Vand = np.vander(xs, 3, increasing=True)
print("poly coords:", np.linalg.lstsq(Vand, ys, rcond=None)[0].round(6))

# orthonormal basis of a subspace
A = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [1.0, 0.0]])
Q = orth(A)
print("dim:", Q.shape[1], "| orthonormal:", np.allclose(Q.T @ Q, np.eye(Q.shape[1])))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Thinking the basis of a space is unique; only its **size** is unique.
- Taking $n$ vectors in $\mathbb{R}^n$ as a basis without checking independence.
- Confusing a vector with its coordinates; coordinates depend on the chosen basis.
- Using the **original** columns of the echelon form as the column-space basis (use the pivot columns of the *original* matrix).
- Forgetting that an ordered basis matters for coordinates.

## 9. Edge cases

- $\dim\{\mathbf{0}\}=0$ with the empty set as basis.
- Infinite-dimensional spaces (functions) need Hamel vs Schauder bases; every vector space has a Hamel basis only via the axiom of choice.
- Over $\mathbb{C}$, $\dim\mathbb{C}^n=n$ but over $\mathbb{R}$ it is $2n$.
- Numerically, rank/dimension depends on a tolerance.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/07 - Span|Span]] — spanning is half of the basis definition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/08 - Linear Independence|Linear Independence]] — independence is the other half
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]] — coordinates and changing bases
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — rank = dimension of column space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/35 - Rank-Nullity Theorem|Rank-Nullity Theorem]] — rank-nullity connects dimensions
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/52 - Orthonormal Basis|Orthonormal Basis]] — orthonormal bases are the nicest bases
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigenbases diagonalize matrices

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/08 - Linear Independence|Linear Independence]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
