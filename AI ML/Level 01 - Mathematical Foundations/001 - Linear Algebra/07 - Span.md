---
title: "Span"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Span

## 1. What is it?

The **span** of vectors $\mathbf{v}_1,\dots,\mathbf{v}_k$, written $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_k\}$, is the set of **all** their linear combinations. It is always a subspace, and it is the smallest subspace containing the given vectors.

Intuition: the span is "everything you can reach" with the given ingredients. One nonzero vector spans a line through the origin; two independent vectors span a plane; three independent vectors in $\mathbb{R}^3$ span all of $\mathbb{R}^3$.

## 2. Why does it exist?

Span answers the central question "what can this set of vectors represent?" The column space of a matrix is the span of its columns (the set of reachable outputs). The model class of a linear regression is the span of its feature columns. A set of vectors **spans** a space if it can build everything in it, a requirement for being a basis.

## 3. When should I use it?

- Deciding whether a system $A\mathbf{x}=\mathbf{b}$ has a solution ($\mathbf{b}\in$ span of columns).
- Checking whether a feature set is expressive enough.
- Describing a subspace compactly by generators.
- Defining basis (a spanning set that is also independent) and dimension.

## 4. How does it work?

**Procedure to test $\mathbf{b}\in\operatorname{span}(S)$**: stack vectors of $S$ as columns of $A$, then check $\operatorname{rank}(A)=\operatorname{rank}([A|\mathbf{b}])$, or row-reduce and see if the system is consistent.

**To find the dimension of the span**: it equals the rank of the matrix of generators. Extra dependent vectors do not enlarge the span.

**Example**: $S=\{(1,0,0),(0,1,0),(1,1,0)\}$. Third vector equals the sum of the first two, so span $=$ the $xy$-plane (dimension 2), not $\mathbb{R}^3$.

## 5. Syntax, rules and mathematics

- $\operatorname{span}(S)=\{\sum c_i\mathbf{v}_i:c_i\in\mathbb{F}\}$; $\operatorname{span}(\emptyset)=\{\mathbf{0}\}$.
- It is a subspace, and $S\subseteq\operatorname{span}(S)$.
- If $W$ is a subspace containing $S$, then $\operatorname{span}(S)\subseteq W$.
- $\dim\operatorname{span}\{\mathbf{v}_1..\mathbf{v}_k\}=\operatorname{rank}[\mathbf{v}_1\cdots\mathbf{v}_k]\le\min(k,n)$.
- $\operatorname{span}(S)=\mathbb{R}^n\iff\operatorname{rank}=n$.
- Adding $\mathbf{v}$ to $S$ enlarges the span iff $\mathbf{v}\notin\operatorname{span}(S)$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `np.linalg.matrix_rank(A, tol=None)`: dimension of the span of the columns.
- `scipy.linalg.orth(A, rcond=None)`: orthonormal basis for the span (via SVD).
- Output of `orth` has `rank` columns, not necessarily `k` columns.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import orth

S = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]]).T.astype(float)   # columns are the vectors
print("dim of span:", np.linalg.matrix_rank(S))
print("orthonormal basis of span:\n", orth(S).round(3))

def in_span(S, b, tol=1e-10):
    r1 = np.linalg.matrix_rank(S, tol=tol)
    r2 = np.linalg.matrix_rank(np.column_stack([S, b]), tol=tol)
    return r1 == r2

print("(2,3,0) in span?", in_span(S, np.array([2.0, 3, 0])))
print("(0,0,1) in span?", in_span(S, np.array([0.0, 0, 1])))

# does a set span R^3?
T = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]]).T.astype(float)
print("spans R^3:", np.linalg.matrix_rank(T) == 3)

# random vectors almost surely span the full space when k >= n
rng = np.random.default_rng(0)
R = rng.normal(size=(5, 5))
print("5 random vectors in R^5 -> rank", np.linalg.matrix_rank(R))

# adding a dependent vector never grows the span
R2 = np.column_stack([R[:, :3], R[:, 0] + 2 * R[:, 1]])
print("rank(3 vectors) =", np.linalg.matrix_rank(R[:, :3]), "| with dependent 4th =", np.linalg.matrix_rank(R2))

# model class of linear regression = span of feature columns; prediction is the projection
X = rng.normal(size=(6, 2)); y = rng.normal(size=6)
yhat = X @ np.linalg.lstsq(X, y, rcond=None)[0]
print("residual orthogonal to span:", np.allclose(X.T @ (y - yhat), 0))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Thinking "more vectors means bigger span"; dependent vectors add nothing.
- Confusing the span (a set of vectors) with the set $S$ itself.
- Believing $k$ vectors in $\mathbb{R}^n$ always span $\mathbb{R}^n$; need $k\ge n$ **and** rank $n$.
- Using exact rank tests on noisy data without a tolerance.
- Mixing up span of columns vs span of rows (they have equal dimension but are different subspaces).

## 9. Edge cases

- Span of the zero vector alone is $\{\mathbf{0}\}$.
- Span of infinitely many vectors still only allows **finite** combinations (algebraic span).
- Floating-point rank is tolerance-dependent: nearly parallel vectors may be counted as independent.
- A subspace can have many different spanning sets of different sizes.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/06 - Linear Combinations|Linear Combinations]] — the span consists of all linear combinations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/05 - Subspaces|Subspaces]] — every span is a subspace
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/08 - Linear Independence|Linear Independence]] — independent spanning set = basis
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/09 - Basis and Dimension|Basis and Dimension]] — basis and dimension
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — column space is the span of the columns
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — rank is the dimension of the span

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/06 - Linear Combinations|Linear Combinations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/08 - Linear Independence|Linear Independence]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
