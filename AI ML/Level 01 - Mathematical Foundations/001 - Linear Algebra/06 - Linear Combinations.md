---
title: "Linear Combinations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Linear Combinations

## 1. What is it?

A **linear combination** of vectors $\mathbf{v}_1,\dots,\mathbf{v}_k$ is any vector of the form $c_1\mathbf{v}_1+\dots+c_k\mathbf{v}_k$ with scalar coefficients $c_i$. It is the only way linear algebra builds new vectors from old ones: scale, then add.

Intuition: given a few "ingredient" arrows, a linear combination is every point you can reach by walking some distance along each ingredient. With two non-parallel vectors in $\mathbb{R}^2$ you can reach every point of the plane; with two parallel vectors you are stuck on one line.

## 2. Why does it exist?

Almost every object in ML is a linear combination: a linear model output $\hat y=\sum_jw_jx_j$ (combination of features), a matrix-vector product $A\mathbf{x}$ (combination of the columns of $A$ with coefficients $x_j$), a neuron's pre-activation, an embedding mixture, an attention output (weighted average of value vectors). Asking "is $\mathbf{b}$ a linear combination of these columns?" is exactly asking whether $A\mathbf{x}=\mathbf{b}$ has a solution.

## 3. When should I use it?

- Expressing a vector in terms of a basis (coordinates are the coefficients).
- Solving $A\mathbf{x}=\mathbf{b}$: find coefficients that combine the columns into $\mathbf{b}$.
- Weighted averages (convex combinations): coefficients are $\ge0$ and sum to 1, e.g. softmax attention weights.
- Mixing models/embeddings: $\alpha\mathbf{u}+(1-\alpha)\mathbf{v}$ (interpolation).

## 4. How does it work?

**Example**: is $\mathbf{b}=(5,7)$ a combination of $\mathbf{v}_1=(1,1)$ and $\mathbf{v}_2=(1,-1)$? Solve $c_1+c_2=5$, $c_1-c_2=7$: adding gives $c_1=6$, so $c_2=-1$. Yes: $\mathbf{b}=6\mathbf{v}_1-\mathbf{v}_2$.

**Matrix view**: put the $\mathbf{v}_j$ as columns of $V$; then $\sum c_j\mathbf{v}_j=V\mathbf{c}$. So "is $\mathbf{b}$ a linear combination?" $\iff$ "is $V\mathbf{c}=\mathbf{b}$ solvable?".

**Special types**: *conic* ($c_i\ge0$), *affine* ($\sum c_i=1$), *convex* ($c_i\ge0$ and $\sum c_i=1$). Convex combinations of points fill their convex hull.

## 5. Syntax, rules and mathematics

- Definition: $\mathbf{w}=\sum_{i=1}^kc_i\mathbf{v}_i=V\mathbf{c}$ with $V=[\mathbf{v}_1\cdots\mathbf{v}_k]$.
- The zero vector is always a combination (all $c_i=0$, the *trivial* combination).
- The set of all linear combinations is the **span** (a subspace).
- Linear functions preserve combinations: $T(\sum c_i\mathbf{v}_i)=\sum c_iT(\mathbf{v}_i)$.
- Solvability: $V\mathbf{c}=\mathbf{b}$ has a solution iff $\operatorname{rank}[V]=\operatorname{rank}[V\,|\,\mathbf{b}]$.

**NumPy**: `V @ c`, or `np.linalg.solve(V, b)` for square invertible $V$, `np.linalg.lstsq(V, b)` otherwise.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `np.linalg.solve(A, b)`: exact coefficients for square invertible `A`.
- `np.linalg.lstsq(A, b, rcond=None)` returns `(coeffs, residuals, rank, singular_values)`; if $\mathbf{b}$ is not in the span, `coeffs` is the best approximation and residual is nonzero.
- Coefficients are a vector with one entry per column.

## 7. My practical examples

```python
import numpy as np

v1, v2 = np.array([1.0, 1.0]), np.array([1.0, -1.0])
V = np.column_stack([v1, v2])
b = np.array([5.0, 7.0])

c = np.linalg.solve(V, b)
print("coefficients:", c, "| check:", c[0] * v1 + c[1] * v2)

# vector NOT in the span (parallel columns): best approximation only
W = np.column_stack([[1.0, 2.0], [2.0, 4.0]])
b2 = np.array([1.0, 0.0])
coef, res, rank, sv = np.linalg.lstsq(W, b2, rcond=None)
print("rank:", rank, "| best combo:", W @ coef, "| residual norm:", np.linalg.norm(W @ coef - b2))

# solvable iff rank(A) == rank([A|b])
def in_span(A, b):
    return np.linalg.matrix_rank(A) == np.linalg.matrix_rank(np.column_stack([A, b]))
print(in_span(V, b), in_span(W, b2))

# convex combination = interpolation between embeddings
u, w = np.array([0.0, 1.0, 2.0]), np.array([4.0, 3.0, 2.0])
for a in [0, 0.25, 0.5, 1]:
    print(a, a * u + (1 - a) * w)

# attention-style weighted average: softmax weights are a convex combination
scores = np.array([2.0, 0.5, -1.0])
alpha = np.exp(scores) / np.exp(scores).sum()
Vals = np.array([[1.0, 0], [0, 1.0], [1.0, 1.0]])
print("weights:", alpha.round(3), "sum:", alpha.sum(), "output:", alpha @ Vals)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mixing up "which vectors" (columns of $A$) and "which coefficients" (entries of $\mathbf{x}$).
- Assuming coefficients are unique; they are unique only if the vectors are linearly independent.
- Forgetting that the zero vector is always a combination.
- Using `solve` on a non-square or singular matrix.
- Calling any weighted sum a convex combination (needs non-negative weights summing to 1).

## 9. Edge cases

- Empty set of vectors: the only combination is $\mathbf{0}$ (span $=\{\mathbf{0}\}$).
- Redundant vectors give infinitely many representations of the same vector.
- If $\mathbf{b}$ is only *approximately* in the span (noise), use least squares.
- Combinations with huge cancelling coefficients are numerically unstable (nearly dependent vectors).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/07 - Span|Span]] — all linear combinations form the span
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/08 - Linear Independence|Linear Independence]] — independence decides uniqueness of coefficients
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/14 - Matrix-Vector Product Interpretations|Matrix-Vector Product Interpretations]] — $A\mathbf{x}$ is a combination of columns
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — solving systems = finding combinations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]] — least squares when no exact combination exists
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]] — coordinates are coefficients in a basis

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/05 - Subspaces|Subspaces]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/07 - Span|Span]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
