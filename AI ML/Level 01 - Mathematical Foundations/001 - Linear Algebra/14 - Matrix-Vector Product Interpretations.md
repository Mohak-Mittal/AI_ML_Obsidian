---
title: "Matrix-Vector Product Interpretations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Matrix-Vector Product Interpretations

## 1. What is it?

The **matrix-vector product** $A\mathbf{x}$ can be read in several equivalent ways. Knowing all of them lets you move between algebra, geometry and code with ease. For $A\in\mathbb{R}^{m\times n}$ and $\mathbf{x}\in\mathbb{R}^n$:

1. **Row view**: each output entry is a dot product, $(A\mathbf{x})_i=\mathbf{r}_i^\top\mathbf{x}$.
2. **Column view**: $A\mathbf{x}=x_1\mathbf{a}_1+\dots+x_n\mathbf{a}_n$, a linear combination of the columns.
3. **Linear map view**: $\mathbf{x}\mapsto A\mathbf{x}$ transforms space.
4. **Equation view**: $A\mathbf{x}=\mathbf{b}$ asks for coefficients that build $\mathbf{b}$.
5. **Data view**: $X\mathbf{w}$ gives predictions for every sample.

## 2. Why does it exist?

Different problems are easiest in different views. The row view explains linear classifiers (each row of $W$ is a template matched by dot product). The column view explains the column space, rank and solvability. The map view explains geometry (eigenvectors, SVD). Fluency with all views is what turns formulas into understanding.

## 3. When should I use it?

- Row view: linear regression predictions, each neuron as a template matcher, scoring classes.
- Column view: feature importance as coefficients on feature columns; solvability of $A\mathbf{x}=\mathbf{b}$.
- Map view: rotation, shear, projection, eigen-analysis.
- Also the view of $A^\top\mathbf{y}$: combination of the *rows* of $A$.

## 4. How does it work?

Take $A=\begin{pmatrix}1&2\\3&4\\5&6\end{pmatrix}$, $\mathbf{x}=(10,1)$.

- Row view: $(1\cdot10+2\cdot1,\ 3\cdot10+4\cdot1,\ 5\cdot10+6\cdot1)=(12,34,56)$.
- Column view: $10(1,3,5)+1(2,4,6)=(12,34,56)$. The output lies in the plane spanned by the two columns, so **the output can never leave the column space**.
- Map view: a map from $\mathbb{R}^2$ into $\mathbb{R}^3$; the image is a 2-D plane in 3-D.

Left-multiplication: $\mathbf{y}^\top A$ is a combination of rows of $A$ with coefficients $y_i$.

## 5. Syntax, rules and mathematics

- $(A\mathbf{x})_i=\sum_ja_{ij}x_j$.
- $A\mathbf{x}=\sum_jx_j\mathbf{a}_j$, so $\mathbf{b}\in\mathcal{C}(A)$ iff solvable.
- $A\mathbf{e}_j=\mathbf{a}_j$.
- $\mathbf{y}^\top(A\mathbf{x})=(A^\top\mathbf{y})^\top\mathbf{x}$ (adjoint identity).
- $X\mathbf{w}$ with $X\in\mathbb{R}^{N\times d}$: predictions, $N$ outputs.
- Cost $O(mn)$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`A @ x` with `x` shape `(n,)` returns shape `(m,)`; with `x` shape `(n,1)` returns `(m,1)`. `np.einsum('ij,j->i', A, x)` shows indices explicitly. `A.T @ y` computes the transpose action.

## 7. My practical examples

```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
x = np.array([10.0, 1.0])

row_view = np.array([A[i] @ x for i in range(3)])
col_view = x[0] * A[:, 0] + x[1] * A[:, 1]
print("A@x:", A @ x, "| row:", row_view, "| col:", col_view)
print("einsum:", np.einsum('ij,j->i', A, x))

# output is always in the column space
b = np.array([1.0, 0.0, 0.0])
rank_A = np.linalg.matrix_rank(A)
rank_Ab = np.linalg.matrix_rank(np.column_stack([A, b]))
print("b in column space?", rank_A == rank_Ab)

# y^T A is a combination of rows
y = np.array([1.0, 0.0, -1.0])
print("y^T A:", y @ A, "| rows combo:", y[0] * A[0] + y[2] * A[2])

# adjoint identity
z = np.array([2.0, 1.0, 0.5])
print("<z, Ax> = <A^T z, x>:", np.isclose(z @ (A @ x), (A.T @ z) @ x))

# linear classifier: rows are class templates
W = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
sample = np.array([0.9, 0.2])
scores = W @ sample
print("scores:", scores, "-> predicted class", scores.argmax())

# geometry: where do the basis vectors go?
M = np.array([[1.0, 1.0], [0.0, 1.0]])    # shear
print("e1 ->", M @ np.array([1, 0]), "e2 ->", M @ np.array([0, 1]))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mixing up which view applies; e.g. thinking $A\mathbf{x}$ combines rows (that's $\mathbf{x}^\top A$).
- Forgetting the dimension rule: $A\mathbf{x}$ needs $\mathbf{x}\in\mathbb{R}^n$ and gives $\mathbb{R}^m$.
- Assuming the output can be anything; it must lie in $\mathcal{C}(A)$.
- Confusing `x @ A` and `A @ x` in code; they use different axes.
- Reading shapes backwards in $X\mathbf{w}$ vs $W\mathbf{x}$ (row-major data vs column-major math).

## 9. Edge cases

- Wide matrices ($m<n$) collapse dimensions: many inputs map to the same output.
- Tall matrices ($m>n$) cannot reach all of $\mathbb{R}^m$.
- Zero column: that input coordinate has no effect.
- Duplicate columns: ambiguity in $\mathbf{x}$ (non-unique coefficients).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/06 - Linear Combinations|Linear Combinations]] — column view is a linear combination
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/11 - Matrices|Matrices]] — matrix as a linear map
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — column space contains every output
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]] — null space contains inputs that vanish
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — solving $A\mathbf{x}=\mathbf{b}$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]] — linear transformations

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/15 - Transpose|Transpose]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
