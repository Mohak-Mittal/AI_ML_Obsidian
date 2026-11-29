---
title: "Matrices"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Matrices

## 1. What is it?

A **matrix** is a rectangular array of scalars arranged in $m$ rows and $n$ columns, written $A\in\mathbb{R}^{m\times n}$ with entries $a_{ij}$ (row $i$, column $j$). It has two equally important meanings:

1. **Data table**: rows are samples, columns are features (the design matrix $X\in\mathbb{R}^{N\times d}$); an image is a matrix of pixel intensities.
2. **Linear map**: $A$ turns an input vector $\mathbf{x}\in\mathbb{R}^n$ into an output vector $A\mathbf{x}\in\mathbb{R}^m$ by taking linear combinations of its columns.

Intuition: a matrix is a machine that stretches, rotates, shears, projects or mixes space. The columns of $A$ are where the standard basis vectors land.

## 2. Why does it exist?

Matrices are the workhorse of ML: a dense layer is $\mathbf{h}=W\mathbf{x}+\mathbf{b}$, a dataset is a matrix, a covariance is a matrix, an attention score table is a matrix, a graph is an adjacency matrix. Fast hardware (GPUs/TPUs) is designed around matrix multiplication, so expressing computations as matrix ops is the key to both clarity and speed.

## 3. When should I use it?

- Storing datasets, images, embeddings tables, weights.
- Applying linear transformations (rotation, scaling, projection).
- Encoding systems of equations $A\mathbf{x}=\mathbf{b}$.
- Encoding relationships: covariance, adjacency, similarity/kernel, transition (Markov) matrices.

## 4. How does it work?

**Shape and indexing**: $A\in\mathbb{R}^{m\times n}$; $A[i,j]$; row $i$ is $A[i,:]$, column $j$ is $A[:,j]$. In NumPy indices start at 0.

**Matrix as columns**: $A=[\mathbf{a}_1\ \mathbf{a}_2\cdots\mathbf{a}_n]$ so $A\mathbf{x}=\sum_jx_j\mathbf{a}_j$.

**Example**: $A=\begin{pmatrix}2&0\\0&3\end{pmatrix}$ stretches the $x$-axis by 2 and $y$-axis by 3: $(1,1)\mapsto(2,3)$.

**Types by shape**: square ($m=n$), tall ($m>n$, typical for data), wide ($m<n$), row/column vector ($1\times n$ / $m\times1$).

## 5. Syntax, rules and mathematics

- Equality: same shape and all entries equal.
- Space: $\mathbb{R}^{m\times n}$ is a vector space of dimension $mn$.
- Block/column/row notation: $A=[a_{ij}]$.
- Function view: $T_A(\mathbf{x})=A\mathbf{x}$ is linear: $A(c\mathbf{x}+\mathbf{y})=cA\mathbf{x}+A\mathbf{y}$.
- Identity: $A\mathbf{e}_j=\mathbf{a}_j$ (the $j$-th column).
- Memory order: NumPy default is row-major (C order).

**NumPy**: `A = np.array([[...],[...]])`, `A.shape`, `A.T`, `A[i,:]`, `A[:,j]`, `A.reshape`, `np.zeros((m,n))`, `np.eye(n)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `A.shape` $=(m,n)$; `A.ndim=2`; `A.dtype`.
- `np.zeros/ones/full((m,n))`, `np.random.default_rng(seed).normal(size=(m,n))`.
- `order='C'|'F'` controls memory layout.
- Slicing with `:` returns views; `.copy()` makes a copy.
- `A.reshape(a,b)` needs `a*b == A.size`; `-1` infers a dimension.

## 7. My practical examples

```python
import numpy as np

A = np.array([[2.0, 0.0, 1.0],
              [0.0, 3.0, -1.0]])
print("shape:", A.shape, "| rows, cols:", A.shape[0], A.shape[1])
print("row 0:", A[0, :], "| col 2:", A[:, 2])

# matrix as a machine: A @ x = combination of columns
x = np.array([1.0, 2.0, 3.0])
print("A @ x:", A @ x, "| as column combo:", x[0] * A[:, 0] + x[1] * A[:, 1] + x[2] * A[:, 2])

# columns = images of the standard basis vectors
print("A e_j are the columns:", np.allclose(A @ np.eye(3), A))

# dataset matrix: N samples x d features
X = np.random.default_rng(0).normal(size=(5, 3))
print("column means:", X.mean(axis=0).round(3), "| standardized mean ~0:",
      ((X - X.mean(0)) / X.std(0)).mean(0).round(12))

# image as a matrix
img = np.arange(12).reshape(3, 4)
print("image:\n", img, "\nflipped:\n", img[::-1])

# views vs copies
B = A[:, :2]; B[0, 0] = 100
print("A modified through slice view:", A[0, 0])
C = A.copy(); C[0, 0] = -5
print("A unchanged after copy edit:", A[0, 0])

# memory order
print("C-contiguous:", A.flags['C_CONTIGUOUS'], "| transpose is F-contig:", A.T.flags['F_CONTIGUOUS'])
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mixing up $m\times n$ (rows by columns) and how NumPy displays shapes.
- Using `*` instead of `@` for matrix multiplication.
- Assuming a 1-D array is a row vector or column vector in matrix operations.
- Mutating a slice when you wanted a copy.
- Forgetting that math is 1-indexed and code is 0-indexed.
- Using Python nested lists for performance-critical numerics.

## 9. Edge cases

- Empty matrices with a zero dimension (e.g. shape `(0,3)`) are valid and behave consistently.
- A $1\times1$ matrix is not the same type as a scalar in strict math, though NumPy `@` may return a scalar.
- Ragged lists cannot become matrices.
- Large matrices can overflow memory; consider sparse formats or chunking.
- Integer matrices can overflow silently (`int32`).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/02 - Vectors|Vectors]] — vectors are one-column or one-row matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/12 - Matrix Addition and Scalar Multiplication|Matrix Addition and Scalar Multiplication]] — basic arithmetic on matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — matrix multiplication composes maps
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/14 - Matrix-Vector Product Interpretations|Matrix-Vector Product Interpretations]] — different ways to read $A\mathbf{x}$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/15 - Transpose|Transpose]] — transposing swaps rows and columns
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]] — matrices represent linear transformations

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/12 - Matrix Addition and Scalar Multiplication|Matrix Addition and Scalar Multiplication]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
