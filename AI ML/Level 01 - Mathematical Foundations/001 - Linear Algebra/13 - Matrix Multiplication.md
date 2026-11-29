---
title: "Matrix Multiplication"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Matrix Multiplication

## 1. What is it?

**Matrix multiplication** combines $A\in\mathbb{R}^{m\times k}$ and $B\in\mathbb{R}^{k\times n}$ into $C=AB\in\mathbb{R}^{m\times n}$ with
$$c_{ij}=\sum_{l=1}^{k}a_{il}\,b_{lj}.$$
The inner dimensions must match. It represents **composition of linear maps**: $(AB)\mathbf{x}=A(B\mathbf{x})$, apply $B$ first, then $A$.

Intuition: entry $c_{ij}$ is the dot product of row $i$ of $A$ with column $j$ of $B$. It is **not** elementwise multiplication.

## 2. Why does it exist?

Matrix multiplication is the single most important operation in ML: every dense layer, attention head ($QK^\top$, then times $V$), convolution (as Toeplitz/im2col) and embedding lookup is a matmul. Hardware (tensor cores) and libraries (BLAS) are optimized for it. Understanding it as composition explains why stacking linear layers without nonlinearity collapses to one layer.

## 3. When should I use it?

- Forward passes: $H=XW+\mathbf{b}$.
- Composing transformations: rotation after scaling.
- Computing Gram/covariance matrices: $X^\top X$.
- Batched similarity: $QK^\top$.
- Powers $A^k$ for Markov chains and graph walks.

## 4. How does it work?

**Four equivalent views of $C=AB$**
1. *Entry*: $c_{ij}=\text{row}_i(A)\cdot\text{col}_j(B)$.
2. *Column*: column $j$ of $C$ is $A\times$ column $j$ of $B$ (combination of columns of $A$).
3. *Row*: row $i$ of $C$ is row $i$ of $A$ times $B$ (combination of rows of $B$).
4. *Outer products*: $C=\sum_{l}\text{col}_l(A)\,\text{row}_l(B)$.

**Example**: $\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}0&1\\1&0\end{pmatrix}=\begin{pmatrix}2&1\\4&3\end{pmatrix}$ (swaps columns). Reversed order gives $\begin{pmatrix}3&4\\1&2\end{pmatrix}$ (swaps rows): **order matters**.

**Cost**: naive $O(mkn)$ flops; for square $n\times n$ that's $O(n^3)$ (Strassen $\approx n^{2.81}$).

## 5. Syntax, rules and mathematics

- Associative: $(AB)C=A(BC)$; distributive: $A(B+C)=AB+AC$.
- **Not commutative**: $AB\neq BA$ in general.
- $(AB)^\top=B^\top A^\top$; $(AB)^{-1}=B^{-1}A^{-1}$.
- $AI=IA=A$; $A\mathbf{0}=\mathbf{0}$.
- $\operatorname{rank}(AB)\le\min(\operatorname{rank}A,\operatorname{rank}B)$.
- $\operatorname{tr}(AB)=\operatorname{tr}(BA)$; $\det(AB)=\det A\det B$.
- $AB=0$ does **not** imply $A=0$ or $B=0$.

**NumPy**: `A @ B`, `np.matmul`, `np.dot` (2-D), `np.einsum('ik,kj->ij',A,B)`, `A * B` is elementwise (not matmul).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `A @ B` supports batches: shapes `(..., m, k) @ (..., k, n)`.
- Dtype follows type promotion rules; use `float32` for speed on GPUs.
- `np.linalg.matrix_power(A, p)` for powers; `scipy.linalg.fractional_matrix_power` for fractional.
- Output shape: $(m,n)$.

## 7. My practical examples

```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.0, 1.0], [1.0, 0.0]])
print("AB:\n", A @ B, "\nBA:\n", B @ A, "\ncommute?", np.allclose(A @ B, B @ A))

# four views give the same answer
C = A @ B
c_entry = np.array([[A[i, :] @ B[:, j] for j in range(2)] for i in range(2)])
c_cols = np.column_stack([A @ B[:, j] for j in range(2)])
c_rows = np.vstack([A[i, :] @ B for i in range(2)])
c_outer = sum(np.outer(A[:, l], B[l, :]) for l in range(2))
print("all views equal:", all(np.allclose(C, M) for M in (c_entry, c_cols, c_rows, c_outer)))

# composition of linear maps: rotate after scale
th = np.pi / 2
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
S = np.diag([2.0, 1.0])
x = np.array([1.0, 1.0])
print("R(Sx):", R @ (S @ x), "| (RS)x:", (R @ S) @ x)

# properties
print("(AB)^T = B^T A^T:", np.allclose((A @ B).T, B.T @ A.T))
print("det(AB)=det A det B:", np.isclose(np.linalg.det(A @ B), np.linalg.det(A) * np.linalg.det(B)))
print("tr(AB)=tr(BA):", np.isclose(np.trace(A @ B), np.trace(B @ A)))
N = np.array([[0.0, 1.0], [0.0, 0.0]])
print("N @ N =", N @ N, "(nonzero N, zero product)")

# stacking linear layers without nonlinearity collapses to one matrix
rng = np.random.default_rng(0)
W1, W2 = rng.normal(size=(4, 3)), rng.normal(size=(2, 4))
X = rng.normal(size=(5, 3))
print("two layers == one layer:", np.allclose(X @ W1.T @ W2.T, X @ (W2 @ W1).T))

# batched matmul and cost-aware ordering
batch = rng.normal(size=(8, 3, 4)) @ rng.normal(size=(8, 4, 5))
print("batched shape:", batch.shape)
M1, M2, v = rng.normal(size=(300, 300)), rng.normal(size=(300, 300)), rng.normal(size=300)
print("same result, (M1 M2) v vs M1 (M2 v):", np.allclose((M1 @ M2) @ v, M1 @ (M2 @ v)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `*` for matrix multiplication.
- Assuming $AB=BA$.
- Ignoring shape compatibility ($k$ must match); error messages mention the mismatched dims.
- Forgetting the transpose order: $(AB)^\top=B^\top A^\top$.
- Multiplying in a costly order: $(AB)\mathbf{v}$ is $O(n^3)$, $A(B\mathbf{v})$ is $O(n^2)$.
- Cancelling matrices like scalars ($AB=AC\not\Rightarrow B=C$).

## 9. Edge cases

- Zero divisors: $AB=0$ with $A,B\neq0$.
- Identity needs matching size; non-square matrices have different left/right identities.
- Overflow/underflow in repeated products (vanishing/exploding gradients are powers of matrices).
- Floating-point error grows with $k$; accumulate in higher precision when needed.
- Batched shapes broadcast on leading dimensions only.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/11 - Matrices|Matrices]] — what a matrix is
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/14 - Matrix-Vector Product Interpretations|Matrix-Vector Product Interpretations]] — interpretations of the matrix-vector product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/15 - Transpose|Transpose]] — transpose of a product reverses order
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — inverse of a product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/41 - Outer Product|Outer Product]] — outer product view of matmul
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/42 - Hadamard Product|Hadamard Product]] — Hadamard product is the elementwise alternative
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]] — matmul is composition of linear maps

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/12 - Matrix Addition and Scalar Multiplication|Matrix Addition and Scalar Multiplication]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/14 - Matrix-Vector Product Interpretations|Matrix-Vector Product Interpretations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
