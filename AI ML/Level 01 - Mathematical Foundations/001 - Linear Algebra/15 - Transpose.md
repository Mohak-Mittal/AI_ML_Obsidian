---
title: "Transpose"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Transpose

## 1. What is it?

The **transpose** of $A\in\mathbb{R}^{m\times n}$, written $A^\top$, is the $n\times m$ matrix obtained by swapping rows and columns: $(A^\top)_{ij}=a_{ji}$. For complex matrices the **conjugate transpose** (Hermitian adjoint) $A^H=\bar A^\top$ is used.

Intuition: reflect the matrix across its main diagonal. Row $i$ becomes column $i$. Transposing turns a column vector into a row vector.

## 2. Why does it exist?

The transpose is the bridge between rows and columns, between a map and its "adjoint". It defines symmetric matrices ($A=A^\top$), the Gram matrix $A^\top A$, normal equations, covariance $X^\top X$, backpropagation (gradients flow with $W^\top$), and orthogonal matrices ($Q^\top Q=I$).

## 3. When should I use it?

- Switching between row- and column-vector conventions.
- Forming $X^\top X$ or $XX^\top$ for covariance/Gram/kernel matrices.
- Backprop: $\delta^{(l)}=W^\top\delta^{(l+1)}\odot\sigma'$.
- Testing symmetry and constructing symmetric parts: $\tfrac12(A+A^\top)$.

## 4. How does it work?

Example: $A=\begin{pmatrix}1&2&3\\4&5&6\end{pmatrix}$, $A^\top=\begin{pmatrix}1&4\\2&5\\3&6\end{pmatrix}$. Shape $(2,3)\to(3,2)$.

**Decomposition**: any square matrix splits uniquely into symmetric and skew parts: $A=\underbrace{\tfrac12(A+A^\top)}_{\text{symmetric}}+\underbrace{\tfrac12(A-A^\top)}_{\text{skew}}$.

**Adjoint property**: $\langle A\mathbf{x},\mathbf{y}\rangle=\langle\mathbf{x},A^\top\mathbf{y}\rangle$, which is why $A^\top$ appears when you move a map across a dot product (and in gradients).

## 5. Syntax, rules and mathematics

- $(A^\top)^\top=A$; $(A+B)^\top=A^\top+B^\top$; $(cA)^\top=cA^\top$.
- $(AB)^\top=B^\top A^\top$ (order reverses).
- $(A^{-1})^\top=(A^\top)^{-1}$.
- $\det A^\top=\det A$; $\operatorname{tr}A^\top=\operatorname{tr}A$; $\operatorname{rank}A^\top=\operatorname{rank}A$.
- $A^\top A$ and $AA^\top$ are symmetric positive semidefinite.
- Four subspaces: $\mathcal{N}(A^\top)=\mathcal{C}(A)^\perp$, $\mathcal{C}(A^\top)=\mathcal{N}(A)^\perp$.

**NumPy**: `A.T`, `A.conj().T` (or `A.conj().T`/`A.H` in matrix class), `np.transpose(A, axes)` for tensors.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`A.T` returns a **view** (no data copy). For N-D arrays `np.transpose(A, axes=(2,0,1))` permutes axes; `np.swapaxes`; `np.moveaxis`. `A.T` on 1-D arrays does nothing.

## 7. My practical examples

```python
import numpy as np

A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("A.T:\n", A.T, "| shape", A.shape, "->", A.T.shape)

B = np.array([[1.0, 0.0], [2.0, 1.0], [0.0, 3.0]])
print("(AB)^T = B^T A^T:", np.allclose((A @ B).T, B.T @ A.T))

# symmetric + skew decomposition
M = np.random.default_rng(0).normal(size=(3, 3))
S, K = (M + M.T) / 2, (M - M.T) / 2
print("sym:", np.allclose(S, S.T), "| skew:", np.allclose(K, -K.T), "| sum:", np.allclose(S + K, M))

# Gram / covariance matrices are symmetric PSD
X = np.random.default_rng(1).normal(size=(50, 3))
G = X.T @ X
print("symmetric:", np.allclose(G, G.T), "| eigenvalues >= 0:", np.all(np.linalg.eigvalsh(G) >= -1e-10))

# adjoint identity
x, y = np.random.default_rng(2).normal(size=3), np.random.default_rng(3).normal(size=2)
print("<Ax,y> = <x,A^T y>:", np.isclose((A @ x) @ y, x @ (A.T @ y)))

# transpose is a view: changes propagate
T = A.T
T[0, 0] = 99
print("A[0,0] changed by editing the transpose:", A[0, 0])

# complex: conjugate transpose
Z = np.array([[1 + 1j, 2], [0, 3 - 2j]])
print("Z^H:\n", Z.conj().T)

# transposing a 3-D array (batch of matrices)
T3 = np.arange(24).reshape(2, 3, 4)
print("batch transpose shape:", np.transpose(T3, (0, 2, 1)).shape)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting that transposing a product reverses the order.
- Expecting `x.T` to turn a 1-D NumPy array into a column vector (it does nothing).
- Using `.T` for complex matrices when you need the conjugate transpose.
- Assuming `A.T` is a copy; editing it changes `A`.
- Mixing up $A^\top A$ ($n\times n$) with $AA^\top$ ($m\times m$).

## 9. Edge cases

- Symmetric matrices satisfy $A=A^\top$ exactly; floating-point may give tiny asymmetries (symmetrize with $\tfrac12(A+A^\top)$ before `eigh`).
- Skew-symmetric matrices have zero diagonal.
- Non-square matrices cannot be symmetric.
- Transposing large arrays creates non-contiguous memory; some operations then copy.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/11 - Matrices|Matrices]] — what is being transposed
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — product rule reverses order
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/18 - Symmetric Matrix|Symmetric Matrix]] — symmetric matrices satisfy $A=A^\top$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/19 - Skew-Symmetric Matrix|Skew-Symmetric Matrix]] — skew-symmetric matrices satisfy $A=-A^\top$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — orthogonal matrices have $Q^\top=Q^{-1}$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — row space is the column space of the transpose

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/14 - Matrix-Vector Product Interpretations|Matrix-Vector Product Interpretations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/16 - Identity Matrix|Identity Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
