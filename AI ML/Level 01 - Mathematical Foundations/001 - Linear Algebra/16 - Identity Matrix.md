---
title: "Identity Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Identity Matrix

## 1. What is it?

The **identity matrix** $I_n\in\mathbb{R}^{n\times n}$ has ones on the main diagonal and zeros elsewhere: $(I_n)_{ij}=\delta_{ij}$ (Kronecker delta). It is the multiplicative identity for matrices: $AI=IA=A$ whenever shapes are compatible.

Intuition: it is the "do nothing" transformation. $I\mathbf{x}=\mathbf{x}$ for every $\mathbf{x}$. Its columns are the standard basis vectors $\mathbf{e}_1,\dots,\mathbf{e}_n$.

## 2. Why does it exist?

Identity gives meaning to "inverse" ($AA^{-1}=I$), orthogonality ($Q^\top Q=I$), projection ($P^2=P$ with $I-P$ the complement), and regularization ($A+\lambda I$). In neural nets, residual connections add the identity ($x+F(x)$, Jacobian $I+\partial F$), which keeps gradients healthy.

## 3. When should I use it?

- Defining inverses and orthogonal matrices.
- Ridge regularization $X^\top X+\lambda I$, covariance shrinkage, damping in Levenberg-Marquardt/Newton.
- Initializing weights (identity init for recurrent/residual blocks).
- Building matrices: $A-\lambda I$ for eigenvalue problems; $I-P$ for complementary projections.

## 4. How does it work?

$I_3=\begin{pmatrix}1&0&0\\0&1&0\\0&0&1\end{pmatrix}$. Any square $A$ commutes with $I$. For non-square $A\in\mathbb{R}^{m\times n}$: $I_mA=A=AI_n$ (different sizes on each side).

**Shifting the spectrum**: if $A\mathbf{v}=\lambda\mathbf{v}$ then $(A+cI)\mathbf{v}=(\lambda+c)\mathbf{v}$. Adding $cI$ shifts every eigenvalue by $c$ without changing eigenvectors, which is why ridge makes singular matrices invertible.

## 5. Syntax, rules and mathematics

- $I^\top=I$, $I^{-1}=I$, $I^k=I$, $\det I=1$, $\operatorname{tr}I_n=n$, $\operatorname{rank}I_n=n$, eigenvalues all $1$.
- $\|I\|_2=1$, $\|I\|_F=\sqrt n$.
- $\delta_{ij}$ notation: $\sum_jA_{ij}\delta_{jk}=A_{ik}$.
- Projection complement: $P^2=P\Rightarrow(I-P)^2=I-P$.
- Neumann series: $(I-A)^{-1}=\sum_{k\ge0}A^k$ if $\|A\|<1$.

**NumPy**: `np.eye(n)`, `np.identity(n)`, `np.eye(m,n,k=1)` for shifted diagonals.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.eye(N, M=None, k=0, dtype=float)`: `k` shifts the diagonal (positive above). `np.identity(n)` is square only. For sparse: `scipy.sparse.eye(n)`.

## 7. My practical examples

```python
import numpy as np

I = np.eye(3)
A = np.random.default_rng(0).normal(size=(3, 3))
print("AI = IA = A:", np.allclose(A @ I, A) and np.allclose(I @ A, A))
print("I x = x:", np.allclose(I @ np.array([1., 2, 3]), [1, 2, 3]))

# non-square: different identities each side
B = np.random.default_rng(1).normal(size=(2, 4))
print("I2 B I4 = B:", np.allclose(np.eye(2) @ B @ np.eye(4), B))

# spectrum shift
S = np.array([[2.0, 1.0], [1.0, 2.0]])
print("eig(S):", np.linalg.eigvalsh(S), "| eig(S+5I):", np.linalg.eigvalsh(S + 5 * np.eye(2)))

# ridge makes a singular matrix invertible
X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
G = X.T @ X
print("rank G:", np.linalg.matrix_rank(G), "| rank G+0.1 I:", np.linalg.matrix_rank(G + 0.1 * np.eye(2)))

# Neumann series for (I-A)^{-1}
A2 = 0.3 * np.random.default_rng(2).normal(size=(3, 3)) / 3
approx = sum(np.linalg.matrix_power(A2, k) for k in range(30))
print("Neumann ok:", np.allclose(approx, np.linalg.inv(np.eye(3) - A2)))

# shifted diagonals
print(np.eye(4, k=1))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using the wrong-size identity.
- Writing `np.ones((n,n))` when you mean `np.eye(n)`.
- Adding a scalar to a matrix (`A + 1`) instead of `A + 1*I`.
- Forgetting that $\lambda I$ scale must match the scale of $A$ in regularization.
- Assuming $AB=A$ implies $B=I$ (only true if $A$ is invertible).

## 9. Edge cases

- $I$ is the only invertible idempotent matrix.
- $0\cdot I$ is the zero matrix; $\det(\lambda I)=\lambda^n$.
- Identity in complex/Hermitian settings is still real diagonal.
- For tensors the identity is $\delta_{ij}\delta_{kl}$-type objects.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — defines the inverse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — orthogonal matrices satisfy $Q^\top Q=I$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — positive definiteness via $A+\lambda I$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — eigenvalue problems use $A-\lambda I$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/17 - Diagonal Matrix|Diagonal Matrix]] — the identity is a diagonal matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/23 - Permutation Matrix|Permutation Matrix]] — permutation matrices are reordered identities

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/15 - Transpose|Transpose]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/17 - Diagonal Matrix|Diagonal Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
