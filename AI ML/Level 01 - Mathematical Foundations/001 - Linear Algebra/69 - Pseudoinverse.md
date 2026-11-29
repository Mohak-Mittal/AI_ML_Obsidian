---
title: "Pseudoinverse"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Pseudoinverse

## 1. What is it?

The **Moore-Penrose pseudoinverse** $A^+\in\mathbb{R}^{n\times m}$ of any matrix $A\in\mathbb{R}^{m\times n}$ generalizes the inverse to non-square and singular matrices. It is the unique matrix satisfying the four Penrose conditions: (1) $AA^+A=A$, (2) $A^+AA^+=A^+$, (3) $(AA^+)^\top=AA^+$, (4) $(A^+A)^\top=A^+A$. Via the SVD $A=U\Sigma V^\top$: $A^+=V\Sigma^+U^\top$, where $\Sigma^+$ inverts the nonzero singular values and transposes the shape.

Intuition: $A^+\mathbf{b}$ is the vector $\mathbf{x}$ that minimizes $\|A\mathbf{x}-\mathbf{b}\|$ and, among all minimizers, has the smallest norm. It inverts $A$ on its row space and sends everything else to zero.

## 2. Why does it exist?

It provides a universal answer for $A\mathbf{x}=\mathbf{b}$ whether the system is overdetermined, underdetermined or rank-deficient: least squares (minimum residual) and minimum-norm (smallest solution). It underlies linear regression, ridge limits ($\lambda\to0$), projection matrices ($AA^+$, $A^+A$), and the implicit bias of gradient descent toward minimum-norm interpolators.

## 3. When should I use it?

- Rank-deficient or collinear regression.
- Underdetermined systems (more unknowns than equations), min-norm solutions.
- Projection onto column/row spaces.
- Linear autoencoder / Hebbian-style weights, Moore-Penrose-based fast learning (e.g. ELM).

## 4. How does it work?

Formulas by case: full column rank: $A^+=(A^\top A)^{-1}A^\top$ (left inverse); full row rank: $A^+=A^\top(AA^\top)^{-1}$ (right inverse); square invertible: $A^+=A^{-1}$; $\mathbf{0}$ matrix: $A^+=0$; scalar-like diagonal: invert nonzero entries.

**Example**: $A=\begin{pmatrix}1&2\\2&4\end{pmatrix}$ (rank 1): $A^+=\tfrac1{25}\begin{pmatrix}1&2\\2&4\end{pmatrix}$. For $\mathbf{b}=(1,2)$ the solution $\mathbf{x}=A^+\mathbf{b}=(0.2,0.4)$ is the shortest vector with $A\mathbf{x}=\mathbf{b}$.

**Projections**: $AA^+$ projects onto $\mathcal{C}(A)$; $A^+A$ projects onto $\mathcal{R}(A)$.

## 5. Syntax, rules and mathematics

- $(A^+)^+=A$; $(A^\top)^+=(A^+)^\top$; $(cA)^+=c^{-1}A^+$.
- $(AB)^+\neq B^+A^+$ in general.
- $\operatorname{rank}A^+=\operatorname{rank}A$.
- $\|A^+\|_2=1/\sigma_r$.
- $A^+\mathbf{b}$ minimizes $\|A\mathbf{x}-\mathbf{b}\|_2$, then $\|\mathbf{x}\|_2$.
- Limit: $A^+=\lim_{\lambda\to0}(A^\top A+\lambda I)^{-1}A^\top$.

**NumPy**: `np.linalg.pinv(A, rcond=1e-15)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.pinv(a, rcond=1e-15)`: singular values below `rcond * sigma_max` are treated as zero. Choose `rcond` according to noise level. `np.linalg.lstsq` applies the same logic without forming $A^+$.

## 7. My practical examples

```python
import numpy as np

A = np.array([[1.0, 2.0], [2.0, 4.0]])
Ap = np.linalg.pinv(A)
print("pinv:\n", (Ap * 25).round(6), "(times 25)")
print("Penrose conditions:", np.allclose(A @ Ap @ A, A), np.allclose(Ap @ A @ Ap, Ap), np.allclose((A @ Ap).T, A @ Ap), np.allclose((Ap @ A).T, Ap @ A))

b = np.array([1.0, 2.0])
x = Ap @ b
print("x:", x, "| Ax:", A @ x, "| norm:", np.linalg.norm(x).round(4))
x_other = x + np.array([2.0, -1.0])               # add a null-space vector
print("other solution norm:", np.linalg.norm(x_other).round(4), "| still solves:", np.allclose(A @ x_other, b))

# full column rank: left inverse
rng = np.random.default_rng(0)
X = rng.normal(size=(8, 3))
print("(X^T X)^-1 X^T:", np.allclose(np.linalg.pinv(X), np.linalg.solve(X.T @ X, X.T)))
# full row rank: right inverse
W = rng.normal(size=(3, 8))
print("W^T (W W^T)^-1:", np.allclose(np.linalg.pinv(W), W.T @ np.linalg.inv(W @ W.T)))

# projections
print("A A^+ is the projector onto the column space:", np.allclose((A @ Ap) @ (A @ Ap), A @ Ap))

# ridge limit
Z = rng.normal(size=(10, 4)) @ rng.normal(size=(4, 6))              # rank 4, 6 columns
lam = 1e-10
ridge = np.linalg.solve(Z.T @ Z + lam * np.eye(6), Z.T)
print("ridge limit -> pinv:", np.allclose(ridge, np.linalg.pinv(Z), atol=1e-5))

# product rule fails
B = rng.normal(size=(3, 2)); C = rng.normal(size=(2, 3))
print("(BC)^+ == C^+ B^+ ?", np.allclose(np.linalg.pinv(B @ C), np.linalg.pinv(C) @ np.linalg.pinv(B)))

# rcond controls noise handling
N = Z + 1e-8 * rng.normal(size=Z.shape)
print("rank with rcond 1e-15:", np.linalg.matrix_rank(np.linalg.pinv(N, rcond=1e-15)), "| with rcond 1e-6:", np.linalg.matrix_rank(np.linalg.pinv(N, rcond=1e-6)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Believing $(AB)^+=B^+A^+$.
- Using `pinv` with default `rcond` on noisy data (tiny singular values blow up).
- Forming $(A^\top A)^{-1}A^\top$ for rank-deficient $A$.
- Expecting $A^+A=I$ always (only for full column rank).
- Using pseudoinverse when regularization (ridge) is more appropriate.

## 9. Edge cases

- Zero matrix: $A^+=0$.
- Square invertible: $A^+=A^{-1}$.
- Near-zero singular values need truncation (TSVD regularization).
- Discontinuous in $A$: tiny changes in rank cause large changes in $A^+$.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — computed from the SVD
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]] — gives the least squares solution
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/71 - Normal Equations|Normal Equations]] — normal equations equal the pseudoinverse in the full-rank case
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — generalizes the inverse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]] — $AA^+$ is the projector onto the column space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]] — picks the minimum-norm point in the solution family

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/68 - Jordan Normal Form|Jordan Normal Form]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
