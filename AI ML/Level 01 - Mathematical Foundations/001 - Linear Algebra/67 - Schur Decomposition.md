---
title: "Schur Decomposition"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Schur Decomposition

## 1. What is it?

The **Schur decomposition** states that every square (complex) matrix is unitarily similar to an upper triangular matrix: $A=UTU^H$ with $U$ unitary and $T$ upper triangular whose diagonal entries are the eigenvalues. For real matrices the **real Schur form** uses an orthogonal $Q$ and a quasi-upper-triangular $T$ with $1\times1$ and $2\times2$ diagonal blocks (the $2\times2$ blocks encode complex conjugate pairs).

Intuition: even when a matrix cannot be diagonalized, we can always rotate to a basis in which it is triangular, which already exposes its eigenvalues.

## 2. Why does it exist?

It always exists (unlike eigendecomposition), is numerically stable (orthogonal transformations), and is the basis of the QR eigenvalue algorithm, matrix function computation (`sqrtm`, `expm`, `logm`), solving Sylvester/Lyapunov/Riccati equations and ordering eigenvalues for stability analysis. For normal matrices $T$ is diagonal and Schur reduces to the spectral theorem.

## 3. When should I use it?

- Reliable eigenvalue computation for non-symmetric matrices.
- Matrix functions of non-normal matrices.
- Solving Lyapunov/Sylvester equations (control and covariance dynamics).
- Stability analysis of recurrent systems (eigenvalue ordering by magnitude).

## 4. How does it work?

**Construction idea (existence proof)**: take any eigenvector $\mathbf{u}_1$ with eigenvalue $\lambda_1$, complete it to an orthonormal basis, so $U_1^HAU_1=\begin{pmatrix}\lambda_1&*\\0&A_2\end{pmatrix}$; recurse on $A_2$.

**Practical algorithm**: reduce to Hessenberg form with Householder reflectors, then iterate shifted QR steps (Francis double shift) until subdiagonals vanish.

**Reading eigenvalues**: the diagonal of $T$ (or eigenvalues of the $2\times2$ blocks in real Schur).

**Non-normality**: $\|T-\operatorname{diag}(T)\|_F$ measures how far $A$ is from normal.

## 5. Syntax, rules and mathematics

- $A=UTU^H$; $U^HU=I$; diag$(T)=$ eigenvalues in any chosen order.
- $A$ is normal iff $T$ is diagonal.
- Real Schur: $A=QTQ^\top$, $T$ block upper triangular.
- Cost $\approx10n^3$ flops.
- Reordering eigenvalues on the diagonal of $T$ is possible via orthogonal swaps.
- Functions: $f(A)=Uf(T)U^H$ (Parlett recurrence).

**SciPy**: `scipy.linalg.schur(A, output='real'|'complex', sort=...)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`schur(a, output='real', sort=None)`: `sort` can be `'lhp'`, `'rhp'`, `'iuc'`, `'ouc'` or a callable to order eigenvalues (left half-plane, inside unit circle...). Returns `(T, Z)` with `A = Z T Z^H`.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import schur, expm, sqrtm

A = np.array([[1.0, 4.0, 2.0], [0.0, 3.0, 1.0], [-1.0, 0.0, 2.0]])
T, Z = schur(A, output='complex')
print("A = Z T Z^H:", np.allclose(Z @ T @ Z.conj().T, A), "| Z unitary:", np.allclose(Z.conj().T @ Z, np.eye(3)))
print("upper triangular:", np.allclose(np.tril(T, -1), 0))
print("diag(T):", np.diag(T).round(4), "| eigvals:", np.linalg.eigvals(A).round(4))

# real Schur: complex pairs appear as 2x2 blocks
R = np.array([[0.0, -2.0, 1.0], [2.0, 0.0, 0.5], [0.0, 0.0, 1.0]])
Tr, Zr = schur(R, output='real')
print("real Schur T:\n", Tr.round(4), "| orthogonal Z:", np.allclose(Zr.T @ Zr, np.eye(3)))

# normal matrices -> diagonal T
N = np.array([[2.0, 1.0], [1.0, 2.0]]); TN, _ = schur(N)
print("symmetric -> diagonal T:", np.allclose(TN, np.diag(np.diag(TN))))

# non-normality measure
print("departure from normality:", np.linalg.norm(np.triu(T, 1)).round(4))

# eigenvalue ordering: stable (inside unit circle) first
M = np.random.default_rng(0).normal(size=(5, 5)) * 0.6
Ts, Zs, sdim = schur(M, output='complex', sort='iuc')
print("number of stable eigenvalues:", sdim, "| leading diag |.|:", np.abs(np.diag(Ts)).round(3))

# matrix function via Schur
print("sqrtm ok:", np.allclose(sqrtm(A) @ sqrtm(A), A, atol=1e-8))
print("expm ok:", np.allclose(expm(A), Z @ expm(T) @ Z.conj().T))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Expecting a diagonal result for non-normal matrices.
- Using real Schur and forgetting about $2\times2$ blocks.
- Assuming Schur vectors are eigenvectors (only the first one is).
- Confusing real and complex outputs.
- Computing eigenvectors from $T$ without back-transforming with $Z$.

## 9. Edge cases

- Eigenvalue ordering is not unique unless specified.
- Nearly defective matrices produce huge off-diagonal entries in $T$.
- Repeated eigenvalues are fine; unlike diagonalization nothing breaks.
- Schur vectors are unique only up to unitary freedoms in clusters of equal eigenvalues.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition may fail where Schur always exists
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/60 - Diagonalization|Diagonalization]] — diagonalization is a special case
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/68 - Jordan Normal Form|Jordan Normal Form]] — Jordan form refines the structure for defective matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — QR iteration produces the Schur form
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — eigenvalues from the diagonal
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/22 - Unitary and Hermitian Matrices|Unitary and Hermitian Matrices]] — unitary matrices drive the transformation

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/68 - Jordan Normal Form|Jordan Normal Form]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
