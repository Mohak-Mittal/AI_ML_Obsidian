---
title: "Determinant"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Determinant

## 1. What is it?

The **determinant** of a square matrix, $\det A$ or $|A|$, is a single scalar that measures how the linear map $A$ scales **signed volume**. $|\det A|$ is the factor by which volumes change; the sign tells whether orientation is preserved ($+$) or flipped ($-$). $\det A=0$ exactly when $A$ squashes space into a lower dimension (singular).

Intuition: the unit square under $\begin{pmatrix}a&b\\c&d\end{pmatrix}$ becomes a parallelogram of area $|ad-bc|$.

## 2. Why does it exist?

Determinants test invertibility, give the volume change in the change-of-variables formula (normalizing flows use $\log|\det J|$), appear in Gaussian densities ($\det\Sigma$), characteristic polynomials, and in theoretical results about orientation and eigenvalues. In computation they are rarely used directly; log-determinants via Cholesky/LU are used instead.

## 3. When should I use it?

- Invertibility check (theory).
- Volume/probability change of variables: $p_Y(\mathbf{y})=p_X(\mathbf{x})|\det J|^{-1}$.
- Gaussian log-likelihood: $-\tfrac12\log\det\Sigma$.
- Cramer's rule, characteristic polynomial, orientation tests in geometry.

## 4. How does it work?

$2\times2$: $\det=ad-bc$. $3\times3$: cofactor expansion along a row. General: row-reduce to triangular form, then multiply the diagonal and track row swaps/scalings: $\det A=(-1)^{s}\prod u_{ii}$ (with LU $PA=LU$ and $\det L=1$).

**Example**: $\det\begin{pmatrix}1&2\\3&4\end{pmatrix}=4-6=-2$: area scaled by 2 and orientation flipped.

**Elementary operations**: swapping rows flips the sign; multiplying a row by $c$ multiplies $\det$ by $c$; adding a multiple of one row to another changes nothing.

## 5. Syntax, rules and mathematics

- $\det(AB)=\det A\det B$; $\det A^\top=\det A$; $\det A^{-1}=1/\det A$; $\det(cA)=c^n\det A$.
- $\det A=\prod\lambda_i$; $\det\text{triangular}=\prod$ diagonal.
- $\det A=0\iff$ singular $\iff$ columns dependent.
- Leibniz: $\det A=\sum_{\sigma\in S_n}\operatorname{sgn}(\sigma)\prod_ia_{i,\sigma(i)}$.
- $\log|\det A|=\sum\log|\lambda_i|$; for PD via Cholesky: $2\sum\log L_{ii}$.
- Matrix determinant lemma: $\det(A+\mathbf{u}\mathbf{v}^\top)=(1+\mathbf{v}^\top A^{-1}\mathbf{u})\det A$.
- Not additive: $\det(A+B)\neq\det A+\det B$.

**NumPy**: `np.linalg.det`, `np.linalg.slogdet` (sign and log-abs-det).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.slogdet(A)` returns `(sign, logabsdet)`, avoiding overflow/underflow for large matrices. Raw `det` of a $1000\times1000$ matrix can overflow to `inf` or underflow to 0.

## 7. My practical examples

```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 4.0]])
print("det:", np.linalg.det(A), "(area scaling 2, orientation flipped)")

# unit square -> parallelogram area
sq = np.array([[0, 1, 1, 0], [0, 0, 1, 1]])
par = A @ sq
x, y = par
area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
print("parallelogram area:", area)

# properties
B = np.array([[2.0, 0.0], [1.0, 3.0]])
print("det(AB)=detA detB:", np.isclose(np.linalg.det(A @ B), np.linalg.det(A) * np.linalg.det(B)))
print("det(cA)=c^n det A:", np.isclose(np.linalg.det(3 * A), 9 * np.linalg.det(A)))
print("product of eigenvalues:", np.prod(np.linalg.eigvals(A)).real)

# row-swap flips sign, shear leaves it unchanged
print("swap rows:", np.linalg.det(A[::-1]), "| shear row:", np.linalg.det(np.array([[1.0, 2.0], [3 + 2, 4 + 4]])))

# overflow protection with slogdet
M = np.random.default_rng(0).normal(size=(500, 500))
print("det:", np.linalg.det(M), "| slogdet:", np.linalg.slogdet(M))

# Gaussian log-likelihood normalizer using Cholesky
S = M @ M.T / 500 + np.eye(500)
L = np.linalg.cholesky(S)
print("logdet via Cholesky:", 2 * np.log(np.diag(L)).sum(), "| slogdet:", np.linalg.slogdet(S)[1])

# matrix determinant lemma
rng = np.random.default_rng(1); Mx = rng.normal(size=(4, 4)) + 4 * np.eye(4); u, v = rng.normal(size=4), rng.normal(size=4)
print("lemma ok:", np.isclose(np.linalg.det(Mx + np.outer(u, v)), (1 + v @ np.linalg.inv(Mx) @ u) * np.linalg.det(Mx)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `det` to test singularity numerically (scale-dependent; use rank or cond).
- Computing `det` of large matrices directly (overflow); use `slogdet`.
- Believing $\det(A+B)=\det A+\det B$.
- Forgetting $\det(cA)=c^n\det A$.
- Assuming positive det means positive definite.
- Using cofactor expansion for large matrices ($O(n!)$).

## 9. Edge cases

- $\det I=1$, $\det0=0$, $\det$ of a permutation is $\pm1$.
- Orthogonal matrices have $\det=\pm1$.
- Non-square matrices have no determinant (use singular values/volume instead).
- Extremely small/large det values do not directly imply near-singularity.
- Triangular determinants are exact products of diagonals.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — nonzero determinant iff invertible
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/31 - Trace|Trace]] — trace is the companion invariant to the determinant
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/58 - Characteristic Polynomial|Characteristic Polynomial]] — characteristic polynomial uses $\det(A-\lambda I)$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — determinant equals the product of eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/37 - Gaussian Elimination|Gaussian Elimination]] — elimination computes determinants
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — orthogonal matrices have $\det=\pm1$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — $|\det A|=\prod\sigma_i$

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/31 - Trace|Trace]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
