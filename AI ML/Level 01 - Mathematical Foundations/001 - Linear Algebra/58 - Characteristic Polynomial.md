---
title: "Characteristic Polynomial"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Characteristic Polynomial

## 1. What is it?

The **characteristic polynomial** of an $n\times n$ matrix $A$ is $p(\lambda)=\det(\lambda I-A)$ (or $\det(A-\lambda I)$ up to sign), a monic degree-$n$ polynomial. Its roots are exactly the eigenvalues of $A$. The **characteristic equation** is $p(\lambda)=0$.

Intuition: $A-\lambda I$ is singular precisely when $\lambda$ is an eigenvalue, and singular means $\det=0$. The polynomial packages all eigenvalues (with algebraic multiplicities) in one object.

## 2. Why does it exist?

It connects eigenvalues to coefficients: $\operatorname{tr}A$ and $\det A$ appear as the second and last coefficients. It gives the Cayley-Hamilton theorem (a matrix satisfies its own characteristic equation), is used to compute powers and inverses, and appears in linear recurrences and control (stability from root locations). Numerically it is a poor way to find eigenvalues, but it is essential conceptually.

## 3. When should I use it?

- Computing eigenvalues of small matrices by hand.
- Cayley-Hamilton: expressing $A^{-1}$ and $A^k$ through lower powers.
- Stability of linear difference/differential equations (roots inside the unit circle / left half-plane).
- Companion matrices: eigenvalues of a companion matrix are roots of a polynomial.

## 4. How does it work?

For $A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$: $p(\lambda)=\lambda^2-4\lambda+3=(\lambda-1)(\lambda-3)$.

In general for $2\times2$: $p(\lambda)=\lambda^2-\operatorname{tr}(A)\lambda+\det A$. For $3\times3$: $\lambda^3-\operatorname{tr}(A)\lambda^2+c_2\lambda-\det A$ where $c_2$ is the sum of principal $2\times2$ minors.

**Cayley-Hamilton**: $A^2-4A+3I=0\Rightarrow A^{-1}=\tfrac13(4I-A)$.

## 5. Syntax, rules and mathematics

- $p(\lambda)=\lambda^n-c_1\lambda^{n-1}+c_2\lambda^{n-2}-\dots+(-1)^nc_n$, $c_k$ = sum of principal $k\times k$ minors; $c_1=\operatorname{tr}A$, $c_n=\det A$.
- $p(A)=0$ (Cayley-Hamilton).
- Similar matrices share the characteristic polynomial.
- Companion matrix of $\lambda^n+a_{n-1}\lambda^{n-1}+\dots+a_0$ has that characteristic polynomial.
- Minimal polynomial divides the characteristic polynomial.
- Root finding via polynomial coefficients is ill-conditioned for large $n$ (Wilkinson's polynomial).

**NumPy**: `np.poly(A)` returns coefficients; `np.roots(p)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.poly(A)` gives coefficients from highest degree; `np.roots(coeffs)` returns roots (eigenvalues of the companion matrix). `sympy.Matrix(A).charpoly()` for exact symbolic work.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

A = np.array([[2.0, 1.0], [1.0, 2.0]])
p = np.poly(A)
print("coefficients:", p, "| roots:", np.roots(p), "| eigenvalues:", np.linalg.eigvals(A))

# symbolic characteristic polynomial
lam = sp.symbols('lambda')
M = sp.Matrix([[2, 1, 0], [1, 2, 1], [0, 1, 2]])
cp = M.charpoly(lam).as_expr()
print("charpoly:", sp.factor(cp), "| trace:", M.trace(), "| det:", M.det())

# Cayley-Hamilton
print("p(A) = 0:", np.allclose(A @ A - 4 * A + 3 * np.eye(2), 0))
print("inverse via CH:", np.allclose(np.linalg.inv(A), (4 * np.eye(2) - A) / 3))

# companion matrix: roots of a polynomial are eigenvalues
coeffs = [1, -6, 11, -6]          # (x-1)(x-2)(x-3)
n = len(coeffs) - 1
C = np.zeros((n, n)); C[1:, :-1] = np.eye(n - 1); C[:, -1] = -np.array(coeffs[:0:-1])
print("companion eigenvalues:", np.sort(np.linalg.eigvals(C).real).round(6))

# similar matrices share the characteristic polynomial
P = np.random.default_rng(0).normal(size=(2, 2))
print("similar -> same poly:", np.allclose(np.poly(np.linalg.solve(P, A @ P)), p))

# stability test from roots (discrete-time): all |root| < 1
T = np.array([[0.5, 0.2], [0.1, 0.4]])
print("stable:", np.all(np.abs(np.roots(np.poly(T))) < 1))

# Wilkinson polynomial shows root-finding sensitivity
w = np.poly(np.arange(1, 21))
w2 = w.copy(); w2[1] += 1e-10                         # tiny perturbation of the x^19 coefficient
print("max root shift:", np.abs(np.sort_complex(np.roots(w2)) - np.sort_complex(np.roots(w))).max().round(3))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Computing eigenvalues of big matrices by expanding $\det(A-\lambda I)$ (numerically hopeless); use QR algorithms.
- Sign/convention errors: $\det(\lambda I-A)$ vs $\det(A-\lambda I)$ differ by $(-1)^n$.
- Forgetting algebraic multiplicity (repeated roots).
- Assuming distinct real roots (complex conjugate pairs for real matrices).
- Assuming the minimal and characteristic polynomials coincide.

## 9. Edge cases

- Repeated roots: eigenvalue algebraic multiplicity $>1$.
- Triangular matrices: $p(\lambda)=\prod(\lambda-a_{ii})$.
- Nilpotent matrices: $p(\lambda)=\lambda^n$.
- Polynomial root-finding amplifies tiny coefficient errors.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — roots are the eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — constant term is the determinant
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/31 - Trace|Trace]] — next coefficient is the trace
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/68 - Jordan Normal Form|Jordan Normal Form]] — Jordan form from multiplicities
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/60 - Diagonalization|Diagonalization]] — diagonalization needs enough eigenvectors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]] — numerical stability of root finding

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
