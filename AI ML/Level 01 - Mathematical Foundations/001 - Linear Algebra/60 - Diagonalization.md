---
title: "Diagonalization"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Diagonalization

## 1. What is it?

A square matrix $A$ is **diagonalizable** if there is an invertible $P$ and diagonal $D$ with $P^{-1}AP=D$ (equivalently $A=PDP^{-1}$), i.e. $A$ is similar to a diagonal matrix. This happens iff $A$ has $n$ linearly independent eigenvectors, equivalently iff for every eigenvalue the geometric multiplicity equals the algebraic multiplicity.

Intuition: there is a coordinate system (the eigenbasis) in which the transformation is just independent scaling along each axis.

## 2. Why does it exist?

Diagonalization turns hard problems (matrix powers, exponentials, coupled differential equations, recurrences like Fibonacci) into trivial scalar ones. Knowing when it fails (defective matrices) tells you when you need Jordan form or Schur decomposition. For ML: understanding gradient dynamics, linearized networks, Markov chains and graph diffusion.

## 3. When should I use it?

- Closed-form $A^k$, $e^{tA}$, solutions to $\mathbf{x}_{k+1}=A\mathbf{x}_k$.
- Decoupling coupled systems into independent modes.
- Markov chain convergence analysis (spectral gap).
- Deciding if a matrix is "nice" (diagonalizable) or defective.

## 4. How does it work?

**Test**: compute eigenvalues; for each, check $\dim\mathcal{N}(A-\lambda I)$ equals its algebraic multiplicity.

**Example (yes)**: $\begin{pmatrix}4&1\\2&3\end{pmatrix}$ has distinct eigenvalues 5 and 2: diagonalizable.
**Example (no)**: $\begin{pmatrix}1&1\\0&1\end{pmatrix}$: eigenvalue 1 with algebraic multiplicity 2 but only one eigenvector.

**Fibonacci**: $\begin{pmatrix}F_{n+1}\\F_n\end{pmatrix}=\begin{pmatrix}1&1\\1&0\end{pmatrix}^n\begin{pmatrix}1\\0\end{pmatrix}$; diagonalizing yields Binet's formula with the golden ratio $\varphi=\tfrac{1+\sqrt5}2$.

**Markov chains**: a stochastic matrix has eigenvalue 1; the second-largest $|\lambda|$ controls mixing speed.

## 5. Syntax, rules and mathematics

- $A$ diagonalizable $\iff$ $n$ independent eigenvectors $\iff$ minimal polynomial has distinct roots.
- $n$ distinct eigenvalues $\Rightarrow$ diagonalizable (sufficient, not necessary).
- Normal matrices ($AA^H=A^HA$) are unitarily diagonalizable.
- Similarity preserves eigenvalues, trace, determinant, rank, characteristic polynomial.
- $A^k=PD^kP^{-1}$; $e^{A}=Pe^DP^{-1}$.
- Commuting diagonalizable matrices are simultaneously diagonalizable.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Check with SymPy: `Matrix.is_diagonalizable()` and `.diagonalize()` (exact). Numerically use `np.linalg.cond(V)` to detect near-defectiveness.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

A = sp.Matrix([[4, 1], [2, 3]])
P, D = A.diagonalize()
print("D:", D, "| P:", P, "| P D P^-1 = A:", P * D * P.inv() == A)

Bd = sp.Matrix([[1, 1], [0, 1]])
print("shear diagonalizable?", Bd.is_diagonalizable(), "| eigenvects:", Bd.eigenvects())

# numeric near-defectiveness check via the conditioning of V
for M in (np.array([[1.0, 1.0], [0.0, 1.0 + 1e-9]]), np.array([[2.0, 0.0], [0.0, 3.0]])):
    w, V = np.linalg.eig(M); print("cond(V) =", f"{np.linalg.cond(V):.2e}")

# Fibonacci via diagonalization
F = np.array([[1.0, 1.0], [1.0, 0.0]])
w, V = np.linalg.eig(F)
n = 30
fib = (V @ np.diag(w ** n) @ np.linalg.inv(V))[0, 1].real
phi = (1 + 5 ** 0.5) / 2
print("F_30:", round(fib), "| Binet:", round(phi ** n / 5 ** 0.5))

# Markov chain mixing speed from the second eigenvalue
Pm = np.array([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1], [0.0, 0.2, 0.8]])
ev = np.sort(np.abs(np.linalg.eigvals(Pm)))[::-1]
print("eigenvalue magnitudes:", ev.round(4), "-> spectral gap:", (1 - ev[1]).round(4))
dist = np.array([1.0, 0, 0])
for _ in range(200): dist = dist @ Pm
print("stationary distribution:", dist.round(4))

# decoupling a linear system: x' = A x
A2 = np.array([[0.0, 1.0], [-2.0, -3.0]])
w2, V2 = np.linalg.eig(A2)
c = np.linalg.solve(V2, np.array([1.0, 0.0]))
x_t = lambda t: (V2 @ (c * np.exp(w2 * t))).real
print("x(1) =", x_t(1.0).round(5))

# simultaneous diagonalization of commuting symmetric matrices
S1 = np.array([[2.0, 1.0], [1.0, 2.0]]); S2 = np.array([[3.0, 2.0], [2.0, 3.0]])
print("commute:", np.allclose(S1 @ S2, S2 @ S1), "| same eigenvectors:", np.allclose(np.abs(np.linalg.eigh(S1)[1]), np.abs(np.linalg.eigh(S2)[1])))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Assuming distinct eigenvalues are necessary (they are only sufficient).
- Assuming every matrix is diagonalizable.
- Confusing diagonalizable with invertible (they are unrelated).
- Using the wrong side: $P^{-1}AP=D$ versus $PDP^{-1}=A$.
- Trusting `np.linalg.eig` output for nearly defective matrices.

## 9. Edge cases

- Nilpotent nonzero matrices are never diagonalizable.
- Identity and scalar matrices are diagonalizable with any basis.
- Over $\mathbb{R}$ a matrix may fail to be diagonalizable but be diagonalizable over $\mathbb{C}$ (rotation).
- Perturbations can make a defective matrix diagonalizable but with huge $\kappa(V)$.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — eigenvalues and eigenvectors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — symmetric matrices are always diagonalizable
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/68 - Jordan Normal Form|Jordan Normal Form]] — Jordan form handles defective matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/67 - Schur Decomposition|Schur Decomposition]] — Schur decomposition is the universal triangularization
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]] — similarity = change of basis
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]] — iterations that approach the dominant eigenvector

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
