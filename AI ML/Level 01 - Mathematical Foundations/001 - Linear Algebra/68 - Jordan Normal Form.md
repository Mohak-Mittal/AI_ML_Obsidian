---
title: "Jordan Normal Form"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Jordan Normal Form

## 1. What is it?

The **Jordan normal form** says every square complex matrix is similar to a block diagonal matrix $J=\operatorname{diag}(J_1,\dots,J_k)$ of **Jordan blocks** $J_i=\begin{pmatrix}\lambda&1&&\\&\lambda&\ddots&\\&&\ddots&1\\&&&\lambda\end{pmatrix}$, so $A=PJP^{-1}$. It is the canonical form for similarity: two matrices are similar iff they have the same Jordan form.

Intuition: when a matrix lacks enough eigenvectors (is defective), the missing directions are supplied by **generalized eigenvectors**, vectors satisfying $(A-\lambda I)^k\mathbf{v}=\mathbf{0}$, forming chains that the "1" entries link together.

## 2. Why does it exist?

Jordan form is the complete structural classification of a linear map. It explains polynomial growth terms like $t^ke^{\lambda t}$ in solutions of ODEs and $k\lambda^{k-1}$ in matrix powers, and shows how defective matrices behave. It is mostly theoretical: it is numerically unstable (tiny perturbations destroy blocks), so computations use Schur instead.

## 3. When should I use it?

- Understanding long-term behavior of $A^k$ and $e^{tA}$ for defective matrices.
- Characterizing minimal polynomials and similarity classes.
- Theory of linear dynamical systems (resonance, repeated roots).
- Recognizing when diagonalization fails.

## 4. How does it work?

**Example**: $A=\begin{pmatrix}1&1\\0&1\end{pmatrix}$ is already a single $2\times2$ Jordan block with $\lambda=1$. $A^k=\begin{pmatrix}1&k\\0&1\end{pmatrix}$: linear growth, impossible for a diagonalizable matrix with $|\lambda|=1$.

**General power formula**: for a Jordan block $J=\lambda I+N$ ($N$ nilpotent), $J^k=\sum_j\binom kj\lambda^{k-j}N^j$; $e^{tJ}=e^{\lambda t}\sum_jt^jN^j/j!$.

**Data**: number of blocks for eigenvalue $\lambda$ = geometric multiplicity; sum of block sizes = algebraic multiplicity; largest block size = multiplicity in the minimal polynomial.

## 5. Syntax, rules and mathematics

- Always exists over $\mathbb{C}$; unique up to block order.
- $A$ diagonalizable iff all Jordan blocks are $1\times1$.
- $\operatorname{tr}A=\sum\lambda_i$, $\det A=\prod\lambda_i$ still hold.
- Generalized eigenspace $\mathcal{N}((A-\lambda I)^m)$ has dimension equal to algebraic multiplicity.
- Minimal polynomial $=\prod(x-\lambda_i)^{s_i}$, $s_i$ = largest block size.
- Cayley-Hamilton consistent: characteristic polynomial annihilates $A$.
- Perturbation sensitivity: an $s\times s$ block perturbed by $\varepsilon$ moves eigenvalues by $\sim\varepsilon^{1/s}$.

**SymPy**: `Matrix.jordan_form()` returns `(P, J)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Use exact arithmetic (`sympy`); floating-point Jordan decomposition is ill-posed. For numerics use Schur and pseudospectra.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

M = sp.Matrix([[5, 4, 2, 1], [0, 1, -1, -1], [-1, -1, 3, 0], [1, 1, -1, 2]])
P, J = M.jordan_form()
print("J =\n", J)
print("M = P J P^-1:", sp.simplify(P * J * P.inv() - M) == sp.zeros(4, 4))

# a defective example: powers show linear growth
A = sp.Matrix([[2, 1], [0, 2]])
k = sp.symbols('k', positive=True, integer=True)
print("A^5 =", A ** 5, "| formula [[2^5, 5*2^4],[0,2^5]]:", sp.Matrix([[32, 80], [0, 32]]) == A ** 5)

# generalized eigenvectors: (A - 2I)^2 v = 0 but (A - 2I) v != 0
N = A - 2 * sp.eye(2)
print("N^2 =", N ** 2, "| nullspace of N:", N.nullspace(), "| nullspace of N^2:", (N ** 2).nullspace())

# eigenvalue sensitivity: perturb a Jordan block
eps = 1e-12
Jb = np.array([[1.0, 1.0], [0.0, 1.0]]); Jp = Jb + np.array([[0.0, 0.0], [eps, 0.0]])
print("eigenvalue shift:", np.abs(np.linalg.eigvals(Jp) - 1).max(), "| expected ~sqrt(eps) =", np.sqrt(eps))

# matrix exponential of a Jordan block produces t*e^{lambda t}
t = 0.7
from scipy.linalg import expm
print("expm(tA)[0,1]:", expm(t * np.array([[2.0, 1.0], [0.0, 2.0]]))[0, 1].round(6), "| t e^{2t}:", (t * np.exp(2 * t)).round(6))

# diagonalizability check via block sizes
print("diagonalizable?", A.is_diagonalizable(), "|", sp.Matrix([[2, 0], [0, 3]]).is_diagonalizable())
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Trying to compute Jordan forms numerically with floating-point.
- Assuming a repeated eigenvalue implies a Jordan block (it may be diagonalizable, e.g. $I$).
- Forgetting the superdiagonal ones.
- Mixing up geometric vs algebraic multiplicity when counting blocks.
- Using the Jordan form for conditioning-sensitive tasks.

## 9. Edge cases

- Identity and scalar multiples: all blocks $1\times1$.
- Nilpotent matrices: single eigenvalue 0 with nontrivial blocks.
- Real matrices with complex eigenvalues need complex Jordan form (or a real Jordan form with $2\times2$ rotation-scaling blocks).
- Tiny perturbations typically make matrices diagonalizable (generic matrices are diagonalizable).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/60 - Diagonalization|Diagonalization]] — diagonalizable matrices are the case of $1\times1$ blocks
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/58 - Characteristic Polynomial|Characteristic Polynomial]] — multiplicities from the characteristic polynomial
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/67 - Schur Decomposition|Schur Decomposition]] — Schur form is the numerically stable alternative
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition fails for defective matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — generalized eigenvectors extend eigenvectors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]] — iterations on defective matrices converge slowly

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/67 - Schur Decomposition|Schur Decomposition]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/69 - Pseudoinverse|Pseudoinverse]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
