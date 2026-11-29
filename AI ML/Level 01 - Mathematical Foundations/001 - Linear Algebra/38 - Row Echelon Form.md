---
title: "Row Echelon Form"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Row Echelon Form

## 1. What is it?

A matrix is in **row echelon form (REF)** if (1) all zero rows are at the bottom, (2) the leading (first nonzero) entry of each nonzero row, its **pivot**, lies strictly to the right of the pivot above, and (3) entries below each pivot are zero. It is in **reduced row echelon form (RREF)** if additionally every pivot is 1 and is the only nonzero entry in its column. RREF is **unique** for a given matrix; REF is not.

Intuition: REF is the staircase shape that makes back-substitution possible; RREF is the fully simplified shape where you can read the solution (or its parameters) directly.

## 2. Why does it exist?

RREF reveals everything about a matrix: rank (number of pivots), pivot vs free variables, a basis for the column space (pivot columns of the original), the row space (nonzero rows), the null space (from free variables), and consistency of systems. It is the standard hand-calculation tool of linear algebra.

## 3. When should I use it?

- Determining rank and independence of vectors.
- Writing the complete solution set of a system.
- Computing bases of the four subspaces.
- Checking consistency using the augmented matrix.

## 4. How does it work?

Example: $A=\begin{pmatrix}1&2&1&3\\2&4&0&2\\1&2&2&5\end{pmatrix}$.
RREF: $\begin{pmatrix}1&2&0&1\\0&0&1&2\\0&0&0&0\end{pmatrix}$. Pivot columns 1 and 3 so rank 2; free variables $x_2,x_4$. For $A\mathbf{x}=\mathbf{0}$: $x_1=-2x_2-x_4$, $x_3=-2x_4$, giving a 2-dimensional null space with basis $(-2,1,0,0)$ and $(-1,0,-2,1)$.

**For augmented systems**: a row like $[0\ 0\ 0\,|\,c]$ with $c\neq0$ means inconsistent.

## 5. Syntax, rules and mathematics

- RREF is unique (the same for any elimination sequence).
- $\operatorname{rank}=\#$pivots; nullity $=\#$free variables.
- Pivot columns of the **original** $A$ form a basis for $\mathcal{C}(A)$.
- Row operations preserve the row space and the null space but not the column space.
- $A$ is invertible iff RREF$(A)=I$.
- $\text{RREF}([A|I])=[I|A^{-1}]$.

**SymPy**: `Matrix.rref()` returns `(rref_matrix, pivot_columns)`; exact rational arithmetic.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Use `sympy` for exact RREF (floating-point RREF is fragile). In NumPy you can implement with tolerance. `scipy.linalg.lu` gives a REF-like $U$ (row-swapped).

## 7. My practical examples

```python
import numpy as np
import sympy as sp

A = sp.Matrix([[1, 2, 1, 3], [2, 4, 0, 2], [1, 2, 2, 5]])
R, pivots = A.rref()
print("RREF:\n", R, "\npivot columns:", pivots)
print("rank:", len(pivots), "| nullity:", A.shape[1] - len(pivots))
print("null space basis:", [list(v) for v in A.nullspace()])
print("column space basis (original cols):", [list(A[:, j]) for j in pivots])
print("row space basis:", [list(r) for r in A.rowspace()])

# consistency check with the augmented matrix
b = sp.Matrix([1, 2, 7])
Rb, pb = A.row_join(b).rref()
print("augmented pivots:", pb, "-> inconsistent" if A.shape[1] in pb else "-> consistent")

# invertibility and inverse via RREF([A|I])
M = sp.Matrix([[2, 1], [5, 3]])
Rm, _ = M.row_join(sp.eye(2)).rref()
print("RREF([M|I]) right half = inverse:", Rm[:, 2:] == M.inv())

# a tolerance-based numeric RREF
def rref_numeric(A, tol=1e-10):
    A = A.astype(float).copy(); r = 0; piv = []
    for c in range(A.shape[1]):
        if r >= A.shape[0]: break
        p = r + np.argmax(np.abs(A[r:, c]))
        if abs(A[p, c]) < tol: continue
        A[[r, p]] = A[[p, r]]; A[r] /= A[r, c]
        for i in range(A.shape[0]):
            if i != r: A[i] -= A[i, c] * A[r]
        piv.append(c); r += 1
    return A, piv
Rn, pn = rref_numeric(np.array(A.tolist(), dtype=float))
print("numeric RREF pivots:", pn, "| matches sympy:", np.allclose(Rn, np.array(R.tolist(), dtype=float)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Reading the column space from the RREF columns instead of the original columns.
- Treating REF as unique.
- Forgetting that dividing a row by a pivot is required for RREF.
- Doing floating-point RREF without tolerance (tiny residuals look like pivots).
- Mixing up pivot variables and free variables.

## 9. Edge cases

- Zero matrix: no pivots, RREF is itself, rank 0.
- Wide matrices always have free variables.
- Near-zero pivots in floating point are the main failure case; prefer SVD/QR-based rank decisions.
- Different pivot orders (row swaps) lead to the same RREF but different intermediate REFs.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/37 - Gaussian Elimination|Gaussian Elimination]] — Gaussian elimination produces REF
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — pivots count the rank
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — pivot columns give the column-space basis
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]] — free variables give the null-space basis
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — consistency of $A\mathbf{x}=\mathbf{b}$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — RREF of $[A|I]$ yields the inverse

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/37 - Gaussian Elimination|Gaussian Elimination]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
