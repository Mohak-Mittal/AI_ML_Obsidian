---
title: "Gaussian Elimination"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Gaussian Elimination

## 1. What is it?

**Gaussian elimination** solves $A\mathbf{x}=\mathbf{b}$ by applying elementary row operations to the augmented matrix $[A|\mathbf{b}]$ until $A$ becomes upper triangular (row echelon form), then finishing with back-substitution. The three row operations are: swap two rows, scale a row by a nonzero constant, add a multiple of one row to another. These preserve the solution set. Continuing to reduced form (zeros above pivots too) is **Gauss-Jordan elimination**.

Intuition: use the first equation to eliminate the first variable from all the others, then repeat on the smaller system.

## 2. Why does it exist?

It is the foundation of direct solvers: LU decomposition *is* Gaussian elimination recorded as matrices. It computes determinants, ranks, inverses, null spaces and column spaces. Understanding it explains pivoting, numerical stability and why $O(n^3)$ is the cost of dense linear algebra.

## 3. When should I use it?

- Solving small and medium dense systems.
- Computing rank, determinant, null space, inverse by hand.
- Basis for LU, Cholesky, and many solver libraries (LAPACK `getrf`).
- Teaching the structure of solutions (pivot vs free variables).

## 4. How does it work?

**Algorithm** (with partial pivoting):
1. For column $k=1..n-1$: choose the row $p\ge k$ with largest $|a_{pk}|$; swap it into row $k$.
2. For each row $i>k$: multiplier $\ell_{ik}=a_{ik}/a_{kk}$; row$_i\leftarrow$ row$_i-\ell_{ik}\,$row$_k$.
3. Back-substitute from the last row.

**Worked example**: $2x+y-z=8,\ -3x-y+2z=-11,\ -2x+y+2z=-3$. Eliminate $x$: R2 += 1.5 R1, R3 += R1 gives $0.5y+0.5z=1$ and $2y+z=5$. Eliminate $y$: R3 $-=4\cdot$R2 gives $-z=1$, so $z=-1$. Back-substitute: $y=3$, then $x=2$. (Check with the code below.)

**Cost**: $\tfrac23n^3$ flops; back-substitution is $O(n^2)$.

## 5. Syntax, rules and mathematics

- Elementary row operation $=$ left-multiplication by an elementary matrix $E$.
- $E_k\cdots E_1A=U\Rightarrow A=LU$ with $L=E_1^{-1}\cdots E_k^{-1}$ (multipliers below the diagonal).
- $\det A=(-1)^s\prod u_{ii}$ ($s$ = number of swaps).
- Partial pivoting gives $PA=LU$ and bounds multipliers by 1.
- Growth factor controls stability (worst case $2^{n-1}$ but practically tiny).
- Gauss-Jordan costs $\approx n^3$ and gives $A^{-1}$ when applied to $[A|I]$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Implement with partial pivoting; return the solution, swap count and pivots. Tolerance for "zero pivot" detection (e.g. `1e-12`) determines singular-matrix detection.

## 7. My practical examples

```python
import numpy as np

def gaussian_elimination(A, b, tol=1e-12, verbose=False):
    A = A.astype(float).copy(); b = b.astype(float).copy(); n = len(b); swaps = 0
    for k in range(n - 1):
        p = k + np.argmax(np.abs(A[k:, k]))             # partial pivoting
        if abs(A[p, k]) < tol: raise ValueError("matrix is (numerically) singular")
        if p != k: A[[k, p]], b[[k, p]] = A[[p, k]], b[[p, k]]; swaps += 1
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] -= m * A[k, k:]; b[i] -= m * b[k]
        if verbose: print(f"after column {k}:\n", np.column_stack([A, b]).round(3))
    x = np.zeros(n)                                      # back-substitution
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    det = (-1) ** swaps * np.prod(np.diag(A))
    return x, det

A = np.array([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
b = np.array([8, -11, -3])
x, det = gaussian_elimination(A, b, verbose=True)
print("solution:", x, "| det:", round(det, 6), "| numpy:", np.linalg.solve(A, b), round(np.linalg.det(A), 6))

# why pivoting matters
tiny = np.array([[1e-20, 1.0], [1.0, 1.0]]); rhs = np.array([1.0, 2.0])
naive = np.zeros(2); m = tiny[1, 0] / tiny[0, 0]
y = (rhs[1] - m * rhs[0]) / (tiny[1, 1] - m * tiny[0, 1]); x0 = (rhs[0] - tiny[0, 1] * y) / tiny[0, 0]
print("no pivoting:", (x0, y), "| with pivoting:", gaussian_elimination(tiny, rhs)[0])

# Gauss-Jordan inverse via [A | I]
M = np.array([[2.0, 1.0], [5.0, 3.0]])
aug = np.column_stack([M, np.eye(2)])
for i in range(2):
    aug[i] /= aug[i, i]
    for j in range(2):
        if j != i: aug[j] -= aug[j, i] * aug[i]
print("Gauss-Jordan inverse ok:", np.allclose(aug[:, 2:], np.linalg.inv(M)))

# singular detection
try: gaussian_elimination(np.array([[1, 2], [2, 4]]), np.array([1, 2]))
except ValueError as e: print("detected:", e)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting to swap rows when a pivot is zero, or choosing the first nonzero instead of the largest (unstable).
- Forgetting to apply the same operation to the right-hand side.
- Forgetting the sign change for determinants after swaps.
- Forgetting to scale pivots when doing Gauss-Jordan.
- Dividing by a tiny pivot (catastrophic error growth).

## 9. Edge cases

- Zero pivot with nonzero entries below: needs a row swap.
- Zero column below the diagonal: matrix is singular (free variable).
- Ill-conditioned matrices defeat any elimination order.
- Sparse matrices: ordering controls fill-in.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — solving systems of equations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/38 - Row Echelon Form|Row Echelon Form]] — the echelon form is the output of elimination
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/64 - LU Decomposition|LU Decomposition]] — LU decomposition records the multipliers
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinant from the pivots
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — inverse via Gauss-Jordan
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]] — pivoting and numerical stability
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/20 - Triangular Matrix|Triangular Matrix]] — back-substitution on triangular systems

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/38 - Row Echelon Form|Row Echelon Form]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
