---
title: "Systems of Linear Equations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Systems of Linear Equations

## 1. What is it?

A **system of linear equations** is a collection of linear equations in the same unknowns, which can be written compactly as $A\mathbf{x}=\mathbf{b}$ with $A\in\mathbb{R}^{m\times n}$ (coefficients), $\mathbf{x}\in\mathbb{R}^n$ (unknowns) and $\mathbf{b}\in\mathbb{R}^m$ (right-hand side). A solution is a vector $\mathbf{x}$ satisfying all equations at once.

Intuition (row picture): each equation is a hyperplane; solutions are their intersection. Intuition (column picture): find the combination of the columns of $A$ that produces $\mathbf{b}$.

## 2. Why does it exist?

Linear systems are everywhere: least squares, linear regression, Newton steps, interpolation, PDE discretizations, PageRank, Markov chain stationary distributions, balancing equations. Almost every "fit" in ML reduces to repeatedly solving some linear system.

## 3. When should I use it?

- Solving normal equations or Newton updates.
- Interpolation and curve fitting.
- Network flows, circuits, balancing chemical/economic models.
- Any time you would write $A^{-1}\mathbf{b}$ (do not invert; solve).

## 4. How does it work?

**Three possible outcomes**: no solution (inconsistent), exactly one, or infinitely many. Never exactly two.

**Using rank**: with augmented matrix $[A|\mathbf{b}]$:
- $\operatorname{rank}A<\operatorname{rank}[A|\mathbf{b}]$: no solution.
- $\operatorname{rank}A=\operatorname{rank}[A|\mathbf{b}]=n$: unique solution.
- $\operatorname{rank}A=\operatorname{rank}[A|\mathbf{b}]<n$: infinitely many ($n-r$ free parameters).

**Shapes**: square ($m=n$) usually unique; overdetermined ($m>n$) usually none (use least squares); underdetermined ($m<n$) usually infinitely many (choose min-norm or regularize).

**Example**: $x+y=3,\ x-y=1\Rightarrow(2,1)$.

## 5. Syntax, rules and mathematics

- Homogeneous system $A\mathbf{x}=\mathbf{0}$ always has the trivial solution; nontrivial iff $\mathcal{N}(A)\neq\{\mathbf{0}\}$.
- General solution $=$ particular $+$ homogeneous.
- Cramer's rule: $x_i=\det A_i/\det A$ (theory only; $O(n\cdot n!)$ if naive).
- Square nonsingular: $\mathbf{x}=A^{-1}\mathbf{b}$.
- Cost: LU is $\tfrac23n^3$ flops; each extra RHS costs $O(n^2)$.
- Least squares: $A^\top A\mathbf{x}=A^\top\mathbf{b}$.

**NumPy/SciPy**: `np.linalg.solve`, `np.linalg.lstsq`, `scipy.linalg.solve(..., assume_a='pos')`, `scipy.sparse.linalg.spsolve`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.solve(a, b)` needs square nonsingular `a`; `b` may have multiple columns. `np.linalg.lstsq(a, b, rcond=None)` handles any shape. `scipy.linalg.solve(a, b, assume_a='pos'|'sym'|'gen')` exploits structure.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import solve, null_space

A = np.array([[1.0, 1.0], [1.0, -1.0]]); b = np.array([3.0, 1.0])
print("unique solution:", np.linalg.solve(A, b))

def classify(A, b):
    n = A.shape[1]
    rA = np.linalg.matrix_rank(A); rAb = np.linalg.matrix_rank(np.column_stack([A, b]))
    if rA < rAb: return "no solution"
    return "unique" if rA == n else f"infinite ({n - rA} free parameters)"

print(classify(A, b))
print(classify(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([1.0, 3.0])))     # inconsistent
print(classify(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([1.0, 2.0])))     # infinitely many

# overdetermined: best fit
rng = np.random.default_rng(0)
X = np.column_stack([np.ones(50), rng.normal(size=50)])
y = 2 + 3 * X[:, 1] + 0.1 * rng.normal(size=50)
print("least squares:", np.linalg.lstsq(X, y, rcond=None)[0].round(3))

# underdetermined: min-norm solution
U = rng.normal(size=(2, 4)); c = rng.normal(size=2)
xmn = np.linalg.lstsq(U, c, rcond=None)[0]
print("min-norm residual:", np.linalg.norm(U @ xmn - c).round(10), "| norm:", np.linalg.norm(xmn).round(4))

# multiple right-hand sides and exploiting structure
S = rng.normal(size=(5, 5)); S = S @ S.T + np.eye(5)
B = rng.normal(size=(5, 3))
print("pos-def solve ok:", np.allclose(S @ solve(S, B, assume_a='pos'), B))

# Cramer's rule for a 2x2 (theory)
def cramer(A, b):
    d = np.linalg.det(A)
    return np.array([np.linalg.det(np.column_stack([b if j == i else A[:, j] for j in range(A.shape[1])])) / d for i in range(A.shape[1])])
print("Cramer matches:", np.allclose(cramer(A, b), np.linalg.solve(A, b)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forming `inv(A) @ b` rather than `solve`.
- Believing a system can have exactly two solutions.
- Ignoring conditioning: a tiny change in $\mathbf{b}$ can cause a huge change in $\mathbf{x}$.
- Using `solve` on non-square or singular matrices.
- Using Cramer's rule numerically.
- Not checking consistency with the augmented matrix.

## 9. Edge cases

- Homogeneous systems always have $\mathbf{x}=\mathbf{0}$.
- Inconsistent systems still have a least-squares solution.
- Near-singular systems give meaningless solutions without regularization.
- Large sparse systems need iterative or sparse direct methods.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/37 - Gaussian Elimination|Gaussian Elimination]] — Gaussian elimination solves systems
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/38 - Row Echelon Form|Row Echelon Form]] — row echelon form reveals solvability
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — inverse as a solution formula
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]] — null space gives the freedom in solutions
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]] — least squares for inconsistent systems
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]] — iterative solvers for large systems
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/14 - Matrix-Vector Product Interpretations|Matrix-Vector Product Interpretations]] — the column picture of $A\mathbf{x}$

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/35 - Rank-Nullity Theorem|Rank-Nullity Theorem]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/37 - Gaussian Elimination|Gaussian Elimination]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
