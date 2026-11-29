---
title: "Linear Independence"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Linear Independence

## 1. What is it?

Vectors $\mathbf{v}_1,\dots,\mathbf{v}_k$ are **linearly independent** if the only solution of $c_1\mathbf{v}_1+\dots+c_k\mathbf{v}_k=\mathbf{0}$ is $c_1=\dots=c_k=0$. Otherwise they are **linearly dependent**, meaning at least one vector is a linear combination of the others.

Intuition: independent vectors each contribute a genuinely new direction. Dependent vectors contain redundancy. In $\mathbb{R}^2$ two vectors are independent iff they are not parallel; in $\mathbb{R}^3$ three vectors are independent iff they do not all lie in one plane.

## 2. Why does it exist?

Independence is what makes representations unique and efficient. A basis is an independent spanning set; the rank of a matrix is the largest number of independent columns; invertibility, uniqueness of solutions, and identifiability of regression coefficients all reduce to independence. In ML, linearly dependent features (**multicollinearity**) make $X^\top X$ singular and weights non-unique or unstable.

## 3. When should I use it?

- Detecting redundant features before fitting a linear model.
- Verifying that a set of vectors is a basis.
- Checking that a matrix is invertible (columns independent).
- Choosing non-redundant directions (PCA yields orthogonal, hence independent, components).

## 4. How does it work?

**Test**: place vectors as columns of $A$ ($n\times k$). They are independent iff $A\mathbf{c}=\mathbf{0}$ has only $\mathbf{c}=\mathbf{0}$, i.e. iff $\operatorname{rank}(A)=k$ (equivalently the null space is trivial; for square $A$, iff $\det A\neq0$).

**Example**: $(1,2,3),(4,5,6),(7,8,9)$. Note $(7,8,9)=2(4,5,6)-(1,2,3)$, so dependent; rank is 2, $\det=0$.

**Quick facts**: any set containing $\mathbf{0}$ is dependent; any $k>n$ vectors in $\mathbb{R}^n$ are dependent; two vectors are dependent iff one is a multiple of the other.

## 5. Syntax, rules and mathematics

- Independent $\iff\ker[\mathbf{v}_1\cdots\mathbf{v}_k]=\{\mathbf{0}\}\iff\operatorname{rank}=k$.
- Subsets of independent sets are independent; supersets of dependent sets are dependent.
- Coefficients of a vector in an independent set are **unique**.
- Gram matrix test: vectors are independent iff $G=A^\top A$ is invertible ($\det G>0$).
- Orthogonal nonzero vectors are always independent.
- Condition: smallest singular value $\sigma_{\min}(A)>0$; near zero means nearly dependent.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `np.linalg.matrix_rank(A, tol=None)`: compare with number of columns.
- `np.linalg.svd(A, compute_uv=False)`: singular values; ratio $\sigma_{\max}/\sigma_{\min}$ measures near-dependence.
- `scipy.linalg.null_space(A)`: nonzero output means dependence, and its columns give the dependency relations.
- `sympy.Matrix(A).rref()`: exact pivot columns (an independent subset).

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import null_space
import sympy as sp

A = np.array([[1, 4, 7], [2, 5, 8], [3, 6, 9]], dtype=float)
print("rank:", np.linalg.matrix_rank(A), "of", A.shape[1], "columns")
print("det :", round(np.linalg.det(A), 10))
N = null_space(A)
print("dependency relation (scaled):", (N[:, 0] / N[0, 0]).round(3))   # c1 v1 + c2 v2 + c3 v3 = 0

# exact pivots using sympy (which columns are independent?)
_, pivots = sp.Matrix([[1, 4, 7], [2, 5, 8], [3, 6, 9]]).rref()
print("independent column indices:", pivots)

# multicollinearity in regression
rng = np.random.default_rng(0)
x1 = rng.normal(size=100); x2 = rng.normal(size=100)
X = np.column_stack([x1, x2, 2 * x1 - x2])           # third feature is redundant
print("rank X:", np.linalg.matrix_rank(X), "| cond(X^T X):", np.linalg.cond(X.T @ X))

# nearly dependent columns
X2 = np.column_stack([x1, x2, x1 + 1e-9 * rng.normal(size=100)])
print("rank (default tol):", np.linalg.matrix_rank(X2), "| smallest sv:", np.linalg.svd(X2, compute_uv=False)[-1])

# orthogonal vectors are independent
Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
print("orthonormal columns independent:", np.linalg.matrix_rank(Q) == 4)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Testing independence pairwise only; three vectors can be dependent even if no two are parallel.
- Forgetting that $k>n$ vectors in $\mathbb{R}^n$ are automatically dependent.
- Using `det` to test independence of non-square sets (only for square).
- Believing "not parallel" generalizes beyond 2 vectors.
- Ignoring near-dependence: exact rank says "independent" while the Gram matrix is practically singular.

## 9. Edge cases

- A single nonzero vector is independent; a single zero vector is dependent.
- The empty set is independent by convention.
- Duplicate vectors make a set dependent.
- With noise, true dependence is rarely exact; use SVD and a tolerance, or regularization (ridge) to handle near-collinearity.
- Over a different field independence can change (e.g. $1$ and $i$ are independent over $\mathbb{R}$ but dependent over $\mathbb{C}$).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/06 - Linear Combinations|Linear Combinations]] — dependence means a vector is a combination of the others
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/07 - Span|Span]] — span: independence = no redundant generators
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/09 - Basis and Dimension|Basis and Dimension]] — a basis = independent + spanning
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — rank counts independent columns
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — invertibility needs independent columns
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]] — norms/orthogonality produce independence
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/51 - Orthogonality|Orthogonality]] — orthogonality implies independence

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/07 - Span|Span]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/09 - Basis and Dimension|Basis and Dimension]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
