---
title: "Projections"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Projections

## 1. What is it?

The **orthogonal projection** of $\mathbf{b}$ onto a subspace $W$ is the vector $\mathbf{p}\in W$ closest to $\mathbf{b}$; the error $\mathbf{b}-\mathbf{p}$ is orthogonal to $W$. If the columns of $A$ form a basis of $W$, then $\mathbf{p}=P\mathbf{b}$ with the **projection matrix** $P=A(A^\top A)^{-1}A^\top$. Onto a single direction $\mathbf{a}$: $P=\dfrac{\mathbf{a}\mathbf{a}^\top}{\mathbf{a}^\top\mathbf{a}}$.

Intuition: the shadow of $\mathbf{b}$ on $W$ under light shining perpendicular to $W$.

## 2. Why does it exist?

Projection is the geometry of least squares: fitted values $\hat{\mathbf{y}}=P\mathbf{y}$ are the projection of data onto the column space of the features, and the residual is the orthogonal part. PCA projects data onto principal subspaces; Gram-Schmidt subtracts projections; denoising and compression keep only components in a subspace; constrained optimization projects iterates onto feasible sets.

## 3. When should I use it?

- Linear regression (hat matrix $H=X(X^\top X)^{-1}X^\top$).
- PCA reconstruction and dimension reduction.
- Projected gradient methods and Gram-Schmidt.
- Removing a direction (e.g. debiasing embeddings: $\mathbf{x}-(\mathbf{x}\cdot\mathbf{d})\mathbf{d}$).

## 4. How does it work?

Project $\mathbf{b}=(2,3)$ onto $\mathbf{a}=(1,1)$: $\hat x=\dfrac{\mathbf{a}\cdot\mathbf{b}}{\mathbf{a}\cdot\mathbf{a}}=2.5$, so $\mathbf{p}=(2.5,2.5)$ and the error $(-0.5,0.5)\perp\mathbf{a}$.

**Derivation**: minimize $\|\mathbf{b}-A\hat{\mathbf{x}}\|^2$; setting the gradient to zero gives the normal equations $A^\top(\mathbf{b}-A\hat{\mathbf{x}})=0$, hence $\hat{\mathbf{x}}=(A^\top A)^{-1}A^\top\mathbf{b}$ and $\mathbf{p}=A\hat{\mathbf{x}}$.

With an orthonormal basis $Q$: $P=QQ^\top$ (no inverse).

## 5. Syntax, rules and mathematics

- $P^2=P$ (idempotent), $P^\top=P$ (symmetric) $\iff$ orthogonal projection.
- Eigenvalues are 0 or 1; $\operatorname{tr}P=\operatorname{rank}P=\dim W$.
- $I-P$ projects onto $W^\perp$.
- $\|P\mathbf{b}\|\le\|\mathbf{b}\|$; $\|\mathbf{b}\|^2=\|P\mathbf{b}\|^2+\|(I-P)\mathbf{b}\|^2$.
- Hat matrix diagonal $h_{ii}$ is the leverage of observation $i$; $\sum h_{ii}=p$.
- Oblique (non-orthogonal) projections are idempotent but not symmetric.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Prefer `np.linalg.lstsq` or QR to forming $(A^\top A)^{-1}$. With QR: $Q,R=\text{qr}(A)$, $\hat{\mathbf{x}}=R^{-1}Q^\top\mathbf{b}$, $P=QQ^\top$.

## 7. My practical examples

```python
import numpy as np

# projection onto a line
a = np.array([1.0, 1.0]); b = np.array([2.0, 3.0])
p = (a @ b) / (a @ a) * a
print("p:", p, "| error ⟂ a:", np.isclose((b - p) @ a, 0))

# projection matrix onto a plane in R^3
A = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
P = A @ np.linalg.solve(A.T @ A, A.T)
print("idempotent:", np.allclose(P @ P, P), "| symmetric:", np.allclose(P, P.T))
print("eigenvalues:", np.linalg.eigvalsh(P).round(6), "| trace = rank:", np.trace(P).round(6))

b3 = np.array([1.0, 2.0, 4.0])
print("Pythagoras:", np.isclose(b3 @ b3, (P @ b3) @ (P @ b3) + ((np.eye(3) - P) @ b3) @ ((np.eye(3) - P) @ b3)))

# QR-based projection (no normal equations)
Q, _ = np.linalg.qr(A)
print("QQ^T equals P:", np.allclose(Q @ Q.T, P))

# regression hat matrix and leverage
rng = np.random.default_rng(0)
X = np.column_stack([np.ones(20), rng.normal(size=20)]); y = 1 + 2 * X[:, 1] + rng.normal(size=20) * 0.3
H = X @ np.linalg.solve(X.T @ X, X.T)
print("fitted = Hy:", np.allclose(H @ y, X @ np.linalg.lstsq(X, y, rcond=None)[0]), "| sum leverage:", np.trace(H).round(6))

# removing a direction from embeddings
E = rng.normal(size=(5, 4)); d = np.array([1.0, 0, 0, 0])
E_clean = E - np.outer(E @ d, d)
print("component along d after removal:", np.abs(E_clean @ d).max())

# oblique projection: idempotent but not symmetric
O = np.array([[1.0, 1.0], [0.0, 0.0]])
print("oblique idempotent:", np.allclose(O @ O, O), "| symmetric:", np.allclose(O, O.T))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using $A(A^\top A)^{-1}A^\top$ when $A$ lacks full column rank (singular $A^\top A$).
- Forming $P$ explicitly for large $n$ (it is $n\times n$); apply it implicitly.
- Forgetting to divide by $\mathbf{a}^\top\mathbf{a}$ for a non-unit direction.
- Confusing projection onto $W$ with projection onto $W^\perp$.
- Treating any idempotent matrix as an orthogonal projection.

## 9. Edge cases

- Projecting a vector already in $W$ leaves it unchanged; projecting one in $W^\perp$ gives $\mathbf{0}$.
- $P=I$ if $W=\mathbb{R}^n$ and $P=0$ if $W=\{\mathbf{0}\}$.
- Ill-conditioned $A$ makes $(A^\top A)^{-1}$ unstable; use QR or SVD.
- Rank-deficient $A$: use the pseudoinverse $P=AA^+$.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/51 - Orthogonality|Orthogonality]] — orthogonality of the residual
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/52 - Orthonormal Basis|Orthonormal Basis]] — orthonormal bases simplify projections
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/54 - Gram-Schmidt Process|Gram-Schmidt Process]] — Gram-Schmidt repeatedly projects and subtracts
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]] — least squares is projection onto the column space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/71 - Normal Equations|Normal Equations]] — normal equations derive from orthogonality
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/69 - Pseudoinverse|Pseudoinverse]] — pseudoinverse generalizes the projector $AA^+$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — column space is the target subspace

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/52 - Orthonormal Basis|Orthonormal Basis]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/54 - Gram-Schmidt Process|Gram-Schmidt Process]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
