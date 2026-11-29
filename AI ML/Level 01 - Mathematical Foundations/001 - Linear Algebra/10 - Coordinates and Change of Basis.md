---
title: "Coordinates and Change of Basis"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Coordinates and Change of Basis

## 1. What is it?

Once an ordered basis $B=(\mathbf{b}_1,\dots,\mathbf{b}_n)$ is fixed, every vector $\mathbf{v}$ has **coordinates** $[\mathbf{v}]_B=(c_1,\dots,c_n)^\top$ defined by $\mathbf{v}=c_1\mathbf{b}_1+\dots+c_n\mathbf{b}_n$. **Change of basis** is the process of converting coordinates (and matrices) from one basis to another. The same vector (an arrow, or a point) has different coordinates in different bases; the vector itself does not change.

Intuition: coordinates are "how to describe an object using a given ruler". Changing basis is switching rulers (e.g. from kilometres/north-east axes to rotated axes).

## 2. Why does it exist?

Choosing the right basis can turn a hard problem into an easy one. Diagonalizing a matrix is a change of basis to the eigenbasis; PCA is a change of basis to principal axes; the Fourier transform is a change to a frequency basis; whitening changes basis so that features have identity covariance. Understanding $P^{-1}AP$ (similar matrices) is exactly understanding "the same transformation in different coordinates".

## 3. When should I use it?

- Diagonalization: $A=PDP^{-1}$.
- PCA / SVD: rotate data into principal axes.
- Fourier / wavelet transforms in signal processing.
- Moving between coordinate systems in graphics and robotics.
- Representing the same linear map as different matrices (similarity).

## 4. How does it work?

Let $P=[\mathbf{b}_1\cdots\mathbf{b}_n]$ (basis vectors as columns, written in standard coordinates). Then

$$\mathbf{v}=P[\mathbf{v}]_B,\qquad[\mathbf{v}]_B=P^{-1}\mathbf{v}.$$

For a linear map with standard matrix $A$, its matrix in basis $B$ is $[A]_B=P^{-1}AP$.

**Example**: $B=\{(1,1),(1,-1)\}$, $\mathbf{v}=(3,1)$: $P=\begin{pmatrix}1&1\\1&-1\end{pmatrix}$, $[\mathbf{v}]_B=P^{-1}\mathbf{v}=(2,1)$ since $2(1,1)+1(1,-1)=(3,1)$.

**Between two bases $B\to C$**: $[\mathbf{v}]_C=P_C^{-1}P_B[\mathbf{v}]_B$.

## 5. Syntax, rules and mathematics

- Coordinates: $[\mathbf{v}]_B=P_B^{-1}\mathbf{v}$.
- Transition matrix $B\to C$: $P_{C\leftarrow B}=P_C^{-1}P_B$.
- Similarity: $A'=P^{-1}AP$. Similar matrices share eigenvalues, trace, determinant, rank.
- Orthonormal basis ($Q^\top Q=I$): $[\mathbf{v}]_B=Q^\top\mathbf{v}$, no inversion needed and lengths are preserved.
- Coordinates in an orthonormal basis: $c_i=\mathbf{q}_i^\top\mathbf{v}$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `np.linalg.solve(P, v)`: preferred over `inv(P) @ v`.
- `P @ c` converts coordinates back.
- For a matrix: `np.linalg.solve(P, A @ P)` computes $P^{-1}AP$.
- Input/outputs: `P` is $n\times n$ invertible with basis vectors as **columns**.

## 7. My practical examples

```python
import numpy as np

P = np.array([[1.0, 1.0], [1.0, -1.0]])      # basis vectors as columns
v = np.array([3.0, 1.0])
c = np.linalg.solve(P, v)
print("coords in B:", c, "| back to standard:", P @ c)

# the same linear map in a new basis: A' = P^{-1} A P
A = np.array([[2.0, 0.0], [0.0, 4.0]])
A_B = np.linalg.solve(P, A @ P)
print("matrix in basis B:\n", A_B.round(3))
print("same eigenvalues:", np.allclose(np.sort(np.linalg.eigvals(A)), np.sort(np.linalg.eigvals(A_B))))

# diagonalization = change to the eigenbasis
S = np.array([[3.0, 1.0], [1.0, 3.0]])
w, V = np.linalg.eig(S)
print("D = P^{-1} S P =\n", np.linalg.solve(V, S @ V).round(6))

# orthonormal basis: coordinates are dot products, length preserved
theta = np.pi / 6
Q = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
x = np.array([2.0, 1.0])
cx = Q.T @ x
print("coords:", cx, "| |x| =", np.linalg.norm(x), "| |coords| =", np.linalg.norm(cx))

# transition between two bases B -> C
PB = np.array([[1.0, 0], [1, 1]]); PC = np.array([[2.0, 0], [0, 1]])
vB = np.array([1.0, 2.0])
vC = np.linalg.solve(PC, PB @ vB)
print("coords in C:", vC, "| same vector:", np.allclose(PC @ vC, PB @ vB))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Confusing $P$ with $P^{-1}$: $P$ converts *new coordinates to old*, $P^{-1}$ converts *old to new*.
- Treating coordinates as the vector itself.
- Forgetting that basis vectors must be columns (not rows) of $P$.
- Computing `np.linalg.inv(P) @ v` instead of `solve`, losing accuracy.
- Mixing coordinate systems: using a matrix from basis $B$ with coordinates from basis $C$.

## 9. Edge cases

- If $P$ is singular the "basis" is not a basis.
- A non-orthogonal basis can be badly conditioned; coordinates blow up.
- Not every matrix has an eigenbasis (defective matrices need Jordan form).
- Complex eigenbases for real matrices require complex coordinates.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/09 - Basis and Dimension|Basis and Dimension]] — a basis is needed to define coordinates
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/52 - Orthonormal Basis|Orthonormal Basis]] — orthonormal bases make conversion trivial
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition is a change of basis
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/60 - Diagonalization|Diagonalization]] — diagonalization = similarity transform
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]] — a linear map has a different matrix per basis
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/75 - Affine Transformations|Affine Transformations]] — affine maps use change of coordinates
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]] — rotations are orthonormal basis changes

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/09 - Basis and Dimension|Basis and Dimension]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/11 - Matrices|Matrices]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
