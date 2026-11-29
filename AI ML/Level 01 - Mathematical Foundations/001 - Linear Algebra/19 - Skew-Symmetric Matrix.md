---
title: "Skew-Symmetric Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Skew-Symmetric Matrix

## 1. What is it?

A square matrix $A$ is **skew-symmetric** (antisymmetric) if $A^\top=-A$, i.e. $a_{ij}=-a_{ji}$. Consequently all diagonal entries are $0$.

Intuition: skew-symmetric matrices generate **rotations**. In 3-D, $\mathbf{a}\times\mathbf{v}=[\mathbf{a}]_\times\mathbf{v}$ where $[\mathbf{a}]_\times$ is skew-symmetric. Their action is always perpendicular to the input: $\mathbf{x}^\top K\mathbf{x}=0$.

## 2. Why does it exist?

They complete the decomposition $A=\text{sym}+\text{skew}$, drive rotation generators (Lie algebra $\mathfrak{so}(n)$), parameterize orthogonal matrices via the matrix exponential ($e^K$) or Cayley transform, and appear in physics (angular velocity), rotary position embeddings, Hamiltonian dynamics and antisymmetric RNN/ODE parametrizations that keep stability.

## 3. When should I use it?

- Cross-product matrices in 3-D graphics and robotics.
- Generating rotations: $R=\exp(\theta K)$.
- Orthogonal parameterization for RNNs/normalizing flows.
- Splitting matrices into symmetric and skew parts.

## 4. How does it work?

$K=\begin{pmatrix}0&-3&2\\3&0&-1\\-2&1&0\end{pmatrix}$ equals $[\mathbf{a}]_\times$ for $\mathbf{a}=(1,2,3)$.

Facts: odd-dimensional skew matrices are singular (det 0). Eigenvalues are purely imaginary or zero, coming in conjugate pairs $\pm i\omega$. $\exp(K)$ is orthogonal with determinant $+1$.

Cayley transform: $Q=(I-K)(I+K)^{-1}$ is orthogonal for any skew $K$.

## 5. Syntax, rules and mathematics

- $K^\top=-K$; $k_{ii}=0$; $n(n-1)/2$ degrees of freedom.
- $\mathbf{x}^\top K\mathbf{x}=0$ for all $\mathbf{x}$.
- $\det K=0$ if $n$ is odd; $\det K\ge0$ if $n$ even.
- Eigenvalues $\in i\mathbb{R}$.
- $[\mathbf{a}]_\times\mathbf{b}=\mathbf{a}\times\mathbf{b}$, $[\mathbf{a}]_\times^3=-\|\mathbf{a}\|^2[\mathbf{a}]_\times$ for unit-length structure (Rodrigues).
- $e^{K}\in SO(n)$.

**SciPy**: `scipy.linalg.expm(K)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.linalg.expm(K)` computes the matrix exponential. For rotation about unit axis $\mathbf{u}$ by angle $\theta$: `expm(theta * skew(u))`.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import expm

def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

a = np.array([1.0, 2.0, 3.0]); b = np.array([-1.0, 0.5, 2.0])
K = skew(a)
print("K^T = -K:", np.allclose(K.T, -K), "| cross via matrix:", np.allclose(K @ b, np.cross(a, b)))
print("x^T K x:", b @ K @ b)
print("det (odd dim):", np.linalg.det(K).round(12))
print("eigenvalues:", np.linalg.eigvals(K).round(4))

# exponential of a skew matrix is a rotation
u = np.array([0, 0, 1.0]); th = np.pi / 3
R = expm(th * skew(u))
print("R orthogonal:", np.allclose(R.T @ R, np.eye(3)), "| det:", np.linalg.det(R).round(6))
print("rotates e1 to:", R @ np.array([1, 0, 0]))

# Cayley transform
Kc = skew(np.array([0.3, -0.2, 0.5]))
Q = (np.eye(3) - Kc) @ np.linalg.inv(np.eye(3) + Kc)
print("Cayley orthogonal:", np.allclose(Q.T @ Q, np.eye(3)))

# symmetric/skew split of any matrix
M = np.random.default_rng(0).normal(size=(3, 3))
print("split sums back:", np.allclose((M + M.T) / 2 + (M - M.T) / 2, M))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the diagonal must be zero.
- Treating skew matrices as having real eigenvalues.
- Using `exp(K)` elementwise (`np.exp`) instead of the matrix exponential.
- Assuming skew implies invertible (odd dimensions are singular).
- Mixing up the sign convention of the hat/cross-product matrix.

## 9. Edge cases

- $0$ is both symmetric and skew.
- Real skew matrices are normal (commute with their transpose), so diagonalizable over $\mathbb{C}$.
- In 2-D there is only one degree of freedom: $\begin{pmatrix}0&-\theta\\\theta&0\end{pmatrix}$.
- Large $\|K\|$ in Cayley transform can approach singularity ($I+K$ near singular only if $K$ has eigenvalue $i$-ish; real skew gives $\pm i\omega$, so safe).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/15 - Transpose|Transpose]] — defined via the transpose
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/18 - Symmetric Matrix|Symmetric Matrix]] — symmetric counterpart
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — skew generates orthogonal matrices through exp
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/40 - Cross Product|Cross Product]] — cross product as a skew matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]] — rotations come from skew generators
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/22 - Unitary and Hermitian Matrices|Unitary and Hermitian Matrices]] — anti-Hermitian generalization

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/18 - Symmetric Matrix|Symmetric Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/20 - Triangular Matrix|Triangular Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
