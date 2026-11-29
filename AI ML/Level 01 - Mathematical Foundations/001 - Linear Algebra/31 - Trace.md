---
title: "Trace"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Trace

## 1. What is it?

The **trace** of a square matrix is the sum of its diagonal entries: $\operatorname{tr}(A)=\sum_{i=1}^na_{ii}$. It is a linear map from matrices to scalars and equals the **sum of eigenvalues**.

Intuition: the trace is a basis-independent "total" of a matrix. It measures net stretching (the infinitesimal volume growth rate: $\det e^{tA}=e^{t\operatorname{tr}A}$) and gives an inner product on matrices: $\langle A,B\rangle=\operatorname{tr}(A^\top B)$.

## 2. Why does it exist?

The trace shows up in loss functions, expectations of quadratic forms, matrix derivatives, Frobenius norm ($\|A\|_F^2=\operatorname{tr}(A^\top A)$), PCA (total variance $=\operatorname{tr}\Sigma$), and the "trace trick" for rewriting scalar expressions. The cyclic property is a key tool for matrix calculus.

## 3. When should I use it?

- Total variance of data: $\operatorname{tr}(\Sigma)$.
- Rewriting scalars: $\mathbf{x}^\top A\mathbf{x}=\operatorname{tr}(A\mathbf{x}\mathbf{x}^\top)$.
- Expected value: $\mathbb{E}[\mathbf{x}^\top A\mathbf{x}]=\operatorname{tr}(A\Sigma)+\boldsymbol\mu^\top A\boldsymbol\mu$.
- Hutchinson's stochastic trace estimator for huge matrices.
- Computing Frobenius norms and matrix inner products.

## 4. How does it work?

$\operatorname{tr}\begin{pmatrix}1&2\\3&4\end{pmatrix}=5$. 

**Cyclic property**: $\operatorname{tr}(ABC)=\operatorname{tr}(BCA)=\operatorname{tr}(CAB)$ (but not $\operatorname{tr}(BAC)$ in general). This implies similarity invariance: $\operatorname{tr}(P^{-1}AP)=\operatorname{tr}A$.

**Eigenvalue link**: $\operatorname{tr}A=\sum\lambda_i$ (counting multiplicity), so it is the same in every basis.

## 5. Syntax, rules and mathematics

- Linear: $\operatorname{tr}(A+B)=\operatorname{tr}A+\operatorname{tr}B$, $\operatorname{tr}(cA)=c\operatorname{tr}A$.
- $\operatorname{tr}(A^\top)=\operatorname{tr}A$; $\operatorname{tr}(AB)=\operatorname{tr}(BA)$.
- $\operatorname{tr}(AB)=\sum_{ij}a_{ij}b_{ji}=\operatorname{vec}(A^\top)^\top\operatorname{vec}(B)$.
- $\operatorname{tr}(\mathbf{u}\mathbf{v}^\top)=\mathbf{v}^\top\mathbf{u}$.
- $\|A\|_F^2=\operatorname{tr}(A^\top A)$.
- $\operatorname{tr}(I_n)=n$; trace of a projection $=$ its rank.
- Hutchinson: $\operatorname{tr}A=\mathbb{E}[\mathbf{z}^\top A\mathbf{z}]$ for $\mathbb{E}[\mathbf{z}\mathbf{z}^\top]=I$.
- Derivatives: $\partial\operatorname{tr}(AX)/\partial X=A^\top$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.trace(A, offset=0)`: offset selects another diagonal. For huge implicit matrices use Hutchinson with Rademacher vectors; the variance decreases with more probes.

## 7. My practical examples

```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 4.0]])
print("trace:", np.trace(A), "| sum of eigenvalues:", np.linalg.eigvals(A).sum().real)

rng = np.random.default_rng(0)
B, C = rng.normal(size=(3, 4)), rng.normal(size=(4, 3))
print("tr(BC) = tr(CB):", np.isclose(np.trace(B @ C), np.trace(C @ B)))

M1, M2, M3 = (rng.normal(size=(3, 3)) for _ in range(3))
print("cyclic:", np.isclose(np.trace(M1 @ M2 @ M3), np.trace(M2 @ M3 @ M1)),
      "| non-cyclic differs:", not np.isclose(np.trace(M1 @ M2 @ M3), np.trace(M2 @ M1 @ M3)))

# similarity invariance
P = rng.normal(size=(3, 3)) + 3 * np.eye(3)
print("tr(P^-1 M P) = tr(M):", np.isclose(np.trace(np.linalg.solve(P, M1 @ P)), np.trace(M1)))

# Frobenius norm via trace
print("||A||_F^2 = tr(A^T A):", np.isclose(np.linalg.norm(A) ** 2, np.trace(A.T @ A)))

# total variance
X = rng.normal(size=(1000, 4)) * [1, 2, 3, 4]
S = np.cov(X.T)
print("total variance = sum var:", np.isclose(np.trace(S), X.var(axis=0, ddof=1).sum()))

# quadratic form trick and expectation
x = rng.normal(size=3)
print("x^T A x = tr(A x x^T):", np.isclose(x @ M1 @ x, np.trace(M1 @ np.outer(x, x))))

# Hutchinson trace estimator
n = 200
K = rng.normal(size=(n, n)); K = K @ K.T / n
Z = rng.choice([-1.0, 1.0], size=(n, 500))
est = np.mean(np.einsum('ij,ij->j', Z, K @ Z))
print("true:", np.trace(K).round(2), "| Hutchinson:", est.round(2))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Assuming $\operatorname{tr}(AB)=\operatorname{tr}A\operatorname{tr}B$.
- Assuming $\operatorname{tr}(ABC)=\operatorname{tr}(BAC)$ (only cyclic permutations are allowed).
- Applying the trace to non-square matrices ($AB$ is fine, $A$ alone is not).
- Forgetting trace uses algebraic multiplicity of eigenvalues, including complex pairs.
- Mixing up $\operatorname{tr}(A^\top B)$ and $\operatorname{tr}(AB)$.

## 9. Edge cases

- $\operatorname{tr}(AB-BA)=0$, so $AB-BA$ can never equal $cI$ for $c\neq0$ in finite dimensions.
- Trace of a nilpotent matrix is 0.
- Trace is not affected by off-diagonal entries; very different matrices share the same trace.
- Hutchinson's estimator has high variance when $A$ has large off-diagonals.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinant is the multiplicative invariant
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — trace equals the sum of eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/46 - Frobenius Norm|Frobenius Norm]] — Frobenius norm is $\sqrt{\operatorname{tr}(A^\top A)}$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/12 - Matrix Addition and Scalar Multiplication|Matrix Addition and Scalar Multiplication]] — trace is linear
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — cyclic property relies on matrix products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]] — quadratic forms via the trace trick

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
