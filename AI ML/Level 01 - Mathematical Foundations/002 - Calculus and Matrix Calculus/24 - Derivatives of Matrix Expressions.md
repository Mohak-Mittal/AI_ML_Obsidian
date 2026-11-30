---
title: "Derivatives of Matrix Expressions"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Derivatives of Matrix Expressions

## 1. What is it?

**Derivatives of matrix expressions** are the formulas for differentiating functions built from matrix operations (products, transposes, inverses, traces, determinants, Hadamard products, norms) with respect to a matrix or vector argument. The core tool is the differential with the trace trick: $df=\operatorname{tr}(G^\top dX)\Rightarrow\nabla_Xf=G$.

This note is a working catalogue of the results you will use repeatedly: linear regression and ridge in matrix form, multi-output layers, Frobenius-norm losses, quadratic forms, Gaussian likelihoods with respect to $\Sigma$ and $\boldsymbol\mu$, and the standard backward rules for matrix multiplication.

## 2. Why does it exist?

They let you derive closed-form estimators (normal equations, covariance MLE), backward passes of linear and attention layers, and gradients for losses defined on matrices (reconstruction, similarity, Gram matrices). They also expose structure (e.g. gradients that are rank-one outer products) which enables efficient implementation.

## 3. When should I use it?

- Deriving the backward pass of $Y=XW$ and of attention $QK^\top$.
- Closed-form MLE for Gaussian parameters.
- Derivatives of Frobenius-norm reconstruction losses (PCA, autoencoders, matrix factorization).
- Gram/kernel matrix objectives (CKA, orthogonality regularizers $\|W^\top W-I\|_F^2$).

## 4. How does it work?

**Catalogue** (denominator layout; gradient has the shape of the argument; $A,B,C$ constant):
- $\nabla_X\operatorname{tr}(AX)=A^\top$; $\nabla_X\operatorname{tr}(X^\top A)=A$; $\nabla_X\operatorname{tr}(X^\top AX)=(A+A^\top)X$.
- $\nabla_X\|AXB-C\|_F^2=2A^\top(AXB-C)B^\top$.
- $\nabla_X\mathbf{a}^\top X\mathbf{b}=\mathbf{a}\mathbf{b}^\top$.
- $\nabla_{\mathbf{x}}\mathbf{x}^\top A\mathbf{x}=(A+A^\top)\mathbf{x}$.
- Frobenius orthogonality penalty: $\nabla_W\|W^\top W-I\|_F^2=4W(W^\top W-I)$.
- Linear layer backward: $Y=XW$: $\nabla_W=X^\top G_Y$, $\nabla_X=G_YW^\top$.
- Attention scores $S=QK^\top$: $\nabla_Q=G_SK$, $\nabla_K=G_S^\top Q$.

**Gaussian MLE**: $\ell(\boldsymbol\mu,\Sigma)=-\tfrac N2\log\det\Sigma-\tfrac12\sum(\mathbf{x}_i-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf{x}_i-\boldsymbol\mu)$. Setting $\nabla_{\boldsymbol\mu}\ell=0\Rightarrow\hat{\boldsymbol\mu}=\bar{\mathbf{x}}$; $\nabla_{\Sigma^{-1}}\ell=\tfrac N2\Sigma-\tfrac12\sum(\mathbf{x}_i-\boldsymbol\mu)(\mathbf{x}_i-\boldsymbol\mu)^\top=0\Rightarrow\hat\Sigma=\tfrac1N\sum(\mathbf{x}_i-\bar{\mathbf{x}})(\mathbf{x}_i-\bar{\mathbf{x}})^\top$.

**PCA as a derivative problem**: $\min\|X-XVV^\top\|_F^2$ s.t. $V^\top V=I$ yields the top eigenvectors of $X^\top X$.

## 5. Syntax, rules and mathematics

- Product rule for differentials: $d(AXB)=A\,dX\,B$ for constant $A,B$; for variable factors $d(XY)=dX\,Y+X\,dY$.
- $d\|X\|_F^2=2\operatorname{tr}(X^\top dX)$.
- $d(X^\top AX)=dX^\top AX+X^\top A\,dX$.
- $d\operatorname{tr}(f(X))=\operatorname{tr}(f'(X)dX)$ for analytic $f$.
- Hessian of $\tfrac12\|X\mathbf{w}-\mathbf{y}\|^2$: $X^\top X$ (constant).
- Lyapunov/Sylvester structure arises when a variable multiplies on both sides.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Always validate with finite differences on random inputs; use `np.ndindex` over matrix entries. Watch conventions for symmetric parameters (e.g. covariance): the gradient of a function of symmetric $\Sigma$ should be symmetrized.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
def num_grad(f, X, h=1e-6):
    G = np.zeros_like(X)
    for idx in np.ndindex(*X.shape):
        E = np.zeros_like(X); E[idx] = h; G[idx] = (f(X + E) - f(X - E)) / (2 * h)
    return G

A, B, C = rng.normal(size=(4, 3)), rng.normal(size=(5, 6)), rng.normal(size=(4, 6)); X = rng.normal(size=(3, 5))
f1 = lambda M: np.sum((A @ M @ B - C) ** 2); g1 = lambda M: 2 * A.T @ (A @ M @ B - C) @ B.T
print("||AXB - C||_F^2 gradient error:", np.abs(num_grad(f1, X) - g1(X)).max())

Sq = rng.normal(size=(3, 3)); Xs = rng.normal(size=(3, 3))
f2 = lambda M: np.trace(M.T @ Sq @ M); g2 = lambda M: (Sq + Sq.T) @ M
print("tr(X^T A X) gradient error:", np.abs(num_grad(f2, Xs) - g2(Xs)).max())

# orthogonality regularizer
W = rng.normal(size=(6, 4)); f3 = lambda M: np.sum((M.T @ M - np.eye(4)) ** 2); g3 = lambda M: 4 * M @ (M.T @ M - np.eye(4))
print("||W^T W - I||_F^2 gradient error:", np.abs(num_grad(f3, W) - g3(W)).max())

# gradient descent on the orthogonality penalty drives W toward orthonormal columns
Wd = W.copy()
for _ in range(3000): Wd -= 0.02 * g3(Wd)
print("after descent, ||W^T W - I||:", np.round(np.linalg.norm(Wd.T @ Wd - np.eye(4)), 8))

# linear-layer and attention backward rules
Xb, Wl = rng.normal(size=(5, 3)), rng.normal(size=(3, 2)); GY = rng.normal(size=(5, 2))
L = lambda M: np.sum((Xb @ M) * GY)
print("dL/dW = X^T G:", np.abs(num_grad(L, Wl) - Xb.T @ GY).max() < 1e-6)
Q, K = rng.normal(size=(4, 8)), rng.normal(size=(6, 8)); GS = rng.normal(size=(4, 6))
LQ = lambda M: np.sum((M @ K.T) * GS); LK = lambda M: np.sum((Q @ M.T) * GS)
print("attention backward:", np.abs(num_grad(LQ, Q) - GS @ K).max() < 1e-6, np.abs(num_grad(LK, K) - GS.T @ Q).max() < 1e-6)

# Gaussian MLE derived by setting gradients to zero
Xd = rng.multivariate_normal([1.0, -2.0], [[2.0, 0.5], [0.5, 1.0]], size=5000)
mu_hat = Xd.mean(0); Sig_hat = (Xd - mu_hat).T @ (Xd - mu_hat) / len(Xd)
def nll(P, mu):                                 # negative log-likelihood in terms of the precision matrix P
    D = Xd - mu; return 0.5 * np.sum((D @ P) * D) - 0.5 * len(Xd) * np.linalg.slogdet(P)[1]
Pg = num_grad(lambda P: nll(P, mu_hat), np.linalg.inv(Sig_hat))
print("gradient of NLL wrt precision at the MLE ≈ 0:", np.abs(Pg).max() < 1e-3)

# PCA reconstruction loss: top eigenvectors give a smaller error than random orthonormal bases
Xc = Xd - mu_hat; w, V = np.linalg.eigh(Xc.T @ Xc); Vt = V[:, -1:]; Vr = np.linalg.qr(rng.normal(size=(2, 1)))[0]
rec = lambda Vm: np.sum((Xc - Xc @ Vm @ Vm.T) ** 2)
print("PCA reconstruction error vs random direction:", np.round(rec(Vt)), np.round(rec(Vr)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Missing symmetric terms ($A+A^\top$) or transposes.
- Using the wrong side for products: $\nabla_X\operatorname{tr}(AXB)=A^\top B^\top$, not $AB$.
- Treating symmetric parameters as unconstrained (the gradient should be symmetrized).
- Mismatched shapes in backward passes ($X^\top G$ vs $GX^\top$).
- Taking derivatives with respect to $\Sigma$ vs $\Sigma^{-1}$ and mixing the results.

## 9. Edge cases

- Orthogonal/PSD constraints require projected or Riemannian gradients.
- For $\log\det$, the argument must be positive definite or the gradient is meaningless.
- Matrix functions (expm, sqrtm) have derivatives involving Fréchet derivatives, not simple formulas.
- Broadcasting hides batch dimensions; gradients must sum over broadcast axes.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/23 - Matrix Calculus Notation|Matrix Calculus Notation]] — notation and layout conventions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/25 - Derivative of Trace and Determinant|Derivative of Trace and Determinant]] — trace and determinant derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/26 - Derivative of Matrix Inverse|Derivative of Matrix Inverse]] — derivative of the matrix inverse
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — vector-Jacobian products implement these backward rules
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/21 - Gradient of Scalar Functions|Gradient of Scalar Functions]] — scalar-loss gradients
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]] — autodiff applies these rules automatically
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — positive-definite constraints
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/46 - Frobenius Norm|Frobenius Norm]] — Frobenius norm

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/23 - Matrix Calculus Notation|Matrix Calculus Notation]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/25 - Derivative of Trace and Determinant|Derivative of Trace and Determinant]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
