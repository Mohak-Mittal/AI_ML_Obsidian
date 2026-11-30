---
title: "Matrix Calculus Notation"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Matrix Calculus Notation

## 1. What is it?

**Matrix calculus notation** is the set of conventions for writing derivatives when inputs and outputs are scalars, vectors or matrices. The central issue is **layout**: given $\mathbf{y}\in\mathbb{R}^m$, $\mathbf{x}\in\mathbb{R}^n$, is $\partial\mathbf{y}/\partial\mathbf{x}$ an $m\times n$ matrix (**numerator layout**, the Jacobian) or $n\times m$ (**denominator layout**)? For a scalar $f$ and vector $\mathbf{x}$: the gradient $\nabla f$ is a column ($n\times1$, denominator layout) while $\partial f/\partial\mathbf{x}^\top$ is a row ($1\times n$, numerator layout). For a scalar $f$ and matrix $X$: $\partial f/\partial X$ has the same shape as $X$ (the convention used in deep learning).

The **differential** approach avoids layout confusion: write $df$ in terms of $dX$ and match to $\operatorname{tr}(G^\top dX)$ to read off $\nabla_Xf=G$.

## 2. Why does it exist?

Misaligned conventions cause transposed gradients, shape bugs, and incorrect backward passes. Papers and libraries differ, so fluency in both layouts and a reliable method (differentials with the trace identity) are essential for reading research and writing custom gradients.

## 3. When should I use it?

- Reading ML papers and textbooks (which use different layouts).
- Deriving backward passes with correct shapes.
- Checking shape consistency in code.
- Translating between vectorized (Kronecker) and matrix forms.

## 4. How does it work?

**Layout table** ($\mathbf{y}\in\mathbb{R}^m,\mathbf{x}\in\mathbb{R}^n$):
| Object | Numerator layout | Denominator layout |
|---|---|---|
| $\partial f/\partial\mathbf{x}$ ($f$ scalar) | $1\times n$ row | $n\times1$ column (gradient) |
| $\partial\mathbf{y}/\partial\mathbf{x}$ | $m\times n$ (Jacobian) | $n\times m$ (transpose) |
| $\partial f/\partial X$ ($X$: $p\times q$) | $q\times p$ | $p\times q$ |

**Deep-learning convention**: $\nabla_Xf$ has the shape of $X$; Jacobians use numerator layout; backprop passes $\partial L/\partial(\cdot)$ with the shape of the quantity.

**Differential method**: (1) compute $df$ using $d(AB)=dA\,B+A\,dB$, $d(\operatorname{tr}X)=\operatorname{tr}dX$, $d(X^{-1})=-X^{-1}dXX^{-1}$, $d\log\det X=\operatorname{tr}(X^{-1}dX)$; (2) cyclically permute inside the trace to isolate $dX$: $df=\operatorname{tr}(G^\top dX)$; (3) $\nabla_Xf=G$.

**Vectorization**: $\operatorname{vec}(AXB)=(B^\top\otimes A)\operatorname{vec}(X)$ (column-stacking).

**Special derivatives**: $\partial\mathbf{x}/\partial\mathbf{x}=I$; $\partial A\mathbf{x}/\partial\mathbf{x}=A$; $\partial\mathbf{x}^\top A/\partial\mathbf{x}=A^\top$ (denominator layout).

## 5. Syntax, rules and mathematics

- $d(AXB)=A\,dX\,B$; $d(X^\top)=(dX)^\top$; $d(X\circ Y)=dX\circ Y+X\circ dY$.
- $\operatorname{tr}(AB)=\operatorname{tr}(BA)$; $\operatorname{tr}(A)=\operatorname{tr}(A^\top)$; $\operatorname{tr}(A^\top B)=\langle A,B\rangle_F$.
- If $df=\operatorname{tr}(G^\top dX)$ then $\nabla_Xf=G$; if $df=\mathbf{g}^\top d\mathbf{x}$ then $\nabla f=\mathbf{g}$.
- Chain rule for the differential: substitute $dY=(\partial Y/\partial X)[dX]$ and continue.
- Vec identities: $\operatorname{vec}(AB)=(I\otimes A)\operatorname{vec}(B)$; $\operatorname{vec}(\mathbf{a}\mathbf{b}^\top)=\mathbf{b}\otimes\mathbf{a}$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Checks: `grad.shape == param.shape`; verify with finite differences along random directions (directional derivative equals $\langle\nabla f,D\rangle$).

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
def num_grad_matrix(f, X, h=1e-6):
    G = np.zeros_like(X)
    for idx in np.ndindex(*X.shape):
        E = np.zeros_like(X); E[idx] = h; G[idx] = (f(X + E) - f(X - E)) / (2 * h)
    return G

# differential method examples (gradient has the shape of X)
A = rng.normal(size=(4, 3)); B = rng.normal(size=(3, 4)); X = rng.normal(size=(3, 3)); S = X @ X.T + np.eye(3)
cases = {
    "tr(AX)":           (lambda M: np.trace(A[:3] @ M), lambda M: A[:3].T),
    "tr(X^T X)":        (lambda M: np.trace(M.T @ M), lambda M: 2 * M),
    "tr(A X B)":        (lambda M: np.trace(A @ M @ B), lambda M: A.T @ B.T),
    "||AX - C||_F^2":   (lambda M: np.sum((A @ M - np.ones((4, 3))) ** 2), lambda M: 2 * A.T @ (A @ M - np.ones((4, 3)))),
    "log det X":        (lambda M: np.linalg.slogdet(M)[1], lambda M: np.linalg.inv(M).T),
    "a^T X b":          (lambda M: np.ones(3) @ M @ np.arange(3.0), lambda M: np.outer(np.ones(3), np.arange(3.0))),
    "tr(X^-1 S)":       (lambda M: np.trace(np.linalg.solve(M, S)), lambda M: -np.linalg.inv(M).T @ S.T @ np.linalg.inv(M).T),
}
for name, (f, g) in cases.items():
    print(f"{name:>15}: shape {g(X).shape}, max error {np.abs(num_grad_matrix(f, X) - g(X)).max():.2e}")

# vec identity (column-stacking): vec(A X B) = (B^T ⊗ A) vec(X)
vec = lambda M: M.flatten(order='F'); Xr = rng.normal(size=(3, 3))
print("vec identity:", np.allclose(vec(A @ Xr @ B), np.kron(B.T, A) @ vec(Xr)))

# layout: Jacobian (numerator) vs gradient (denominator) for scalar f(x) = x^T M x
M = rng.normal(size=(4, 4)); xv = rng.normal(size=4)
grad_col = (M + M.T) @ xv; jac_row = grad_col[None, :]
print("gradient shape", grad_col.shape, "| Jacobian shape", jac_row.shape)

# backprop shapes for Y = X W + b with L = sum(Y^2)/2
Xb = rng.normal(size=(5, 3)); Wm = rng.normal(size=(3, 2)); bb = rng.normal(size=2)
Y = Xb @ Wm + bb; dY = Y                      # dL/dY
dW, dX, db = Xb.T @ dY, dY @ Wm.T, dY.sum(0)
print("dW", dW.shape, "dX", dX.shape, "db", db.shape)
Lf = lambda Wn: 0.5 * np.sum((Xb @ Wn + bb) ** 2)
print("dW matches numeric:", np.abs(dW - num_grad_matrix(Lf, Wm)).max() < 1e-6)

# directional-derivative check: <grad, D> equals the derivative along direction D
D = rng.normal(size=X.shape); f, g = cases["tr(A X B)"]
print("directional check:", np.isclose((f(X + 1e-6 * D) - f(X - 1e-6 * D)) / 2e-6, np.sum(g(X) * D), atol=1e-6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mixing numerator and denominator layout between sources.
- Transposed gradients (e.g. $A$ vs $A^\top$) from sloppy trace manipulations.
- Using row-major vec identities with column-major formulas.
- Forgetting that $\operatorname{tr}(ABC)\ne\operatorname{tr}(BAC)$ (only cyclic permutations are allowed).
- Not checking that the gradient has the parameter's shape.

## 9. Edge cases

- Symmetric-matrix arguments: the gradient w.r.t. a symmetric $X$ should be symmetrized if $X$ is constrained.
- Derivatives w.r.t. complex matrices need Wirtinger calculus.
- Constrained matrices (orthogonal, PSD) require Riemannian gradients.
- Libraries differ: PyTorch/JAX return gradients with the parameter's shape; math texts may transpose.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/21 - Gradient of Scalar Functions|Gradient of Scalar Functions]] — gradients of scalar functions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/22 - Gradient of Vector Functions|Gradient of Vector Functions]] — gradients of vector functions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/24 - Derivatives of Matrix Expressions|Derivatives of Matrix Expressions]] — derivatives of matrix expressions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/25 - Derivative of Trace and Determinant|Derivative of Trace and Determinant]] — trace and determinant derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/26 - Derivative of Matrix Inverse|Derivative of Matrix Inverse]] — derivative of the matrix inverse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/31 - Trace|Trace]] — trace identities
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/43 - Kronecker Product|Kronecker Product]] — Kronecker products in vec identities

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/22 - Gradient of Vector Functions|Gradient of Vector Functions]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/24 - Derivatives of Matrix Expressions|Derivatives of Matrix Expressions]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
