---
title: "Gradient of Scalar Functions"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Gradient of Scalar Functions

## 1. What is it?

The **gradient of a scalar function** $f:\mathbb{R}^n\to\mathbb{R}$ is the vector $\nabla f(\mathbf{x})\in\mathbb{R}^n$ of its partial derivatives; it is the unique vector satisfying $df=\nabla f^\top d\mathbf{x}$. This note collects the techniques and the standard results for computing gradients of the scalar functions that appear as ML losses: linear and quadratic forms, norms, log-determinants, log-sum-exp, cross-entropy, and compositions.

The **differential method** is the most reliable recipe: compute the differential $df$, rewrite it in the form $df=\mathbf{g}^\top d\mathbf{x}$, and read off $\mathbf{g}=\nabla f$.

## 2. Why does it exist?

Scalar-valued losses are what we optimize, so their gradients are the single most-used derivative objects. Deriving them by hand lets you check autodiff, speed up training with fused formulas, and reason about optimization (scaling, conditioning, stationary points).

## 3. When should I use it?

- Deriving gradients of MSE, logistic, cross-entropy and regularized losses.
- Verifying autodiff and implementing custom losses.
- Analysis of stationary points: $\nabla f=0$.
- Preconditioning and natural-gradient derivations.

## 4. How does it work?

**Linear/quadratic**: $\nabla(\mathbf{a}^\top\mathbf{x})=\mathbf{a}$; $\nabla(\mathbf{x}^\top A\mathbf{x})=(A+A^\top)\mathbf{x}$; $\nabla\tfrac12\mathbf{x}^\top A\mathbf{x}-\mathbf{b}^\top\mathbf{x}=A\mathbf{x}-\mathbf{b}$ (symmetric $A$).

**Norms**: $\nabla\|\mathbf{x}\|_2^2=2\mathbf{x}$; $\nabla\|\mathbf{x}\|_2=\mathbf{x}/\|\mathbf{x}\|$; $\nabla\|\mathbf{x}\|_1=\operatorname{sign}(\mathbf{x})$ (subgradient at 0); $\nabla\|\mathbf{x}\|_\infty$: indicator at the largest entry (subgradient).

**Regression**: $L=\tfrac1{2N}\|X\mathbf{w}-\mathbf{y}\|^2\Rightarrow\nabla L=\tfrac1NX^\top(X\mathbf{w}-\mathbf{y})$. Ridge adds $\lambda\mathbf{w}$.

**Logistic regression**: $L=-\frac1N\sum[y\log\sigma(z)+(1-y)\log(1-\sigma(z))]$, $z=\mathbf{w}^\top\mathbf{x}$: $\nabla L=\frac1NX^\top(\sigma(X\mathbf{w})-\mathbf{y})$ (residual-times-features form shared by all GLMs).

**Softmax cross-entropy**: $L=-\log\frac{e^{z_y}}{\sum e^{z_k}}\Rightarrow\partial L/\partial\mathbf{z}=\mathbf{p}-\mathbf{e}_y$.

**Log-determinant**: $\nabla\log\det X=X^{-\top}$ (for matrix argument); $\nabla_{\mathbf{x}}\tfrac12\log\det(A+\mathbf{x}\mathbf{x}^\top)$ via matrix determinant lemma.

**Gaussian log-likelihood**: $\ell=-\tfrac12\log\det\Sigma-\tfrac12(\mathbf{x}-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)$; $\nabla_{\boldsymbol\mu}\ell=\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)$.

## 5. Syntax, rules and mathematics

- Differential: $d(\mathbf{a}^\top\mathbf{x})=\mathbf{a}^\top d\mathbf{x}$; $d(\mathbf{x}^\top A\mathbf{x})=d\mathbf{x}^\top(A+A^\top)\mathbf{x}$.
- Chain rule: $\nabla_{\mathbf{x}}\,\ell(\mathbf{h}(\mathbf{x}))=J_{\mathbf{h}}^\top\nabla\ell$.
- Scaling: $\nabla f(c\mathbf{x})$ for homogeneous $f$ of degree $k$ satisfies $\mathbf{x}^\top\nabla f=kf$ (Euler).
- Gradient of a sum is the sum of gradients; mini-batch average is an unbiased estimator of the full gradient.
- Gradient clipping: $\mathbf{g}\leftarrow\mathbf{g}\min(1,c/\|\mathbf{g}\|)$.
- Convex $f$: stationary point is a global minimizer.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Common implementation checks: shapes match the parameter shape; average vs sum over the batch changes the effective learning rate by $N$; regularization excludes biases (usually).

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
def num_grad(f, v, h=1e-6):
    return np.array([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))])

N, d = 80, 4
X = rng.normal(size=(N, d)); w_true = rng.normal(size=d); w = rng.normal(size=d)
y_reg = X @ w_true + 0.1 * rng.normal(size=N); y_cls = (X @ w_true + rng.normal(size=N) > 0).astype(float)
sig = lambda z: 1 / (1 + np.exp(-z))

losses = {
    "MSE": (lambda w_: 0.5 * np.mean((X @ w_ - y_reg) ** 2), lambda w_: X.T @ (X @ w_ - y_reg) / N),
    "ridge": (lambda w_: 0.5 * np.mean((X @ w_ - y_reg) ** 2) + 0.05 * w_ @ w_, lambda w_: X.T @ (X @ w_ - y_reg) / N + 0.1 * w_),
    "logistic": (lambda w_: -np.mean(y_cls * np.log(sig(X @ w_)) + (1 - y_cls) * np.log(1 - sig(X @ w_))), lambda w_: X.T @ (sig(X @ w_) - y_cls) / N),
    "L2 norm": (lambda w_: np.linalg.norm(w_), lambda w_: w_ / np.linalg.norm(w_)),
    "L1 (smooth pts)": (lambda w_: np.abs(w_).sum(), lambda w_: np.sign(w_)),
}
for name, (f, g) in losses.items():
    print(f"{name:>16}: max |analytic - numeric| = {np.abs(g(w) - num_grad(f, w)).max():.2e}")

# softmax cross-entropy: gradient is p - onehot
K = 5; z = rng.normal(size=K); cls = 2
def ce(zz): m = zz.max(); return -(zz[cls] - m - np.log(np.exp(zz - m).sum()))
p = np.exp(z - z.max()) / np.exp(z - z.max()).sum(); onehot = np.eye(K)[cls]
print("softmax-CE gradient error:", np.abs((p - onehot) - num_grad(ce, z)).max())

# log-determinant gradient and Gaussian log-likelihood gradient
S = rng.normal(size=(3, 3)); S = S @ S.T + np.eye(3)
logdet = lambda m: np.linalg.slogdet(m.reshape(3, 3))[1]
gnum = num_grad(logdet, S.ravel()).reshape(3, 3); print("grad logdet = X^{-T}:", np.allclose(gnum, np.linalg.inv(S).T, atol=1e-6))
mu = rng.normal(size=3); xo = rng.normal(size=3)
ll = lambda m: -0.5 * (xo - m) @ np.linalg.solve(S, xo - m)
print("∇_mu loglik = Σ^-1 (x - mu):", np.allclose(num_grad(ll, mu), np.linalg.solve(S, xo - mu), atol=1e-6))

# Euler's theorem for homogeneous functions: x·∇f = k f  (f degree 2)
quad = lambda v: v @ S @ v; v = rng.normal(size=3)
print("x · grad f = 2 f:", np.isclose(v @ ((S + S.T) @ v), 2 * quad(v)))

# batch mean vs sum: same direction, gradient scale differs by N
g_sum = X.T @ (X @ w - y_reg)
print("sum-gradient is N × mean-gradient:", np.allclose(g_sum, N * losses["MSE"][1](w)))

# gradient clipping by global norm
g = rng.normal(size=100) * 10; c = 5.0; clipped = g * min(1.0, c / np.linalg.norm(g))
print("clipped norm:", np.round(np.linalg.norm(clipped), 4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Missing the symmetric part: $\nabla(\mathbf{x}^\top A\mathbf{x})=(A+A^\top)\mathbf{x}$, not $2A\mathbf{x}$, unless $A$ is symmetric.
- Mean vs sum over the batch (learning-rate scaling).
- Regularizing biases or applying weight decay inconsistently.
- Shape mistakes: gradient must have the same shape as the parameter.
- Differentiating numerically stable formulas incorrectly (use the stable form consistently).
- Forgetting the $\frac12$ convention in quadratic losses.

## 9. Edge cases

- Non-smooth terms ($\ell_1$, hinge, ReLU): subgradients/proximal methods.
- Saturated activations give nearly zero gradients even when the loss is large.
- Constrained parameters (simplex, orthogonal matrices): project or reparameterize.
- Large logits: compute log-softmax stably to avoid inf/nan gradients.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — the gradient defined
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/22 - Gradient of Vector Functions|Gradient of Vector Functions]] — gradients of vector-valued functions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/23 - Matrix Calculus Notation|Matrix Calculus Notation]] — matrix calculus notation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/24 - Derivatives of Matrix Expressions|Derivatives of Matrix Expressions]] — derivatives of matrix expressions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/25 - Derivative of Trace and Determinant|Derivative of Trace and Determinant]] — trace and determinant derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/36 - Gradient Checking|Gradient Checking]] — gradient checking
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/48 - Softmax and Log-Sum-Exp Derivatives|Softmax and Log-Sum-Exp Derivatives]] — softmax and log-sum-exp derivatives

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/20 - Partial Differential Equations Basics|Partial Differential Equations Basics]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/22 - Gradient of Vector Functions|Gradient of Vector Functions]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
