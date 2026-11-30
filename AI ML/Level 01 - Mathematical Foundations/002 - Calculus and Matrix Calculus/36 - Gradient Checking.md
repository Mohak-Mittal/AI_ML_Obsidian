---
title: "Gradient Checking"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Gradient Checking

## 1. What is it?

**Gradient checking** verifies that an analytically computed gradient (a hand-written backward pass or an autodiff pipeline with custom functions) is correct by comparing it with a numerical gradient obtained from finite differences. For parameters $\boldsymbol\theta$ and loss $L$: $\dfrac{\partial L}{\partial\theta_i}\approx\dfrac{L(\boldsymbol\theta+h\mathbf{e}_i)-L(\boldsymbol\theta-h\mathbf{e}_i)}{2h}$. The comparison uses a **relative error** $\dfrac{\|g_{\text{ana}}-g_{\text{num}}\|}{\|g_{\text{ana}}\|+\|g_{\text{num}}\|}$.

Typical thresholds (float64, $h\approx10^{-5}$-$10^{-7}$): $<10^{-7}$ excellent; $10^{-7}$-$10^{-5}$ suspicious but maybe fine; $>10^{-3}$ almost certainly a bug.

## 2. Why does it exist?

Backward-pass bugs are subtle: the network still trains (poorly), so errors hide behind noisy loss curves. A gradient check localizes errors to a layer or parameter and is the standard test for custom layers, new losses, custom autograd functions, implicit/adjoint gradients, and re-implementations of papers. It should be part of every unit test for differentiable code.

## 3. When should I use it?

- Testing custom backward functions/layers/losses.
- Testing adjoint/implicit-differentiation implementations.
- Debugging mismatched gradients after refactors.
- Verifying that gradients flow to the parameters you expect.

## 4. How does it work?

**Checklist**
1. Use **float64** and a small deterministic batch/model.
2. Disable randomness: dropout off, fixed seeds, eval-mode batch norm.
3. Use **central differences** with $h\sim10^{-5}$-$10^{-6}$ (scale with parameter magnitude).
4. Compare using relative error, not absolute.
5. Check *all* parameters (or a random subset for large models); report the worst offenders.
6. Avoid non-differentiable points (ReLU kinks, $|x|$ at 0, max ties).
7. Check once with regularization on and off to separate terms.

**Directional check (scalable)**: pick a random direction $\mathbf{d}$; compare $\nabla L^\top\mathbf{d}$ with $\frac{L(\theta+h\mathbf{d})-L(\theta-h\mathbf{d})}{2h}$ (one extra pair of evaluations regardless of dimension).

**Interpretation**: errors localized to a single layer suggest a bug in that layer's backward; errors everywhere suggest the loss or data flow.

**Second-order check**: compare Hessian-vector products with finite differences of gradients.

## 5. Syntax, rules and mathematics

- Central difference error $\approx\tfrac{h^2}6|L'''|+\varepsilon|L|/h$; best $h\approx\varepsilon^{1/3}\max(1,|\theta|)$.
- Relative error: $\|g_a-g_n\|/\max(\|g_a\|,\|g_n\|,\text{tiny})$ (guard against division by 0).
- For float32 expect only $\sim10^{-3}$ agreement at best.
- Directional derivative equals $\langle\nabla L,\mathbf{d}\rangle$.
- Cost: $2$ forward evaluations per checked coordinate.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Libraries: `torch.autograd.gradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3)` (requires double precision inputs), `torch.autograd.gradgradcheck`, `jax.test_util.check_grads`. Write your own with a few lines of NumPy (below).

## 7. My practical examples

```python
import numpy as np

def grad_check(loss, grad, theta, h=1e-6, n_check=None, seed=0):
    rng = np.random.default_rng(seed); g_ana = grad(theta); idx = np.arange(theta.size)
    if n_check: idx = rng.choice(theta.size, n_check, replace=False)
    g_num = np.zeros(len(idx)); flat = theta.ravel().copy()
    for k, i in enumerate(idx):
        orig = flat[i]; flat[i] = orig + h; lp = loss(flat.reshape(theta.shape)); flat[i] = orig - h; lm = loss(flat.reshape(theta.shape)); flat[i] = orig
        g_num[k] = (lp - lm) / (2 * h)
    ga = g_ana.ravel()[idx]
    return np.linalg.norm(ga - g_num) / max(np.linalg.norm(ga) + np.linalg.norm(g_num), 1e-12)

rng = np.random.default_rng(0)
X = rng.normal(size=(30, 4)); y = (rng.normal(size=30) > 0).astype(float); sig = lambda z: 1 / (1 + np.exp(-z))
loss = lambda w: -np.mean(y * np.log(sig(X @ w)) + (1 - y) * np.log(1 - sig(X @ w))) + 0.01 * w @ w
good = lambda w: X.T @ (sig(X @ w) - y) / len(y) + 0.02 * w
buggy_missing_reg = lambda w: X.T @ (sig(X @ w) - y) / len(y)                 # forgot the regularization term
buggy_scale = lambda w: X.T @ (sig(X @ w) - y)                                  # sum instead of mean
buggy_sign = lambda w: -X.T @ (sig(X @ w) - y) / len(y) + 0.02 * w              # sign error
w0 = rng.normal(size=4)
for name, g in (("correct", good), ("missing L2 term", buggy_missing_reg), ("sum vs mean", buggy_scale), ("sign error", buggy_sign)):
    print(f"{name:>16}: relative error {grad_check(loss, g, w0):.2e}")

# a custom layer: layer normalization backward pass checked (and a wrong version caught)
def ln_forward(x, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True); xh = (x - mu) / np.sqrt(var + eps); return xh, (xh, var, eps)
def ln_backward(dy, cache):
    xh, var, eps = cache; N = xh.shape[-1]
    return (dy - dy.mean(-1, keepdims=True) - xh * (dy * xh).mean(-1, keepdims=True)) / np.sqrt(var + eps)
def ln_backward_wrong(dy, cache):                                                 # forgets the mean/variance paths
    xh, var, eps = cache; return dy / np.sqrt(var + eps)
Xl = rng.normal(size=(3, 6)); C = rng.normal(size=(3, 6))
Lln = lambda xx: np.sum(ln_forward(xx)[0] * C); _, cache = ln_forward(Xl)
print("layer-norm backward  correct :", f"{grad_check(Lln, lambda xx: ln_backward(C, ln_forward(xx)[1]), Xl):.2e}")
print("layer-norm backward  wrong   :", f"{grad_check(Lln, lambda xx: ln_backward_wrong(C, ln_forward(xx)[1]), Xl):.2e}")

# directional check scales to huge parameter counts: only 2 evaluations
big = rng.normal(size=100000); q = rng.uniform(0.5, 2, size=100000); Lb = lambda t: 0.5 * np.sum(q * t * t); gb = lambda t: q * t
d = rng.normal(size=big.size); d /= np.linalg.norm(d); hh = 1e-5
print("directional check:", np.round((Lb(big + hh * d) - Lb(big - hh * d)) / (2 * hh), 6), "vs", np.round(gb(big) @ d, 6))

# step size matters: too small -> round-off, too large -> truncation
for h in (1e-1, 1e-5, 1e-10, 1e-13): print(f"h={h:.0e}: relative error {grad_check(loss, good, w0, h=h):.2e}")

# kinks break checking: ReLU at 0
relu_loss = lambda w: np.maximum(w[0], 0) ** 2 + np.maximum(w[0], 0); relu_grad = lambda w: np.array([(2 * max(w[0], 0) + 1) * (w[0] > 0)])
print("ReLU near the kink (w=1e-7, h=1e-6):", f"{grad_check(relu_loss, relu_grad, np.array([1e-7]), h=1e-6):.2f}", "(false alarm)")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using float32 (errors $\sim10^{-3}$ look like bugs or hide them).
- Leaving dropout/data augmentation on (loss is random).
- Using absolute error with gradients of very different scales.
- Checking only a few "easy" parameters (bugs often hide in specific layers/biases).
- Choosing $h$ that is too small (round-off) or too large (truncation).
- Evaluating near non-differentiable points and misreading the discrepancy.

## 9. Edge cases

- Batch norm in train mode couples samples (the check must treat the whole batch consistently).
- Stochastic layers need fixed random masks during the check.
- Gradient checks can pass for the wrong loss; also test the loss values themselves.
- Very large models: check a random subset or directional derivatives.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/34 - Numerical Differentiation|Numerical Differentiation]] — numerical differentiation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/35 - Finite Differences|Finite Differences]] — finite difference formulas
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]] — reverse-mode implementations being tested
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — VJP rules for custom layers
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/07 - Directional Derivatives|Directional Derivatives]] — directional derivative check
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic gradients are not checked directly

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/35 - Finite Differences|Finite Differences]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/37 - Higher-Order Derivatives|Higher-Order Derivatives]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
