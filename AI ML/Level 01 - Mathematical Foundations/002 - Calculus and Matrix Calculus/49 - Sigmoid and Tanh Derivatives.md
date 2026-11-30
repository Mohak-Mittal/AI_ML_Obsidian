---
title: "Sigmoid and Tanh Derivatives"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Sigmoid and Tanh Derivatives

## 1. What is it?

The **logistic sigmoid** $\sigma(x)=\dfrac1{1+e^{-x}}$ maps $\mathbb{R}\to(0,1)$; the **hyperbolic tangent** $\tanh x=\dfrac{e^x-e^{-x}}{e^x+e^{-x}}$ maps $\mathbb{R}\to(-1,1)$. They are related by $\tanh x=2\sigma(2x)-1$. Their derivatives are expressed through their own values: $\sigma'(x)=\sigma(x)(1-\sigma(x))$ and $\tanh'(x)=1-\tanh^2(x)$, which makes backpropagation cheap (reuse the forward output).

Max derivatives: $\sigma'(0)=\tfrac14$, $\tanh'(0)=1$; both decay to 0 as $|x|\to\infty$ (saturation).

## 2. Why does it exist?

Sigmoid models probabilities (logistic regression, gates in LSTM/GRU, binary outputs), tanh is a centered activation in RNNs and a squashing function in bounded outputs/policies. Their saturating derivatives explain **vanishing gradients** and motivated ReLU-family activations, careful initialization (Xavier) and normalization. Stable implementations of $\log\sigma$ (log-sigmoid) and binary cross-entropy are essential.

## 3. When should I use it?

- Logistic regression, binary classification outputs, gates.
- Gradient analysis of deep/recurrent networks (saturation, vanishing gradients).
- Stable binary cross-entropy from logits.
- Related activations: softplus (integral of sigmoid), swish ($x\sigma(x)$), GELU.

## 4. How does it work?

**Derivations**: $\sigma=(1+e^{-x})^{-1}$; $\sigma'=e^{-x}(1+e^{-x})^{-2}=\sigma\cdot\frac{e^{-x}}{1+e^{-x}}=\sigma(1-\sigma)$. For $\tanh$: quotient rule gives $\tanh'=1-\tanh^2$.

**Logistic loss gradient**: BCE with logit $z$ and label $y$: $L=-y\log\sigma(z)-(1-y)\log(1-\sigma(z))=\operatorname{softplus}(z)-yz$, $\partial L/\partial z=\sigma(z)-y$ (the sigmoid's derivative cancels).

**Higher derivatives**: $\sigma''=\sigma(1-\sigma)(1-2\sigma)$; $\tanh''=-2\tanh(1-\tanh^2)$.

**Vanishing gradients**: backprop multiplies by $\sigma'\le\tfrac14$ per layer, so depth $L$ shrinks signals like $(1/4)^L$ for sigmoid networks; tanh helps ($\le1$) but still saturates. Remedies: ReLU/GELU, residual connections, normalization, orthogonal initialization.

**Gates** in LSTM: $\mathbf{c}_t=\mathbf{f}_t\circ\mathbf{c}_{t-1}+\mathbf{i}_t\circ\tilde{\mathbf{c}}$, $\mathbf{f}=\sigma(\cdot)$; $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}\approx\mathbf{f}_t$ gives a controllable gradient highway.

**Stable forms**: $\log\sigma(x)=-\operatorname{softplus}(-x)=-\log(1+e^{-x})$; implement with `logaddexp(0, -x)`.

## 5. Syntax, rules and mathematics

- $\sigma(-x)=1-\sigma(x)$; $\sigma^{-1}(p)=\log\frac p{1-p}$ (logit).
- $\tanh x=2\sigma(2x)-1$; $\tanh$ is odd, $\sigma-\tfrac12$ is odd.
- $\sigma'=\sigma(1-\sigma)\in(0,\tfrac14]$; $\tanh'=1-\tanh^2\in(0,1]$.
- $\int\sigma=\operatorname{softplus}$; $\frac d{dx}\log\sigma(x)=1-\sigma(x)$; $\frac d{dx}\log\cosh x=\tanh x$.
- Lipschitz constants: $\sigma$ is $\tfrac14$-Lipschitz, $\tanh$ is 1-Lipschitz.
- Series: $\sigma(x)=\tfrac12+\tfrac x4-\tfrac{x^3}{48}+\dots$; $\tanh x=x-\tfrac{x^3}3+\dots$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.special.expit/logit`, `np.tanh`, `np.logaddexp(0, -x)`; PyTorch `F.logsigmoid`, `BCEWithLogitsLoss` (combines sigmoid and BCE stably).

## 7. My practical examples

```python
import numpy as np
from scipy.special import expit, logit

sig = expit; xs = np.linspace(-8, 8, 9); h = 1e-6
dnum = lambda f, x: (f(x + h) - f(x - h)) / (2 * h)
print("sigma' = sigma(1-sigma):", np.allclose(dnum(sig, xs), sig(xs) * (1 - sig(xs)), atol=1e-8))
print("tanh'  = 1 - tanh^2    :", np.allclose(dnum(np.tanh, xs), 1 - np.tanh(xs) ** 2, atol=1e-8))
print("tanh x = 2 sigma(2x) - 1:", np.allclose(np.tanh(xs), 2 * sig(2 * xs) - 1))
print("max sigma' =", np.round(sig(0.0) * (1 - sig(0.0)), 4), "| max tanh' =", np.round(1 - np.tanh(0.0) ** 2, 4))
print("second derivatives:", np.allclose(dnum(lambda x: sig(x) * (1 - sig(x)), xs), sig(xs) * (1 - sig(xs)) * (1 - 2 * sig(xs)), atol=1e-8))

# saturation: derivative at large |x|
print("sigma'(±10):", np.round(sig(10.0) * (1 - sig(10.0)), 8), "| tanh'(±5):", np.round(1 - np.tanh(5.0) ** 2, 8))

# vanishing gradients through depth
rng = np.random.default_rng(0)
def grad_through(depth, act, dact, width=50, scale=1.0):
    x = rng.normal(size=width); g = np.eye(width)
    for _ in range(depth):
        W = rng.normal(size=(width, width)) * scale / np.sqrt(width); z = W @ x; g = np.diag(dact(z)) @ W @ g; x = act(z)
    return np.linalg.norm(g, 2)
for depth in (5, 20, 40):
    print(f"depth {depth:>2}: sigmoid Jacobian norm {grad_through(depth, sig, lambda z: sig(z) * (1 - sig(z))):.1e} | tanh {grad_through(depth, np.tanh, lambda z: 1 - np.tanh(z) ** 2):.1e} | relu {grad_through(depth, lambda z: np.maximum(z, 0), lambda z: (z > 0) * 1.0, scale=np.sqrt(2)):.1e}")

# BCE gradient: sigma(z) - y, and the stable logit form
z = np.array([-30.0, -2.0, 0.0, 2.0, 30.0]); y = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
bce_naive = lambda zz: -(y * np.log(sig(zz)) + (1 - y) * np.log(1 - sig(zz)))
bce_stable = lambda zz: np.logaddexp(0, zz) - y * zz
with np.errstate(all='ignore'): print("naive BCE :", bce_naive(z))
print("stable BCE:", bce_stable(z))
grad_num = np.array([(bce_stable(z + h * e)[i] - bce_stable(z - h * e)[i]) / (2 * h) for i, e in enumerate(np.eye(5))])
print("dL/dz = sigma(z) - y:", np.allclose(grad_num, sig(z) - y, atol=1e-6))

# log-sigmoid derivative 1 - sigma; softplus is the integral of the sigmoid
logsig = lambda x: -np.logaddexp(0, -x)
print("d log sigma = 1 - sigma:", np.allclose(dnum(logsig, xs), 1 - sig(xs), atol=1e-8))
from scipy.integrate import quad
print("∫_(-inf)^3 sigma = softplus(3):", np.round(quad(sig, -50, 3)[0], 6), np.round(np.logaddexp(0, 3), 6))

# LSTM forget gate as a gradient highway: product of gates over time
f = 0.98; T = 100; print("gradient factor after", T, "steps: forget gate 0.98 ->", np.round(f ** T, 4), "| plain tanh RNN (|h'|~0.5) ->", f"{0.5 ** T:.1e}")

# logit is the inverse; log-odds linearity in logistic regression
p = np.array([0.1, 0.5, 0.9]); print("logit(sigma(x)) = x:", np.allclose(logit(sig(xs)), xs), "| log-odds of p:", np.round(logit(p), 4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `np.log(sigmoid(x))` (underflow to $-\infty$); use `logaddexp`/`log_sigmoid`.
- Applying sigmoid then BCE loss separately (use the fused with-logits version).
- Initializing weights so pre-activations land in the saturated region.
- Using sigmoid hidden layers in deep networks (vanishing gradients).
- Forgetting that tanh outputs are centered but sigmoid outputs are not (affects bias in the next layer).

## 9. Edge cases

- Saturated units have near-zero gradients (dead-like behaviour).
- $\sigma(x)$ rounds to exactly 1 for $x\gtrsim37$ in float64 (and ~17 in float32), breaking $\log(1-\sigma)$.
- Gradients $\sigma'$ computed from rounded outputs lose accuracy near saturation.
- Quantization/float16 reduces the usable range of inputs.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/48 - Softmax and Log-Sum-Exp Derivatives|Softmax and Log-Sum-Exp Derivatives]] — softmax generalizes the sigmoid
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/46 - Special Functions|Special Functions]] — special-function context
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/04 - Chain Rule|Chain Rule]] — chain rule through activations
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]] — Taylor expansions of $\sigma$ and $\tanh$
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/44 - Smoothness and Lipschitz Continuity|Smoothness and Lipschitz Continuity]] — Lipschitz constants of activations
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]] — backprop through saturating units
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]] — numerically stable log-sigmoid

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/48 - Softmax and Log-Sum-Exp Derivatives|Softmax and Log-Sum-Exp Derivatives]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/50 - Calculus of Variations|Calculus of Variations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
