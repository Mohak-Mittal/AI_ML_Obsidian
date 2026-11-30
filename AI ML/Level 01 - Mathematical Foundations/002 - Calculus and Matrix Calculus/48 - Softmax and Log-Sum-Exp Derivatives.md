---
title: "Softmax and Log-Sum-Exp Derivatives"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Softmax and Log-Sum-Exp Derivatives

## 1. What is it?

The **softmax** function turns a vector of scores (logits) $\mathbf{z}\in\mathbb{R}^K$ into a probability vector: $p_i=\dfrac{e^{z_i}}{\sum_je^{z_j}}$. The **log-sum-exp** (LSE) is $\operatorname{LSE}(\mathbf{z})=\log\sum_je^{z_j}$, a smooth approximation of $\max_iz_i$ satisfying $\max z\le\operatorname{LSE}(\mathbf{z})\le\max z+\log K$. They are tied together: $\nabla\operatorname{LSE}(\mathbf{z})=\operatorname{softmax}(\mathbf{z})$ and $\log p_i=z_i-\operatorname{LSE}(\mathbf{z})$.

Derivatives: Jacobian of softmax $\dfrac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j)$, i.e. $J=\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$; Hessian of LSE $=\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$ (PSD, so LSE is convex).

## 2. Why does it exist?

Softmax + cross-entropy is the standard classification head; attention weights are softmaxes; LSE appears in log-likelihoods of mixtures, partition functions of energy-based models, Boltzmann policies in RL and contrastive losses (InfoNCE). Their derivatives are the first gradients every ML practitioner derives, and numerically stable implementations (max-shift, log-softmax) are essential to avoid overflow/NaN.

## 3. When should I use it?

- Classification with cross-entropy loss: $\partial L/\partial\mathbf{z}=\mathbf{p}-\mathbf{y}$.
- Attention: gradients through the softmax of scaled dot products.
- Mixture models and EM: $\log\sum_k\pi_k\mathcal{N}_k$ via LSE.
- Temperature-controlled sampling and smooth max/min.

## 4. How does it work?

**Cross-entropy gradient**: $L=-\sum_iy_i\log p_i=-\mathbf{y}^\top\mathbf{z}+\operatorname{LSE}(\mathbf{z})$ (for one-hot or probability $\mathbf{y}$ with $\sum y=1$). $\nabla_{\mathbf{z}}L=-\mathbf{y}+\mathbf{p}$. Hessian $=\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$.

**Softmax VJP** (backprop through the softmax alone): $\bar{\mathbf{z}}=\mathbf{p}\circ(\bar{\mathbf{p}}-\mathbf{p}^\top\bar{\mathbf{p}})$, costing $O(K)$ without forming the Jacobian.

**Stable computation**: $\operatorname{LSE}(\mathbf{z})=m+\log\sum_je^{z_j-m}$ with $m=\max_jz_j$; softmax invariant to adding a constant to all logits, so $J\mathbf{1}=0$ (singular Jacobian).

**Temperature**: $\operatorname{softmax}(\mathbf{z}/\tau)$; $\tau\to0$ gives argmax (one-hot), $\tau\to\infty$ uniform. $\tau\operatorname{LSE}(\mathbf{z}/\tau)\to\max z$.

**Label smoothing** and **focal loss** modify the target/weights but keep the structure $\mathbf{p}-\tilde{\mathbf{y}}$.

**Attention**: $\mathbf{a}=\operatorname{softmax}(\mathbf{s})$ with $\mathbf{s}=K\mathbf{q}/\sqrt d$; $\partial\mathbf{o}/\partial\mathbf{s}$ uses the softmax Jacobian with $\mathbf{o}=V^\top\mathbf{a}$.

## 5. Syntax, rules and mathematics

- $\nabla\operatorname{LSE}=\operatorname{softmax}$; $\nabla^2\operatorname{LSE}=\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top\succeq0$ (convex).
- $\operatorname{LSE}(\mathbf{z}+c\mathbf{1})=\operatorname{LSE}(\mathbf{z})+c$.
- Bounds: $\max_iz_i\le\operatorname{LSE}\le\max_iz_i+\log K$.
- $J_{\text{softmax}}$ is symmetric PSD with null space $\operatorname{span}\{\mathbf{1}\}$; spectral norm $\le\tfrac12$.
- $\log\text{softmax}$ Jacobian: $I-\mathbf{1}\mathbf{p}^\top$.
- LSE is 1-Lipschitz in $\ell_\infty$ (and $\ell_2$ for its gradient bound 1).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.special.logsumexp(a, axis, b=weights)`, `scipy.special.softmax`, `log_softmax`; PyTorch `F.cross_entropy(logits, target)` fuses log-softmax and NLL (do not apply softmax before it).

## 7. My practical examples

```python
import numpy as np
from scipy.special import logsumexp, softmax, log_softmax

rng = np.random.default_rng(0)
def num_grad(f, v, h=1e-6): return np.array([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))])
def num_jac(f, v, h=1e-6): return np.column_stack([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))])

z = rng.normal(size=5); p = softmax(z)
print("grad LSE = softmax:", np.allclose(num_grad(logsumexp, z), p, atol=1e-6))
J = np.diag(p) - np.outer(p, p)
print("softmax Jacobian:", np.allclose(num_jac(softmax, z), J, atol=1e-6), "| J 1 = 0:", np.allclose(J @ np.ones(5), 0), "| max eigenvalue <= 1/2:", np.linalg.eigvalsh(J).max() <= 0.5)
print("Hessian of LSE = J (PSD):", np.allclose(num_jac(lambda v: num_grad(logsumexp, v), z, 1e-4), J, atol=1e-4))

# cross-entropy gradient is p - y
y = np.eye(5)[2]; ce = lambda v: -log_softmax(v)[2]
print("CE gradient:", np.round(num_grad(ce, z), 5), "| p - y:", np.round(p - y, 5))

# softmax VJP without forming the Jacobian
pbar = rng.normal(size=5)
print("VJP formula p∘(g - p·g):", np.allclose(p * (pbar - p @ pbar), J.T @ pbar))

# numerical stability: naive vs stable
big = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(all='ignore'): naive = np.log(np.exp(big).sum())
stable = big.max() + np.log(np.exp(big - big.max()).sum())
print("naive LSE:", naive, "| stable:", np.round(stable, 4), "| scipy:", np.round(logsumexp(big), 4))
print("log-softmax of extreme logits:", np.round(log_softmax(np.array([0.0, -1000.0, 50.0])), 3))

# temperature and smooth max
for tau in (5.0, 1.0, 0.1, 0.01): print(f"tau={tau:>4}: softmax {np.round(softmax(z / tau), 3)} | tau*LSE(z/tau) = {tau * logsumexp(z / tau):.4f} (max = {z.max():.4f})")

# mixture-model log-likelihood with LSE
pis = np.array([0.3, 0.7]); mus = np.array([-1.0, 2.0]); xs = rng.normal(2, 1, size=5)
log_comp = np.log(pis)[None, :] - 0.5 * (xs[:, None] - mus[None, :]) ** 2 - 0.5 * np.log(2 * np.pi)
ll = logsumexp(log_comp, axis=1); resp = np.exp(log_comp - ll[:, None])
print("log-likelihoods:", np.round(ll, 4), "| responsibilities (softmax of components) sum to 1:", np.allclose(resp.sum(1), 1))

# attention gradient through the softmax
q = rng.normal(size=8); K = rng.normal(size=(6, 8)); V = rng.normal(size=(6, 4)); gout = rng.normal(size=4)
att = lambda qq: softmax(K @ qq / np.sqrt(8)) @ V
a = softmax(K @ q / np.sqrt(8)); ds = a * ((V @ gout) - a @ (V @ gout)); gq = K.T @ ds / np.sqrt(8)
print("attention backward:", np.allclose(gq, num_grad(lambda qq: att(qq) @ gout, q), atol=1e-6))

# label smoothing keeps the p - target structure
eps = 0.1; target = (1 - eps) * y + eps / 5
print("label-smoothed gradient:", np.round(p - target, 4), "(sums to 0:", np.isclose((p - target).sum(), 0), ")")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Applying softmax before a loss that already includes it (double softmax).
- Computing `exp` of large logits without subtracting the max.
- Computing `log(softmax(z))` instead of `log_softmax` (underflow to $-\infty$).
- Forgetting the Jacobian is singular (logit shift invariance).
- Mixing temperature conventions ($z/\tau$ vs $\tau z$).
- Averaging probabilities vs logits incorrectly (LSE is not linear).

## 9. Edge cases

- Ties and large logit gaps give one-hot probabilities with vanishing gradients on the other classes.
- Masked positions (attention) need $-\infty$ (or large negative) logits, not 0.
- Fully masked rows produce NaN (all $-\infty$).
- Float16 requires care: use float32 for the softmax/LSE reduction.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/49 - Sigmoid and Tanh Derivatives|Sigmoid and Tanh Derivatives]] — sigmoid is the 2-class softmax
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/46 - Special Functions|Special Functions]] — special-function context
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/22 - Gradient of Vector Functions|Gradient of Vector Functions]] — Jacobian of softmax
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — softmax VJP
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/05 - Product and Quotient Rules|Product and Quotient Rules]] — product and quotient rule derivation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/21 - Gradient of Scalar Functions|Gradient of Scalar Functions]] — cross-entropy gradients
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]] — numerical stability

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/47 - Gamma and Beta Functions|Gamma and Beta Functions]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/49 - Sigmoid and Tanh Derivatives|Sigmoid and Tanh Derivatives]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
