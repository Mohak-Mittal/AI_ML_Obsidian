---
title: "Stochastic Gradients"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Stochastic Gradients

## 1. What is it?

**Stochastic gradients** are noisy, unbiased estimates of a true gradient computed from a random subset of data (or random draws of latent noise). For an empirical risk $L(\mathbf{w})=\frac1N\sum_{i=1}^N\ell_i(\mathbf{w})$, the **mini-batch gradient** $\hat{\mathbf{g}}_B=\frac1{|B|}\sum_{i\in B}\nabla\ell_i(\mathbf{w})$ with $B$ sampled uniformly satisfies $\mathbb{E}[\hat{\mathbf{g}}_B]=\nabla L(\mathbf{w})$ and has covariance $\operatorname{Cov}[\hat{\mathbf{g}}_B]=\frac1{|B|}\Sigma(\mathbf{w})$ (for sampling with replacement), where $\Sigma$ is the per-example gradient covariance. **Stochastic gradient descent (SGD)** updates $\mathbf{w}_{t+1}=\mathbf{w}_t-\eta_t\hat{\mathbf{g}}_t$.

Intuition: the average gradient over a small random sample points roughly the right way; the randomness costs accuracy per step but saves enormous compute per step.

## 2. Why does it exist?

Full-batch gradients are too expensive for modern datasets; SGD makes large-scale learning feasible. The noise also has a regularizing/exploratory effect (escaping sharp minima and saddles), and its scale ($\eta/|B|$) strongly influences generalization. Understanding bias, variance, learning-rate schedules, momentum, adaptive methods (Adam), batch-size effects and gradient clipping is central to training stability.

## 3. When should I use it?

- Training any large model by mini-batch SGD/Adam.
- Choosing batch size, learning rate and schedules (warm-up, cosine decay).
- Variance reduction (SVRG, control variates), gradient clipping, gradient accumulation.
- Differential privacy (per-example clipping and noise).

## 4. How does it work?

**Convergence (convex, $L$-smooth, bounded variance $\sigma^2$)**: with $\eta_t\propto1/\sqrt t$, $\mathbb{E}[L(\bar{\mathbf{w}}_T)]-L^*=O(1/\sqrt T)$; strongly convex with $\eta_t\propto1/t$: $O(1/T)$. Full gradient descent has linear rate but costs $N$ gradients per step.

**Noise scale**: for constant $\eta$, SGD behaves like a diffusion with temperature $\propto\eta/|B|$ (Langevin-like); the iterate fluctuates around a minimum with variance $\propto\eta\sigma^2$, so decreasing $\eta$ (or increasing $|B|$) is necessary for convergence to the exact minimizer.

**Linear scaling heuristic**: doubling batch size and learning rate together keeps the noise scale similar (up to a critical batch size, with warm-up).

**Momentum**: $\mathbf{v}\leftarrow\beta\mathbf{v}+\hat{\mathbf{g}}$, $\mathbf{w}\leftarrow\mathbf{w}-\eta\mathbf{v}$ averages noise. **Adam**: per-coordinate normalization by running second moment estimates.

**Variance reduction (SVRG)**: $\hat{\mathbf{g}}=\nabla\ell_i(\mathbf{w})-\nabla\ell_i(\tilde{\mathbf{w}})+\nabla L(\tilde{\mathbf{w}})$ has variance $\to0$ near the optimum.

**Heavy tails**: gradient noise in deep nets can be heavy-tailed; clipping stabilizes training.

## 5. Syntax, rules and mathematics

- Unbiasedness: $\mathbb{E}[\hat{\mathbf{g}}]=\nabla L$ for uniform sampling.
- Variance $\propto1/|B|$ (sampling with replacement); finite-population correction without replacement.
- SGD with constant $\eta$ converges to a neighborhood of radius $O(\eta\sigma^2/\mu)$ for $\mu$-strongly convex $L$.
- Descent lemma in expectation: $\mathbb{E}L(\mathbf{w}_{t+1})\le L(\mathbf{w}_t)-\eta(1-\tfrac{L\eta}2)\|\nabla L\|^2+\tfrac{L\eta^2}2\sigma^2$.
- Gradient clipping: $\hat{\mathbf{g}}\leftarrow\hat{\mathbf{g}}\min(1,c/\|\hat{\mathbf{g}}\|)$ introduces bias but bounds variance.
- Robbins-Monro conditions: $\sum\eta_t=\infty$, $\sum\eta_t^2<\infty$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Hyperparameters: learning rate $\eta$, batch size $|B|$, momentum $\beta$, weight decay, schedule, clip norm, number of accumulation steps. Report effective batch size = micro-batch $\times$ accumulation $\times$ devices.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
N, d = 5000, 10
X = rng.normal(size=(N, d)); w_true = rng.normal(size=d); y = X @ w_true + 1.0 * rng.normal(size=N)
loss = lambda w: 0.5 * np.mean((X @ w - y) ** 2)
full_grad = lambda w: X.T @ (X @ w - y) / N
w_star = np.linalg.lstsq(X, y, rcond=None)[0]

# unbiasedness and variance scaling of the mini-batch gradient
w = rng.normal(size=d); g_full = full_grad(w)
for B in (1, 10, 100, 1000):
    gs = np.array([(lambda idx: X[idx].T @ (X[idx] @ w - y[idx]) / B)(rng.integers(0, N, B)) for _ in range(2000)])
    print(f"B={B:>4}: bias {np.linalg.norm(gs.mean(0) - g_full):.4f} | variance {np.mean(gs.var(0)):.4f}  (≈ per-example variance / B)")

# SGD with different learning-rate choices
def sgd(lr, B=32, steps=4000, decay=False):
    w = np.zeros(d); hist = []
    for t in range(steps):
        idx = rng.integers(0, N, B); g = X[idx].T @ (X[idx] @ w - y[idx]) / B
        w -= (lr / (1 + 0.01 * t) if decay else lr) * g
        if t % 1000 == 999: hist.append(loss(w) - loss(w_star))
    return np.round(hist, 5)
print("constant lr 0.1 (noise floor):", sgd(0.1))
print("constant lr 0.01             :", sgd(0.01))
print("decaying lr (Robbins-Monro)  :", sgd(0.1, decay=True))

# noise floor is proportional to lr/B (noise scale)
for lr, B in ((0.1, 16), (0.1, 64), (0.025, 16)):
    w = np.zeros(d)
    for t in range(3000):
        idx = rng.integers(0, N, B); w -= lr * X[idx].T @ (X[idx] @ w - y[idx]) / B
    sub = []
    for t in range(2000):
        idx = rng.integers(0, N, B); w -= lr * X[idx].T @ (X[idx] @ w - y[idx]) / B; sub.append(loss(w) - loss(w_star))
    print(f"lr={lr}, B={B}: stationary excess loss {np.mean(sub):.5f}  (lr/B = {lr / B:.4f})")

# SVRG: variance-reduced gradient
w_tilde = rng.normal(size=d) * 0.1; g_tilde = full_grad(w_tilde)
def svrg_grad(w, idx): return X[idx].T @ (X[idx] @ w - y[idx]) / len(idx) - X[idx].T @ (X[idx] @ w_tilde - y[idx]) / len(idx) + g_tilde
w_near = w_tilde + 0.02 * rng.normal(size=d)
sg = np.array([X[i:i + 1].T @ (X[i:i + 1] @ w_near - y[i:i + 1]) for i in rng.integers(0, N, 2000)]).squeeze()
sv = np.array([svrg_grad(w_near, np.array([i])) for i in rng.integers(0, N, 2000)])
print("variance plain SGD vs SVRG near the snapshot:", np.round(sg.var(0).mean(), 3), np.round(sv.var(0).mean(), 3))

# gradient clipping with heavy-tailed noise
noise = rng.standard_t(1.5, size=(10000, d)); clipped = noise * np.minimum(1, 5 / np.linalg.norm(noise, axis=1, keepdims=True))
print("max gradient norm before/after clipping:", np.round(np.linalg.norm(noise, axis=1).max(), 1), np.round(np.linalg.norm(clipped, axis=1).max(), 2))

# momentum averages noise
def sgd_mom(beta, steps=3000, lr=0.02, B=8):
    w = np.zeros(d); v = np.zeros(d); out = []
    for t in range(steps):
        idx = rng.integers(0, N, B); g = X[idx].T @ (X[idx] @ w - y[idx]) / B; v = beta * v + g; w -= lr * (1 - beta) * v
        if t > 2000: out.append(loss(w) - loss(w_star))
    return np.mean(out)
print("stationary excess loss without / with momentum 0.9 (same effective lr):", np.round(sgd_mom(0.0), 5), np.round(sgd_mom(0.9), 5))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using a constant learning rate and expecting convergence to the exact optimum.
- Scaling batch size without adjusting learning rate/warm-up.
- Evaluating noisy minibatch losses as if they were exact.
- Ignoring data ordering (non-shuffled data introduces bias).
- Treating gradient accumulation and larger batches as identical when batch norm is present.
- Forgetting to detach/zero accumulated gradients.

## 9. Edge cases

- Very small batches amplify noise; very large batches may generalize worse (generalization gap) and need tuning.
- Heavy-tailed noise and outliers can dominate updates.
- Non-stationary data (online/RL) makes gradient estimates biased relative to the target objective.
- Per-example clipping and noise (DP-SGD) change the effective gradient.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient that is estimated
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/42 - Score Function Estimator|Score Function Estimator]] — score-function gradients are stochastic estimators too
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/41 - Reparameterization and Pathwise Derivatives|Reparameterization and Pathwise Derivatives]] — reparameterization gradients as low-variance estimators
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/44 - Smoothness and Lipschitz Continuity|Smoothness and Lipschitz Continuity]] — smoothness controls step sizes and convergence
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/45 - Convex Functions and Derivatives|Convex Functions and Derivatives]] — convexity gives convergence rates
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/18 - Differential Equations Basics|Differential Equations Basics]] — continuous-time (SDE) view of SGD
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — conditioning controls the speed of descent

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/42 - Score Function Estimator|Score Function Estimator]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/44 - Smoothness and Lipschitz Continuity|Smoothness and Lipschitz Continuity]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
