---
title: "Hadamard Product"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Hadamard Product

## 1. What is it?

The **Hadamard product** (elementwise product) of two matrices of the same shape is $(A\circ B)_{ij}=a_{ij}b_{ij}$. Division and powers analogously act elementwise.

Intuition: apply the operation independently at every position, with no mixing between positions. Contrast with matrix multiplication, which mixes entire rows and columns.

## 2. Why does it exist?

Elementwise operations drive neural nets: gating in LSTMs/GRUs ($\mathbf{f}\circ\mathbf{c}$), masking (multiplying by 0/1 masks), dropout, attention masks, activation derivatives in backprop ($\boldsymbol\delta\circ\sigma'(\mathbf{z})$), per-parameter scaling in Adam, feature-wise modulation (FiLM) and squeeze-excitation. NumPy's default `*` is the Hadamard product.

## 3. When should I use it?

- Masking and gating.
- Per-element learning rates (Adam, RMSprop).
- Backprop through elementwise activations.
- Combining kernels (Schur product of valid kernels is a valid kernel).

## 4. How does it work?

$\begin{pmatrix}1&2\\3&4\end{pmatrix}\circ\begin{pmatrix}5&6\\7&8\end{pmatrix}=\begin{pmatrix}5&12\\21&32\end{pmatrix}$.

**Link to diagonal matrices**: $\mathbf{x}\circ\mathbf{y}=\operatorname{diag}(\mathbf{x})\mathbf{y}$. **Link to trace**: $\mathbf{1}^\top(A\circ B)\mathbf{1}=\operatorname{tr}(AB^\top)$.

## 5. Syntax, rules and mathematics

- Commutative, associative, distributive over addition.
- Identity: all-ones matrix $J$. Inverse: elementwise reciprocal (if no zeros).
- Schur product theorem: $A,B\succeq0\Rightarrow A\circ B\succeq0$.
- $\operatorname{rank}(A\circ B)\le\operatorname{rank}A\cdot\operatorname{rank}B$.
- $\operatorname{diag}(\mathbf{x})\operatorname{diag}(\mathbf{y})=\operatorname{diag}(\mathbf{x}\circ\mathbf{y})$.
- Backprop: $\delta^{(l)}=(W^{(l+1)\top}\delta^{(l+1)})\circ f'(\mathbf{z}^{(l)})$.

**NumPy**: `A * B`, `np.multiply`, broadcasting; `np.einsum('ij,ij->ij',A,B)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Broadcasting expands shapes: `(m,n) * (n,)` multiplies each row elementwise; `(m,n) * (m,1)` scales each row. Use `where=`/`np.where` for masking with `-inf` before softmax.

## 7. My practical examples

```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 4.0]]); B = np.array([[5.0, 6.0], [7.0, 8.0]])
print("Hadamard:\n", A * B, "\nmatmul (different!):\n", A @ B)

# link with diag
x, y = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])
print("x∘y == diag(x) y:", np.allclose(x * y, np.diag(x) @ y))

# Schur product theorem
rng = np.random.default_rng(0)
P = rng.normal(size=(4, 4)); P = P @ P.T; Q = rng.normal(size=(4, 4)); Q = Q @ Q.T
print("PSD preserved:", np.linalg.eigvalsh(P * Q).min() > -1e-10)

# gating, as in LSTM: c = f∘c_prev + i∘g
f, i_, g, c_prev = (rng.uniform(size=4) for _ in range(4))
print("cell update:", (f * c_prev + i_ * g).round(3))

# dropout mask
mask = (rng.uniform(size=(2, 6)) > 0.5).astype(float)
act = rng.normal(size=(2, 6))
print("dropout (scaled):\n", (act * mask / 0.5).round(2))

# backprop through an activation
z = rng.normal(size=5); delta_next = rng.normal(size=5)
sig = 1 / (1 + np.exp(-z)); dsig = sig * (1 - sig)
print("delta:", (delta_next * dsig).round(4))

# causal mask before softmax
scores = rng.normal(size=(4, 4)); mask_c = np.tril(np.ones((4, 4)))
masked = np.where(mask_c == 1, scores, -1e9)
sm = np.exp(masked - masked.max(1, keepdims=True)); sm /= sm.sum(1, keepdims=True)
print("row sums:", sm.sum(1), "| upper triangle zero:", np.allclose(np.triu(sm, 1), 0))

# broadcasting scales rows
print("row scaling:\n", A * np.array([[10.0], [100.0]]))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `*` when you want matrix multiplication (and vice versa).
- Believing $(A\circ B)^{-1}=A^{-1}\circ B^{-1}$ (only elementwise reciprocal, not matrix inverse).
- Forgetting broadcasting direction (`(m,)` vs `(m,1)`).
- Masking with 0 before softmax instead of $-\infty$.
- Dropout without rescaling by $1/(1-p)$.

## 9. Edge cases

- Division by zero in elementwise division gives `inf`/`nan`.
- Multiplication of float16 values can underflow to 0.
- Shapes must match or broadcast; silent broadcasting can mask bugs.
- Hadamard with a sparse matrix preserves sparsity; adding a constant does not.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — matrix multiplication is the mixing counterpart
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/17 - Diagonal Matrix|Diagonal Matrix]] — diagonal matrices implement elementwise scaling
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/28 - Positive Semidefinite Matrix|Positive Semidefinite Matrix]] — Schur product theorem for PSD matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/43 - Kronecker Product|Kronecker Product]] — Kronecker product is the tensor-style product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/86 - Einstein Summation|Einstein Summation]] — Einstein summation expresses both
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/03 - Vector Operations|Vector Operations]] — vector operations include elementwise forms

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/41 - Outer Product|Outer Product]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/43 - Kronecker Product|Kronecker Product]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
