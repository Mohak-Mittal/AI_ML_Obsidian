---
title: "Banded and Toeplitz Matrices"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Banded and Toeplitz Matrices

## 1. What is it?

A **banded matrix** has nonzero entries only within a band around the main diagonal: $a_{ij}=0$ if $j-i>b_u$ (upper bandwidth) or $i-j>b_l$ (lower bandwidth). A **tridiagonal** matrix has $b_l=b_u=1$. A **Toeplitz matrix** is constant along each diagonal: $T_{ij}=t_{i-j}$. A **circulant** matrix is a Toeplitz matrix whose rows are cyclic shifts.

Intuition: banded = interactions only between nearby indices. Toeplitz = the same local rule applied everywhere (translation invariance). Convolution is exactly multiplication by a Toeplitz matrix.

## 2. Why does it exist?

Banded structure lets you solve systems in $O(n)$ instead of $O(n^3)$. Toeplitz/circulant structure *is* convolution: 1-D convolutional layers, filters, time-series autocovariance matrices, finite-difference stencils and smoothing operators. Circulant matrices are diagonalized by the DFT, which gives the FFT-based fast convolution.

## 3. When should I use it?

- 1-D convolution as matrix multiplication.
- Finite-difference derivatives and discretized PDEs (tridiagonal Laplacian).
- Stationary time-series covariance (Toeplitz).
- Cubic splines and smoothing (banded solves).

## 4. How does it work?

Tridiagonal second-difference matrix $\begin{pmatrix}2&-1&&\\-1&2&-1&\\&-1&2&-1\\&&-1&2\end{pmatrix}$.

Convolution of $\mathbf{x}$ with filter $\mathbf{h}=(h_0,h_1,h_2)$ equals $T\mathbf{x}$ where $T$ is banded Toeplitz with $h$ on its diagonals.

**Circulant diagonalization**: $C=F^H\operatorname{diag}(\hat c)F$ where $\hat c=\text{FFT}(c)$. Hence $C\mathbf{x}$ costs $O(n\log n)$ through FFT.

## 5. Syntax, rules and mathematics

- Bandwidth $b=b_l+b_u+1$ storage; solve cost $O(nb^2)$.
- Toeplitz: $T_{ij}=t_{i-j}$ defined by $2n-1$ numbers; fast solvers $O(n^2)$ (Levinson) or $O(n\log^2n)$.
- Circulant eigenvalues $\lambda_k=\sum_jc_je^{-2\pi ijk/n}$, eigenvectors are Fourier modes.
- Convolution theorem: circular convolution $\Leftrightarrow$ pointwise product in Fourier domain.

**SciPy**: `scipy.linalg.toeplitz`, `circulant`, `solve_banded`, `scipy.sparse.diags`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`toeplitz(c, r=None)`: first column `c`, first row `r`. `solve_banded((l,u), ab, b)` expects the band stored in `ab` with shape `(l+u+1, n)`. `np.convolve(x, h, mode='full'|'same'|'valid')`.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import toeplitz, circulant, solve_banded
from scipy.sparse import diags

# convolution as a Toeplitz matrix
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0]); h = np.array([1.0, 0.5, 0.25])
col = np.r_[h, np.zeros(len(x) - 1)]; row = np.r_[h[0], np.zeros(len(x) - 1)]
T = toeplitz(col, row)[:, :len(x)]
print("conv via matrix:", np.allclose(T @ x, np.convolve(x, h)))

# tridiagonal second-difference solve in O(n)
n = 6
ab = np.zeros((3, n)); ab[0, 1:] = -1; ab[1] = 2; ab[2, :-1] = -1
b = np.ones(n)
x_band = solve_banded((1, 1), ab, b)
A = diags([-1, 2, -1], [-1, 0, 1], shape=(n, n)).toarray()
print("banded solve ok:", np.allclose(A @ x_band, b))

# circulant matrices are diagonalized by the FFT
c = np.array([4.0, 1.0, 0.0, 1.0])
C = circulant(c)
v = np.random.default_rng(0).normal(size=4)
fast = np.fft.ifft(np.fft.fft(c) * np.fft.fft(v)).real
print("circulant mat-vec via FFT:", np.allclose(C @ v, fast))
print("eigs of C = FFT(c):", np.allclose(np.sort(np.linalg.eigvals(C).real), np.sort(np.fft.fft(c).real)))

# stationary covariance is Toeplitz and PSD
rho = 0.6; K = toeplitz(rho ** np.arange(5))
print("AR(1) cov PSD:", np.all(np.linalg.eigvalsh(K) > 0))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the difference between convolution and correlation (kernel flip), which deep-learning libraries call "convolution".
- Storing a banded matrix densely.
- Mixing circular and linear convolution (padding).
- Passing the wrong band layout to `solve_banded`.
- Assuming Toeplitz matrices are always symmetric.

## 9. Edge cases

- Boundary handling (zero, reflect, wrap) changes the matrix structure; wrap-around gives circulant.
- Ill-conditioned Toeplitz systems (e.g. Hilbert-like) need regularization.
- Block Toeplitz extends to 2-D convolution.
- Bandwidth can grow after elimination unless the structure is preserved (LU of banded stays banded without pivoting).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/17 - Diagonal Matrix|Diagonal Matrix]] — diagonal matrices are bandwidth-zero
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]] — banded matrices are sparse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/26 - Block Matrices|Block Matrices]] — block versions appear for 2-D problems
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — eigenvalues of circulant matrices come from the DFT
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/22 - Unitary and Hermitian Matrices|Unitary and Hermitian Matrices]] — the DFT matrix is unitary
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]] — local rules in convolution layers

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/26 - Block Matrices|Block Matrices]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
