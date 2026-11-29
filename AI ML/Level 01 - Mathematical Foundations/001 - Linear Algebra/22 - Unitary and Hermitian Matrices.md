---
title: "Unitary and Hermitian Matrices"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Unitary and Hermitian Matrices

## 1. What is it?

Complex analogues of symmetric and orthogonal matrices. A complex square matrix $A$ is **Hermitian** if $A=A^H$ ($a_{ij}=\overline{a_{ji}}$), where $A^H=\bar A^\top$ is the conjugate transpose. It is **unitary** if $U^HU=UU^H=I$. It is **skew-Hermitian** if $A^H=-A$.

Intuition: Hermitian matrices give real-valued "energies"; unitary matrices are rotations in complex space that preserve the complex inner product $\langle\mathbf{x},\mathbf{y}\rangle=\mathbf{x}^H\mathbf{y}$.

## 2. Why does it exist?

Fourier transforms (DFT matrix is unitary after scaling), quantum computing (observables are Hermitian, gates are unitary), signal processing, spectral methods on non-symmetric operators and complex-valued neural networks use these classes. The spectral theorem for Hermitian matrices (real eigenvalues, orthonormal eigenvectors) generalizes the real symmetric case.

## 3. When should I use it?

- DFT/FFT matrices, wavelets, MIMO communications.
- Quantum state evolution and measurement.
- Hermitian covariance of complex signals.
- Unitary RNNs and norm-preserving complex layers.

## 4. How does it work?

$H=\begin{pmatrix}2&1-i\\1+i&3\end{pmatrix}$ is Hermitian (diagonal real, off-diagonals conjugate). Eigenvalues of $H$: real. $U=\tfrac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$ (Hadamard gate) is unitary.

**DFT matrix**: $F_{jk}=\tfrac1{\sqrt n}e^{-2\pi ijk/n}$ is unitary; applying it is a change to the frequency basis.

**Relations**: $\exp(iH)$ is unitary if $H$ Hermitian. $A^HA$ is Hermitian PSD.

## 5. Syntax, rules and mathematics

- Hermitian: $A=A^H$; real diagonal; real eigenvalues; orthogonal eigenvectors for distinct eigenvalues; $A=U\Lambda U^H$.
- Unitary: $U^{-1}=U^H$; $|\lambda|=1$; $\|U\mathbf{x}\|=\|\mathbf{x}\|$; $|\det U|=1$.
- Skew-Hermitian: purely imaginary eigenvalues.
- Normal matrices ($AA^H=A^HA$) include all three and are exactly the unitarily diagonalizable ones.

**NumPy**: `A.conj().T`, `np.linalg.eigh` handles Hermitian, `np.fft.fft(x, norm='ortho')`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.eigh(H)` returns real ascending eigenvalues and unitary eigenvector matrix. `scipy.linalg.dft(n, scale='sqrtn')` builds the unitary DFT matrix. `np.vdot(a, b)` conjugates the first argument.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import dft, expm

H = np.array([[2, 1 - 1j], [1 + 1j, 3]])
print("Hermitian:", np.allclose(H, H.conj().T))
w, V = np.linalg.eigh(H)
print("real eigenvalues:", w, "| V unitary:", np.allclose(V.conj().T @ V, np.eye(2)))

U = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
print("Hadamard gate unitary:", np.allclose(U.conj().T @ U, np.eye(2)))

F = dft(8, scale='sqrtn')
print("DFT unitary:", np.allclose(F.conj().T @ F, np.eye(8)))
x = np.random.default_rng(0).normal(size=8)
print("matches FFT (ortho):", np.allclose(F @ x, np.fft.fft(x, norm='ortho')))
print("energy preserved:", np.isclose(np.linalg.norm(F @ x), np.linalg.norm(x)))

# exp(iH) is unitary
Uh = expm(1j * H)
print("exp(iH) unitary:", np.allclose(Uh.conj().T @ Uh, np.eye(2)))

# complex inner product conjugates the first argument
a = np.array([1j, 2]); b = np.array([3, 1j])
print("<a,b> =", np.vdot(a, b), "| a.b w/o conj:", a @ b)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `.T` instead of `.conj().T`.
- Using `np.dot` for the complex inner product (no conjugation); use `np.vdot` or `a.conj() @ b`.
- Assuming symmetric means Hermitian for complex matrices.
- Forgetting that eigenvalues of non-normal matrices need not be orthogonal-friendly.
- Treating complex numbers as 2-D vectors and breaking phase structure.

## 9. Edge cases

- Real symmetric $=$ Hermitian with real entries; real orthogonal $=$ unitary with real entries.
- The diagonal of a Hermitian matrix is always real.
- Phase freedom: eigenvectors are defined up to a complex phase $e^{i\phi}$.
- Defective non-normal matrices are not unitarily diagonalizable.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/18 - Symmetric Matrix|Symmetric Matrix]] — Hermitian generalizes symmetric
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — unitary generalizes orthogonal
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — the spectral theorem holds for Hermitian/normal matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — eigenvalues of Hermitian matrices are real
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/15 - Transpose|Transpose]] — conjugate transpose extends transpose
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/01 - Scalars|Scalars]] — complex scalars underlie these classes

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/23 - Permutation Matrix|Permutation Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
