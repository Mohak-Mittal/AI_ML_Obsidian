---
title: "Truncated SVD"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Truncated SVD

## 1. What is it?

**Truncated SVD** keeps only the $k$ largest singular values and their singular vectors: $A_k=U_k\Sigma_kV_k^\top=\sum_{i=1}^k\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ with $U_k\in\mathbb{R}^{m\times k}$, $\Sigma_k\in\mathbb{R}^{k\times k}$, $V_k\in\mathbb{R}^{n\times k}$. It is the best rank-$k$ approximation of $A$ (Eckart-Young) and gives a compact $k$-dimensional representation of rows and columns.

Intuition: discard the weakest directions (usually noise or fine detail) and keep the dominant structure.

## 2. Why does it exist?

Full SVD is expensive and rarely needed. Truncated/randomized SVD handles large sparse matrices (text, ratings, graphs) in $O(mnk)$ time, powers latent semantic analysis, recommender systems, image compression, denoising and fast PCA. The choice of $k$ trades accuracy against compactness.

## 3. When should I use it?

- Latent semantic analysis on sparse TF-IDF matrices (`TruncatedSVD` does not center, unlike PCA).
- Matrix completion and collaborative filtering.
- Image/signal compression and denoising.
- Pre-processing for clustering/regression in high dimensions.

## 4. How does it work?

**Choosing $k$**: (1) fixed target dimension; (2) cumulative energy $\sum_{i\le k}\sigma_i^2/\sum\sigma_i^2\ge0.9$-$0.99$; (3) scree plot elbow; (4) a noise-level threshold (e.g. Gavish-Donoho optimal hard threshold $\approx2.858\,\sigma_{\text{median}}$ for square noise-only matrices).

**Compression**: storing $U_k,\Sigma_k,V_k$ costs $k(m+n+1)$ numbers instead of $mn$.

**Embeddings**: row embeddings $U_k\Sigma_k$, column embeddings $V_k\Sigma_k$.

**Randomized SVD** (Halko et al.): sketch $Y=A\Omega$ with a random $\Omega\in\mathbb{R}^{n\times(k+p)}$, orthonormalize $Q=\text{qr}(Y)$, SVD of the small matrix $Q^\top A$.

## 5. Syntax, rules and mathematics

- Spectral-norm error: $\|A-A_k\|_2=\sigma_{k+1}$.
- Frobenius error: $\|A-A_k\|_F^2=\sum_{i>k}\sigma_i^2$.
- Explained energy ratio $=\sum_{i\le k}\sigma_i^2/\|A\|_F^2$.
- Truncation is not unique if $\sigma_k=\sigma_{k+1}$.
- Reconstruction cost $O(mnk)$.

**sklearn**: `TruncatedSVD(n_components=k, algorithm='randomized', n_iter=5)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`sklearn.decomposition.TruncatedSVD(n_components, n_iter, random_state)`: more `n_iter` improves accuracy for slowly decaying spectra. `scipy.sparse.linalg.svds(A, k)` uses ARPACK (exact Lanczos). `sklearn.utils.extmath.randomized_svd(M, n_components, n_oversamples=10, n_iter='auto')`.

## 7. My practical examples

```python
import numpy as np
from scipy.sparse.linalg import svds
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.extmath import randomized_svd

rng = np.random.default_rng(0)
# low-rank signal + noise
L = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 100))
A = L + 0.5 * rng.normal(size=(200, 100))
U, s, Vt = np.linalg.svd(A, full_matrices=False)

k = 5
Ak = (U[:, :k] * s[:k]) @ Vt[:k]
print("spectral error = sigma_{k+1}:", np.isclose(np.linalg.norm(A - Ak, 2), s[k]))
print("Frobenius^2 error = tail energy:", np.isclose(np.linalg.norm(A - Ak) ** 2, (s[k:] ** 2).sum()))
print("energy kept:", ((s[:k] ** 2).sum() / (s ** 2).sum()).round(4), "| storage ratio:", round(k * (200 + 100 + 1) / (200 * 100), 3))

# choosing k by cumulative energy
cum = np.cumsum(s ** 2) / (s ** 2).sum()
print("k for 90% energy:", int(np.searchsorted(cum, 0.9) + 1))

# denoising: truncated reconstruction is closer to the clean signal
print("error vs clean: noisy", np.linalg.norm(A - L).round(2), "| truncated", np.linalg.norm(Ak - L).round(2))

# ARPACK, randomized and sklearn agree on the top singular values
s_arpack = np.sort(svds(A, k=k, return_singular_vectors=False))[::-1]
_, s_rand, _ = randomized_svd(A, n_components=k, n_iter=7, random_state=0)
svd_sk = TruncatedSVD(n_components=k, random_state=0).fit(A)
print("arpack:", np.allclose(s_arpack, s[:k]), "| randomized close:", np.allclose(s_rand, s[:k], rtol=1e-3), "| sklearn close:", np.allclose(svd_sk.singular_values_, s[:k], rtol=1e-3))

# latent semantic analysis on sparse text
from sklearn.feature_extraction.text import TfidfVectorizer
docs = ["cat dog pet animal", "dog puppy pet", "stock market trade price", "market price economy trade", "cat kitten pet"]
X = TfidfVectorizer().fit_transform(docs)
Z = TruncatedSVD(n_components=2, random_state=0).fit_transform(X)
print("document embeddings (2-D):\n", Z.round(3))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Choosing $k$ without checking the spectrum.
- Believing `TruncatedSVD` equals PCA (it does not center the data).
- Using full SVD on large sparse matrices.
- Interpreting sign/direction of components as meaningful (arbitrary sign).
- Reconstructing the full dense matrix when only the factors are needed.

## 9. Edge cases

- If $k\ge\operatorname{rank}A$ the truncation is exact.
- Slowly decaying spectra: randomized SVD needs power iterations.
- Missing entries (matrix completion) need iterative algorithms, not plain SVD.
- Outliers can dominate leading components; consider robust PCA.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — the full decomposition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]] — low-rank approximation
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/78 - Eckart-Young Theorem|Eckart-Young Theorem]] — Eckart-Young optimality
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — column and row spaces captured by $U_k,V_k$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]] — power iteration inside randomized SVD
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/83 - Krylov Subspace Methods|Krylov Subspace Methods]] — Krylov methods compute the top triplets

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/64 - LU Decomposition|LU Decomposition]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
