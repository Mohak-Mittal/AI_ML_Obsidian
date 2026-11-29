---
title: "Cosine Similarity"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Cosine Similarity

## 1. What is it?

**Cosine similarity** is the cosine of the angle between two nonzero vectors: $\cos(\mathbf{x},\mathbf{y})=\dfrac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\|\mathbf{y}\|}\in[-1,1]$. It measures direction alignment, ignoring magnitude. **Cosine distance** is $1-\cos$.

Intuition: two documents with the same topic mix but different lengths point the same way in word-count space; their cosine similarity is high even though their Euclidean distance is large.

## 2. Why does it exist?

Embeddings from language and vision models, TF-IDF text vectors, recommenders and retrieval systems are compared by cosine similarity because the *direction* encodes meaning while the *norm* often reflects frequency or confidence. It is the core of semantic search, RAG retrieval and contrastive learning (InfoNCE with normalized embeddings).

## 3. When should I use it?

- Semantic search and retrieval of embeddings.
- Document similarity with TF-IDF.
- Recommenders (user/item embeddings).
- Contrastive learning (CLIP, SimCLR).

## 4. How does it work?

$\mathbf{x}=(1,2,3)$, $\mathbf{y}=(2,4,6)$: cosine $=1$ (parallel). $\mathbf{x}=(1,0)$, $\mathbf{y}=(0,1)$: cosine 0. $\mathbf{x}=(1,1)$, $\mathbf{y}=(-1,-1)$: cosine $-1$.

**Relation to Euclidean** (unit vectors): $\|\mathbf{x}-\mathbf{y}\|^2=2-2\cos\theta$, so nearest neighbours by Euclidean and cosine coincide after L2 normalization. **Matrix form**: normalize rows, then $S=\hat X\hat X^\top$.

**Angular distance** $\arccos(\cos)/\pi$ is a true metric.

## 5. Syntax, rules and mathematics

- $\cos\in[-1,1]$; $=1$ iff same direction; $=-1$ iff opposite; $=0$ iff orthogonal.
- Scale invariant: $\cos(a\mathbf{x},b\mathbf{y})=\cos(\mathbf{x},\mathbf{y})$ for $a,b>0$.
- Equals Pearson correlation of mean-centered vectors.
- Non-negative vectors (counts, TF-IDF) give cosine in $[0,1]$.
- Softmax-with-temperature on cosine: $p_j\propto e^{\cos(\mathbf{q},\mathbf{k}_j)/\tau}$.

**sklearn**: `sklearn.metrics.pairwise.cosine_similarity`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Add a small $\epsilon$ in the denominator for zero vectors: `x @ y / (max(norm(x)*norm(y), eps))`. For batches, normalize rows once (`E / np.linalg.norm(E, axis=1, keepdims=True)`) then use a matmul.

## 7. My practical examples

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def cos(a, b, eps=1e-12):
    return a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), eps)

print(cos(np.array([1., 2, 3]), np.array([2., 4, 6])), cos(np.array([1., 0]), np.array([0., 1])), cos(np.array([1., 1]), np.array([-1., -1])))

# scale invariance
rng = np.random.default_rng(0); a, b = rng.normal(size=5), rng.normal(size=5)
print("scale invariant:", np.isclose(cos(a, b), cos(10 * a, 0.1 * b)))

# batch similarity matrix
E = rng.normal(size=(6, 16)); En = E / np.linalg.norm(E, axis=1, keepdims=True)
S = En @ En.T
print("matches sklearn:", np.allclose(S, cosine_similarity(E)), "| diag = 1:", np.allclose(np.diag(S), 1))

# cosine = Pearson correlation of centered vectors
print("Pearson link:", np.isclose(cos(a - a.mean(), b - b.mean()), np.corrcoef(a, b)[0, 1]))

# Euclidean and cosine agree on unit vectors
d2 = np.sum((En[0] - En[1]) ** 2)
print("||x-y||^2 = 2 - 2cos:", np.isclose(d2, 2 - 2 * S[0, 1]))

# tiny semantic search with TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
docs = ["cats purr and sleep", "dogs bark and play", "the cat sleeps all day", "stock markets rally today"]
V = TfidfVectorizer().fit_transform(docs)
q = TfidfVectorizer().fit(docs).transform(["cat sleeping"])
print("scores:", cosine_similarity(q, V).round(3))

# temperature-scaled softmax over cosine scores (InfoNCE-style)
tau = 0.1; logits = S[0, 1:] / tau
p = np.exp(logits - logits.max()); p /= p.sum()
print("probs:", p.round(3))

# zero vector handling
print("zero vector:", cos(np.zeros(3), np.ones(3)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using cosine similarity when magnitude carries information (e.g. counts of rare events).
- Forgetting to guard against zero vectors.
- Treating cosine *distance* as a metric (triangle inequality can fail).
- Comparing cosine values across different embedding models.
- Not normalizing vectors in an approximate-nearest-neighbour index configured for inner product.

## 9. Edge cases

- Zero vector: undefined.
- Constant vectors after centering become zero.
- High-dimensional embeddings often have a few dominant directions (anisotropy), making all cosines high; center/whiten them.
- Float16 can lose precision in similarities near 1.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]] — numerator is the dot product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]] — denominator uses $\ell_2$ norms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/48 - Distance Metrics|Distance Metrics]] — cosine distance among distance metrics
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/51 - Orthogonality|Orthogonality]] — orthogonal vectors have cosine 0
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/03 - Vector Operations|Vector Operations]] — angle between vectors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/50 - Mahalanobis Distance|Mahalanobis Distance]] — whitening makes cosine and Mahalanobis related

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/48 - Distance Metrics|Distance Metrics]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/50 - Mahalanobis Distance|Mahalanobis Distance]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
