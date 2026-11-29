---
title: "Scalars"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Scalars

## 1. What is it?

A **scalar** is a single number: a quantity with magnitude but no direction and no index. In linear algebra the word has a precise meaning: a scalar is an element of the **field** $\mathbb{F}$ over which a vector space is defined. For almost all of machine learning the field is $\mathbb{R}$ (real numbers); occasionally it is $\mathbb{C}$ (complex numbers, e.g. Fourier transforms, quantum ML) or a finite field (cryptography, coding theory).

Intuition: scalars are the "stretch factors". A vector is an arrow; a scalar tells you how much to stretch, shrink or flip that arrow. Temperature, mass, a learning rate $\eta = 0.01$, a loss value $L = 0.37$, a probability $p = 0.9$ are all scalars.

Notation convention used throughout this vault: scalars are lowercase italic letters ($a, b, \lambda, \alpha$), vectors are bold lowercase ($\mathbf{x}$), matrices are bold uppercase ($\mathbf{A}$), and tensors are calligraphic or bold uppercase with more indices.

Hierarchy of number sets you should keep in your head: $\mathbb{N} \subset \mathbb{Z} \subset \mathbb{Q} \subset \mathbb{R} \subset \mathbb{C}$. Only $\mathbb{R}$ and $\mathbb{C}$ are fields you will use as scalar sets for vector spaces in ML.

## 2. Why does it exist?

Every other object in linear algebra is built from scalars. A vector is an ordered list of scalars; a matrix is a rectangular grid of scalars; a linear map is a rule that respects scalar multiplication. Without a clear idea of what the scalars are, the axioms of a vector space cannot even be stated.

The scalar field also decides what is *allowed*. Over $\mathbb{R}$ the matrix $\begin{pmatrix}0&-1\\1&0\end{pmatrix}$ (a 90° rotation) has no eigenvalues; over $\mathbb{C}$ it has eigenvalues $\pm i$. So "which scalars?" changes the answers to real questions.

In ML, nearly every number you tune or monitor (learning rate, weight decay, temperature in softmax, a loss, an accuracy) is a scalar, and the numeric *type* of the scalar (float16, bfloat16, float32, float64) controls speed, memory and numerical stability.

## 3. When should I use it?

- When defining any vector space, you must state the field of scalars (almost always $\mathbb{R}$).
- When writing a model: hyperparameters (learning rate $\eta$, regularization $\lambda$, momentum $\beta$) are scalars; the loss $\mathcal{L}$ is a scalar-valued function, which is what makes gradient-based optimization well defined (the gradient of a scalar w.r.t. a vector is a vector).
- When choosing precision: float32 is the default for training, float16/bfloat16 for large-scale mixed precision, float64 for scientific computing and when conditioning is bad.
- Use complex scalars for signal processing, FFT-based methods, and when eigenvalues of non-symmetric matrices may be complex.

## 4. How does it work?

Scalars interact with vectors and matrices through **scalar multiplication**: if $c$ is a scalar and $\mathbf{v}=(v_1,\dots,v_n)$ then $c\mathbf{v} = (cv_1,\dots,cv_n)$. Geometrically:

- $c>1$ stretches the vector,
- $0<c<1$ shrinks it,
- $c<0$ flips it to the opposite direction (and scales it by $|c|$),
- $c=0$ collapses it to the zero vector.

A **field** is a set with two operations (addition and multiplication) such that both are associative and commutative, multiplication distributes over addition, there is an additive identity $0$ and a multiplicative identity $1\neq0$, every element has an additive inverse, and every nonzero element has a multiplicative inverse. $\mathbb{Z}$ is *not* a field (2 has no integer inverse); $\mathbb{Q}$, $\mathbb{R}$, $\mathbb{C}$ are.

In a computer, a "real scalar" is a floating-point approximation. A float stores sign, exponent and mantissa, so only finitely many reals are representable and arithmetic is only approximately associative: $(a+b)+c$ may differ from $a+(b+c)$ in the last bits.

## 5. Syntax, rules and mathematics

**Field axioms** (for $a,b,c\in\mathbb{F}$):

1. $a+b=b+a$, $ab=ba$ (commutativity)
2. $(a+b)+c=a+(b+c)$, $(ab)c=a(bc)$ (associativity)
3. $a(b+c)=ab+ac$ (distributivity)
4. $\exists\,0:\ a+0=a$; $\exists\,1\neq0:\ a\cdot1=a$
5. $\forall a\ \exists(-a): a+(-a)=0$; $\forall a\neq0\ \exists a^{-1}: aa^{-1}=1$

**Useful scalar facts**

- Absolute value: $|a|\ge0$, $|ab|=|a||b|$, triangle inequality $|a+b|\le|a|+|b|$.
- For complex $z=x+iy$: conjugate $\bar z=x-iy$, modulus $|z|=\sqrt{z\bar z}=\sqrt{x^2+y^2}$.
- Machine epsilon for float32 is $\approx1.19\times10^{-7}$, for float64 $\approx2.22\times10^{-16}$.

**NumPy**: `np.float32(2.5)`, `np.float64(2.5)`, `np.complex128(1+2j)`, `np.finfo(np.float32).eps`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Scalars themselves have no "parameters", but their **dtype** acts like one:

| dtype | bits | approx. precision | max value | typical use |
|---|---|---|---|---|
| float16 | 16 | ~3 decimal digits | 65504 | inference, mixed precision |
| bfloat16 | 16 | ~2 decimal digits (wide range) | ~3.4e38 | deep learning training (TPU/GPU) |
| float32 | 32 | ~7 digits | ~3.4e38 | default training |
| float64 | 64 | ~15-16 digits | ~1.8e308 | scientific computing |
| complex128 | 128 | 2 x float64 | - | FFT, spectral methods |

Python's built-in `float` is a float64. NumPy scalar types are `np.float32`, `np.float64`, etc.

## 7. My practical examples

```python
import numpy as np

# 1. Python vs NumPy scalars
a = 3.5                      # Python float (64-bit)
b = np.float32(3.5)          # NumPy 32-bit float
print(type(a), type(b), b.dtype)

# 2. Scalar multiplication of a vector
v = np.array([1.0, -2.0, 3.0])
for c in [2, 0.5, -1, 0]:
    print(f"c={c:>4}: {c * v}")

# 3. Machine epsilon and rounding behaviour
print("eps float32:", np.finfo(np.float32).eps)
print("eps float64:", np.finfo(np.float64).eps)
print("0.1 + 0.2 == 0.3 ?", 0.1 + 0.2 == 0.3)
print("np.isclose:", np.isclose(0.1 + 0.2, 0.3))

# 4. Floating point is not associative
x, y, z = 1e16, -1e16, 1.0
print("(x+y)+z =", (x + y) + z, "  x+(y+z) =", x + (y + z))

# 5. Overflow in low precision
print(np.float16(60000) * np.float16(2))     # inf in float16
print(np.float32(60000) * np.float32(2))     # fine in float32

# 6. Complex scalars
z = 3 + 4j
print("modulus:", abs(z), "conjugate:", z.conjugate(), "z*conj(z):", z * z.conjugate())

# 7. Scalar-valued loss (the thing we differentiate)
w = np.array([0.5, -1.0])
x = np.array([2.0, 3.0])
y = 1.0
loss = (w @ x - y) ** 2       # a single scalar
print("loss:", loss, "| shape:", np.shape(loss), "| ndim:", np.ndim(loss))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Treating a 1-element array like a scalar: `np.array([5])` has shape `(1,)` and `ndim=1`, which is **not** a scalar (`ndim=0`). It can silently broadcast in unexpected ways.
- Comparing floats with `==`. Use `np.isclose` or a tolerance.
- Assuming float arithmetic is exact or associative; summation order matters for large sums.
- Using float16 for accumulations (sum of many numbers) without loss scaling; overflow/underflow occurs.
- Forgetting that integer division and integer dtypes truncate (`np.int32(7)/2` is fine in NumPy but `7//2 = 3`; in pandas/torch integer tensors can surprise you).
- Mixing the notation: writing $\mathbf{x}$ when you mean the scalar $x_i$.

## 9. Edge cases

- **Zero**: the only scalar with no multiplicative inverse. Division by zero gives `inf`/`nan` in floats.
- **NaN** propagates: any arithmetic with `nan` returns `nan`, and `nan != nan` is `True`.
- **Negative zero** (`-0.0`) exists in IEEE floats and prints differently but equals `0.0`.
- **Subnormal numbers** near zero lose precision and can slow computation.
- **Catastrophic cancellation**: subtracting two nearly equal numbers destroys significant digits.
- **Infinity**: `inf - inf = nan`; `1/inf = 0`.
- **Complex scalars**: $\sqrt{-1}$ needs a complex dtype; `np.sqrt(-1)` gives `nan` with a warning but `np.sqrt(-1+0j)` gives `1j`.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/02 - Vectors|Vectors]] — scalars are the entries of vectors and the scale factors acting on them
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/03 - Vector Operations|Vector Operations]] — scalar multiplication is one of the two core vector operations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/04 - Vector Spaces|Vector Spaces]] — the field of scalars is part of the definition of a vector space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/11 - Matrices|Matrices]] — a matrix is a grid of scalars
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]] — floating-point scalars are the root of numerical stability issues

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

- **Previous concept:** — (first concept in this topic)
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/02 - Vectors|Vectors]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
