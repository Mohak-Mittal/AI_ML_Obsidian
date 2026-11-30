---
title: "Symbolic Differentiation"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Symbolic Differentiation

## 1. What is it?

**Symbolic differentiation** computes the derivative of a function *as an expression*, by applying the rules of calculus (sum, product, chain, etc.) to the expression tree, exactly as one does by hand, but mechanically (computer algebra systems: SymPy, Mathematica, Maple). The output is a closed-form formula that can be simplified, inspected, evaluated at many points, differentiated again, or compiled to fast code.

Intuition: symbolic differentiation answers "what is the formula for $f'$?", while automatic differentiation answers "what is the value of $f'$ at this point?".

## 2. Why does it exist?

It provides exact, human-readable derivatives for analysis (finding critical points, proving convexity, deriving update rules), generates code for derivatives of known models (e.g. kernel hyperparameter gradients), and serves as ground truth to test autodiff and numerical derivatives. Its main weakness, **expression swell**, makes it impractical for large programs, which is why deep learning uses AD.

## 3. When should I use it?

- Deriving and simplifying gradient formulas for papers/code.
- Generating derivative code (`lambdify`, code generation) for fixed formulas.
- Verifying AD/numerical gradients on small models.
- Symbolic optimization: solving $\nabla f=0$, Hessian signatures, series expansions.

## 4. How does it work?

**Procedure**: parse the expression into a tree; recursively differentiate each node with the rule for its operator; simplify.

**Expression swell**: derivatives of nested products grow quickly. For $f=x\cdot x\cdots x$ composed repeatedly, naive symbolic derivatives repeat sub-expressions; common subexpression elimination (CSE) reduces the size. Compare: AD stores values, not expressions, so cost stays proportional to the program.

**Example**: $f=\ln(1+e^{x})$ (softplus): $f'=\dfrac{e^x}{1+e^x}=\sigma(x)$ (symbolic simplification reveals the sigmoid).

**Matrix/vector**: SymPy handles matrix expressions via `MatrixSymbol` (limited); manual differential rules are usually used for matrix calculus.

**Hybrid approach**: derive formulas symbolically for small, fixed components, then plug them into AD as custom gradients.

## 5. Syntax, rules and mathematics

- Exact (no truncation or rounding errors from differentiation itself).
- Result depends on the form of the input expression; simplification is not unique or always possible.
- Cost may grow exponentially in expression depth without CSE.
- Differentiation is linear and obeys the same rules as hand calculus.
- Cannot differentiate through arbitrary programs (loops, data-dependent branches) unless expressed symbolically.

**SymPy**: `sp.diff`, `sp.simplify`, `sp.cse`, `sp.lambdify`, `sp.hessian`, `sp.Matrix.jacobian`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`sp.diff(expr, x, n)`; use `sp.symbols('x', real=True/positive=True)` for assumptions (affects simplification); `sp.lambdify([vars], expr, 'numpy')` to evaluate fast; `sp.cse(exprs)` to share subexpressions.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
import time

x, y = sp.symbols('x y', real=True)
print("softplus derivative:", sp.simplify(sp.diff(sp.log(1 + sp.exp(x)), x)))
print("sigmoid derivative :", sp.simplify(sp.diff(1 / (1 + sp.exp(-x)), x)))
print("tanh derivative    :", sp.simplify(sp.diff(sp.tanh(x), x)))

# gradient, Hessian and critical points of a small model
f = x**4 - 2 * x**2 + y**2 + x * y
grad = [sp.diff(f, v) for v in (x, y)]
print("critical points:", sp.solve(grad, [x, y], dict=True))
print("Hessian:", sp.hessian(f, (x, y)))

# lambdify: symbolic derivative compiled to fast NumPy code
df = sp.lambdify(x, sp.diff(sp.sin(x) * sp.exp(-x**2), x), 'numpy'); xs = np.linspace(-2, 2, 5)
print("compiled derivative at sample points:", np.round(df(xs), 6))

# expression swell: derivative size grows quickly for repeated composition
expr = x
for depth in range(1, 7):
    expr = sp.sin(expr) * expr + sp.exp(expr)
    d = sp.diff(expr, x)
    print(f"depth {depth}: expression nodes {sp.count_ops(expr):>3}, derivative nodes {sp.count_ops(d):>6}", end="")
    reps, red = sp.cse(d); print(f" -> after CSE {sum(sp.count_ops(r[1]) for r in reps) + sp.count_ops(red[0]):>4}")

# speed comparison on a deep composition: symbolic derivative (compiled) vs finite differences
g_expr = x
for _ in range(4): g_expr = sp.tanh(g_expr * 1.1) + sp.sin(g_expr)
g = sp.lambdify(x, g_expr, 'numpy'); dg = sp.lambdify(x, sp.diff(g_expr, x), 'numpy')
xv = np.linspace(-2, 2, 200001)
t0 = time.time(); a = dg(xv); t_sym = time.time() - t0
t0 = time.time(); b = (g(xv + 1e-6) - g(xv - 1e-6)) / 2e-6; t_fd = time.time() - t0
print("symbolic vs finite-difference max diff:", np.abs(a - b).max(), "| time ratio:", np.round(t_sym / t_fd, 2))

# Jacobian of a vector function symbolically
r, th = sp.symbols('r theta', positive=True)
print("polar Jacobian determinant:", sp.simplify(sp.Matrix([r * sp.cos(th), r * sp.sin(th)]).jacobian([r, th]).det()))

# simplification is not unique: different but equal forms
e1 = sp.diff(sp.sin(x)**2, x); print("derivative of sin^2:", e1, "| equals sin(2x):", sp.simplify(e1 - sp.sin(2 * x)) == 0)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Treating the symbolic result as automatically simple (use `simplify`, `cse`).
- Forgetting variable assumptions (real/positive) so simplification stalls.
- Using symbolic differentiation for large networks (expression swell).
- Assuming two correct-looking derivatives must look identical.
- Evaluating huge symbolic expressions with `subs` repeatedly (slow; use `lambdify`).

## 9. Edge cases

- Non-smooth functions (`Abs`, `Max`) produce `Piecewise`/`sign`/`Heaviside` terms.
- Functions defined by algorithms (loops, recursion, data structures) are not expressions.
- Matrix calculus with non-commutative symbols is limited.
- Floating-point constants inside expressions may hinder simplification.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]] — automatic differentiation avoids expression swell
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/34 - Numerical Differentiation|Numerical Differentiation]] — numerical differentiation approximates instead
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/03 - Differentiation Rules|Differentiation Rules]] — the rules being automated
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/36 - Gradient Checking|Gradient Checking]] — gradient checking uses symbolic or AD references
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/21 - Gradient of Scalar Functions|Gradient of Scalar Functions]] — derived formulas for losses
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]] — symbolic Taylor series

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/32 - Computational Graphs|Computational Graphs]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/34 - Numerical Differentiation|Numerical Differentiation]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
