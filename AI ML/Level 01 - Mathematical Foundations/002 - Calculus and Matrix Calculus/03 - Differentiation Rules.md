---
title: "Differentiation Rules"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Differentiation Rules

## 1. What is it?

**Differentiation rules** are the algebraic shortcuts that let you compute derivatives of complicated expressions from a small table of basic ones: constant, power, sum/difference, constant multiple, product, quotient, chain rule, and the derivatives of elementary functions. Together they make differentiation a *mechanical* procedure, the reason symbolic and automatic differentiation exist.

Intuition: complicated functions are built from simple pieces by addition, multiplication, division and composition; each construction has a rule for how derivatives combine.

## 2. Why does it exist?

Backpropagation is nothing more than these rules applied systematically through a computational graph. Knowing them lets you derive gradients of losses by hand (essential for debugging and for custom layers), recognize shortcuts (e.g. softmax + cross-entropy gives $\hat y-y$), and validate autodiff output.

## 3. When should I use it?

- Deriving gradients of loss functions and activations by hand.
- Checking autodiff or numerical gradients.
- Simplifying expressions before optimizing (log-derivative trick, logarithmic differentiation).
- Writing custom backward passes.

## 4. How does it work?

**Table**: $(c)'=0$; $(x^n)'=nx^{n-1}$; $(e^x)'=e^x$; $(\ln|x|)'=1/x$; $(\sin x)'=\cos x$; $(\cos x)'=-\sin x$; $(\tan x)'=\sec^2x$; $(\arctan x)'=\frac1{1+x^2}$; $(\sqrt x)'=\frac1{2\sqrt x}$; $(a^x)'=a^x\ln a$.

**Rules**: linearity $(af+bg)'=af'+bg'$; product $(fg)'=f'g+fg'$; quotient $(\tfrac fg)'=\tfrac{f'g-fg'}{g^2}$; chain $(f\circ g)'=f'(g)\,g'$; inverse function $(f^{-1})'(y)=1/f'(x)$; power with variable exponent via logs.

**Logarithmic differentiation**: for $y=x^x$, $\ln y=x\ln x\Rightarrow y'/y=\ln x+1\Rightarrow y'=x^x(\ln x+1)$. Useful for products/powers.

**Worked example**: $f(x)=\dfrac{e^{x^2}\sin x}{1+x}$. Use product and quotient together: numerator derivative $e^{x^2}(2x\sin x+\cos x)$, then quotient rule.

## 5. Syntax, rules and mathematics

- Sum/linearity, product, quotient, chain as above.
- Generalized product rule: $(f_1\cdots f_n)'=\sum_if_i'\prod_{j\ne i}f_j$.
- Logarithmic derivative: $(\ln f)'=f'/f$.
- Inverse functions: $(\arcsin x)'=\frac1{\sqrt{1-x^2}}$, $(\ln x)'=1/x$ from $(e^y)'=e^y$.
- Higher derivatives (Leibniz): $(fg)^{(n)}=\sum_k\binom nkf^{(k)}g^{(n-k)}$.
- Parametric: $\frac{dy}{dx}=\frac{dy/dt}{dx/dt}$.
- Implicit: differentiate both sides, solve for $y'$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`sp.diff(expr, x)`, `sp.simplify`, `sp.lambdify` to convert to a NumPy function. Use `sp.diff` for verification, not for production gradients.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x, a = sp.symbols('x a', positive=True)
exprs = {"power": x**5, "exp": sp.exp(3 * x), "log": sp.log(x**2 + 1), "product": x**2 * sp.sin(x),
         "quotient": sp.exp(x) / (1 + x), "chain": sp.sin(sp.exp(x**2)), "x^x": x**x, "arctan": sp.atan(x)}
for name, e in exprs.items():
    print(f"{name:>9}: d/dx = {sp.simplify(sp.diff(e, x))}")

# verify each rule against a numerical derivative
def numeric(f, t, h=1e-6): return (f(t + h) - f(t - h)) / (2 * h)
for name, e in exprs.items():
    fe = sp.lambdify(x, e, 'numpy'); de = sp.lambdify(x, sp.diff(e, x), 'numpy')
    t = 1.3; assert abs(numeric(fe, t) - de(t)) < 1e-5, name
print("all symbolic derivatives match central differences")

# logarithmic differentiation of a product of powers
y = x**2 * sp.sin(x)**3 / (1 + x)**4
ld = sp.simplify(y * sp.diff(sp.log(y), x))
print("log-differentiation equals direct:", sp.simplify(ld - sp.diff(y, x)) == 0)

# generalized product rule
fs = [sp.sin(x), sp.exp(x), x**3]
direct = sp.diff(sp.Mul(*fs), x)
rule = sum(sp.diff(fs[i], x) * sp.Mul(*[fs[j] for j in range(3) if j != i]) for i in range(3))
print("generalized product rule:", sp.simplify(direct - rule) == 0)

# Leibniz rule for the 4th derivative
f, g = sp.sin(x), sp.exp(2 * x)
lhs = sp.diff(f * g, x, 4); rhs = sum(sp.binomial(4, k) * sp.diff(f, x, k) * sp.diff(g, x, 4 - k) for k in range(5))
print("Leibniz rule:", sp.simplify(lhs - rhs) == 0)

# softmax cross-entropy gradient shortcut: dL/dz = p - y
z = np.array([1.0, 2.0, 0.5]); yv = np.array([0.0, 1.0, 0.0])
p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
L = lambda zz: -np.log(np.exp(zz - zz.max()) / np.exp(zz - zz.max()).sum())[1]
num = np.array([(L(z + 1e-6 * e) - L(z - 1e-6 * e)) / 2e-6 for e in np.eye(3)])
print("p - y:", (p - yv).round(6), "| numeric:", num.round(6))

# parametric derivative: x=cos t, y=sin t -> dy/dx = -cot t
t = sp.symbols('t'); print("dy/dx for the circle:", sp.simplify(sp.diff(sp.sin(t), t) / sp.diff(sp.cos(t), t)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Differentiating $x^x$ or $f(x)^{g(x)}$ with the power rule instead of logarithmic differentiation.
- Forgetting the inner derivative in compositions.
- Sign errors in quotient rule numerator ($f'g-fg'$, not $fg'-f'g$).
- Treating $(fg)'=f'g'$.
- Algebra slips when simplifying; verify numerically.
- Differentiating with respect to the wrong variable when several appear.

## 9. Edge cases

- Rules apply only where functions are differentiable (e.g. $\ln|x|$ for $x\ne0$).
- $x^n$ with $n=0$: derivative 0 even at $x=0$; $x^x$ requires $x>0$.
- Absolute value, max/ReLU: rules apply piecewise, with subgradients at kinks.
- Symbolic derivatives can explode in size (expression swell).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/02 - Derivatives|Derivatives]] — the definition behind the rules
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/04 - Chain Rule|Chain Rule]] — chain rule is the most important rule
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/05 - Product and Quotient Rules|Product and Quotient Rules]] — product and quotient rules in detail
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/33 - Symbolic Differentiation|Symbolic Differentiation]] — symbolic differentiation automates these rules
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]] — automatic differentiation applies the rules numerically
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/48 - Softmax and Log-Sum-Exp Derivatives|Softmax and Log-Sum-Exp Derivatives]] — derivative of softmax and log-sum-exp
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/49 - Sigmoid and Tanh Derivatives|Sigmoid and Tanh Derivatives]] — derivatives of sigmoid and tanh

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/02 - Derivatives|Derivatives]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/04 - Chain Rule|Chain Rule]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
