---
title: "Change of Variables"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Change of Variables

## 1. What is it?

The **change of variables** formula (substitution for multiple integrals) transforms an integral under a smooth, invertible map $\mathbf{x}=\mathbf{g}(\mathbf{u})$: $\displaystyle\int_{\mathbf{g}(U)}f(\mathbf{x})\,d\mathbf{x}=\int_Uf(\mathbf{g}(\mathbf{u}))\,\bigl|\det J_{\mathbf{g}}(\mathbf{u})\bigr|\,d\mathbf{u}$. The **Jacobian determinant** $|\det J|$ is the local volume-scaling factor. In one dimension it is ordinary $u$-substitution: $\int f(g(u))g'(u)\,du$.

**Probability version**: if $\mathbf{Y}=\mathbf{g}(\mathbf{X})$ is a smooth bijection, then $p_{\mathbf{Y}}(\mathbf{y})=p_{\mathbf{X}}(\mathbf{g}^{-1}(\mathbf{y}))\,|\det J_{\mathbf{g}^{-1}}(\mathbf{y})|$, equivalently $\log p_{\mathbf{Y}}(\mathbf{y})=\log p_{\mathbf{X}}(\mathbf{x})-\log|\det J_{\mathbf{g}}(\mathbf{x})|$.

Intuition: stretching coordinates changes volumes; to keep the integral (or total probability) unchanged, you must correct by how much the map stretches volume.

## 2. Why does it exist?

It is the mathematical basis of normalizing flows, the reparameterization trick, density transformations (log-normal from normal, Box-Muller), polar/spherical coordinates for integrals, whitening ($\det$ of the transform), and many derivations of the multivariate Gaussian normalization. Flow architectures are designed so that $\log|\det J|$ is cheap (triangular Jacobians, coupling layers).

## 3. When should I use it?

- Normalizing flows (RealNVP, Glow, MAF): exact likelihood via $\log|\det J|$.
- Transforming random variables (e.g. exp, softplus, affine maps).
- Evaluating integrals in polar, cylindrical, spherical coordinates.
- Reparameterizing integrals for variance reduction/importance sampling.

## 4. How does it work?

**Polar**: $x=r\cos\theta,y=r\sin\theta$, $dA=r\,dr\,d\theta$. The Gaussian integral: $\left(\int e^{-x^2}dx\right)^2=\int_0^{2\pi}\int_0^\infty e^{-r^2}r\,dr\,d\theta=\pi$, hence $\sqrt\pi$.

**Spherical**: $dV=\rho^2\sin\phi\,d\rho\,d\phi\,d\theta$. **$n$-ball volume** and surface area via radial integration.

**Linear map** $\mathbf{x}=A\mathbf{u}$: $d\mathbf{x}=|\det A|d\mathbf{u}$. Affine flow $\mathbf{y}=\boldsymbol\mu+L\mathbf{z}$ with $\mathbf{z}\sim\mathcal{N}(0,I)$: $\log p(\mathbf{y})=\log\mathcal{N}(\mathbf{z};0,I)-\sum\log L_{ii}$, giving $\mathcal{N}(\boldsymbol\mu,LL^\top)$.

**Univariate transform**: $Y=g(X)$ monotone: $p_Y(y)=p_X(g^{-1}(y))\left|\frac{dg^{-1}}{dy}\right|$. Example: $Y=e^X$ with $X\sim\mathcal{N}$ gives the log-normal.

**Flow design**: coupling layers $y_{1:d}=x_{1:d}$, $y_{d+1:n}=x_{d+1:n}\circ e^{s(x_{1:d})}+t(x_{1:d})$ have triangular Jacobians with $\log|\det J|=\sum s$.

## 5. Syntax, rules and mathematics

- $|\det J_{\mathbf{g}^{-1}}|=1/|\det J_{\mathbf{g}}|$.
- Composition: $\log|\det J_{g_2\circ g_1}|=\log|\det J_{g_2}|+\log|\det J_{g_1}|$.
- Triangular Jacobian: $\det=\prod$ diagonal.
- The map must be a diffeomorphism (smooth bijection with smooth inverse) on the region (up to measure zero).
- Sum over branches for non-injective maps: $p_Y(y)=\sum_ip_X(x_i)/|g'(x_i)|$.
- Entropy change: $H(\mathbf{Y})=H(\mathbf{X})+\mathbb{E}\log|\det J_{\mathbf{g}}|$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

For flows: $\log|\det J|$ cost: $O(n^3)$ generic, $O(n)$ for triangular/coupling structures. Libraries: `torch.distributions.TransformedDistribution`, `nflows`, `zuko`.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy import stats
from scipy.integrate import dblquad

# Jacobian determinants for standard coordinate changes
r, th, ph = sp.symbols('r theta phi', positive=True)
pol = sp.Matrix([r * sp.cos(th), r * sp.sin(th)]); print("polar |det J|:", sp.simplify(pol.jacobian([r, th]).det()))
sph = sp.Matrix([r * sp.sin(ph) * sp.cos(th), r * sp.sin(ph) * sp.sin(th), r * sp.cos(ph)])
print("spherical |det J|:", sp.simplify(sph.jacobian([r, ph, th]).det()))

# Gaussian integral through polar coordinates
val = dblquad(lambda rr, tt: np.exp(-rr**2) * rr, 0, 2 * np.pi, lambda t: 0, lambda t: 10)[0]
print("∫∫ e^{-x²-y²} = ", val, "= pi; sqrt =", np.sqrt(val), "= int e^{-x²} =", np.sqrt(np.pi))

# density transformation: Y = exp(X) is log-normal
yv = np.linspace(0.2, 4, 6)
p_formula = stats.norm.pdf(np.log(yv)) * (1 / yv)                 # p_X(g^-1(y)) |d g^-1/dy|
print("log-normal via change of variables:", np.allclose(p_formula, stats.lognorm.pdf(yv, s=1)))

# affine flow: y = mu + L z gives N(mu, L L^T)
rng = np.random.default_rng(0); mu = np.array([1.0, -1.0]); Lc = np.array([[1.5, 0.0], [0.7, 0.8]])
z = rng.normal(size=(5, 2)); yv2 = mu + z @ Lc.T
logp_flow = stats.norm.logpdf(z).sum(1) - np.log(np.abs(np.diag(Lc))).sum()
print("affine flow density matches MVN:", np.allclose(logp_flow, stats.multivariate_normal(mu, Lc @ Lc.T).logpdf(yv2)))

# coupling layer: triangular Jacobian, cheap log det, exactly invertible
W1 = rng.normal(size=(1, 1)); s_net = lambda a: np.tanh(W1 @ a); t_net = lambda a: 0.5 * a
def coupling(xv):
    x1, x2 = xv[:1], xv[1:]; s = s_net(x1); y2 = x2 * np.exp(s) + t_net(x1); return np.concatenate([x1, y2]), s.sum()
def inverse(yv_):
    y1, y2 = yv_[:1], yv_[1:]; s = s_net(y1); return np.concatenate([y1, (y2 - t_net(y1)) * np.exp(-s)])
xq = np.array([0.4, -1.2]); yq, logdet = coupling(xq)
Jnum = np.column_stack([(coupling(xq + 1e-6 * e)[0] - coupling(xq - 1e-6 * e)[0]) / 2e-6 for e in np.eye(2)])
print("invertible:", np.allclose(inverse(yq), xq), "| log|det J| analytic:", logdet.round(6), "| numeric:", np.log(abs(np.linalg.det(Jnum))).round(6))

# density of a probability transform integrates to 1
ys = np.linspace(1e-6, 60, 200001); print("∫ p_Y =", np.trapezoid(stats.norm.pdf(np.log(ys)) / ys, ys).round(5))

# surface area and volume of the unit n-sphere via the radial integral
from scipy.special import gamma
for n in (2, 3, 6): print(f"n={n}: surface {2 * np.pi ** (n / 2) / gamma(n / 2):.4f}, volume {np.pi ** (n / 2) / gamma(n / 2 + 1):.4f}")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the Jacobian factor (using $dx=du$).
- Using $\det J$ of the forward map when the inverse map's Jacobian is needed (or vice versa).
- Forgetting the absolute value.
- Applying it to non-invertible maps without summing over preimages.
- Ignoring numerical instability of $\log\det$ for large matrices (use `slogdet`/triangular structure).
- Confusing $J_{\mathbf{g}}$ (outputs wrt inputs) with $J_{\mathbf{g}^{-1}}$.

## 9. Edge cases

- Maps with singular Jacobian at isolated points (e.g. $r=0$ in polar) are fine (measure zero).
- Non-injective maps (e.g. $y=x^2$) need branch sums.
- Discrete variables: no Jacobian term (probability mass is preserved).
- Dimension-changing maps (VAE decoders) do not have a determinant; need different tools.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient and Jacobian background
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — the Jacobian determinant is the volume factor
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/15 - Multiple Integrals|Multiple Integrals]] — multiple integrals are transformed
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/41 - Reparameterization and Pathwise Derivatives|Reparameterization and Pathwise Derivatives]] — reparameterization uses the same change of variables
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/47 - Gamma and Beta Functions|Gamma and Beta Functions]] — gamma and beta functions derived with substitutions
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinants measure volume scaling
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]] — Cholesky gives triangular flows and Gaussians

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/15 - Multiple Integrals|Multiple Integrals]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/17 - Fundamental Theorem of Calculus|Fundamental Theorem of Calculus]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
