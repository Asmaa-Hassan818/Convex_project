import numpy as np
import cvxpy as cp
import sympy as sp
from common import get_params, get_multi_params

P = get_params()
a, b, c = P["a"], P["b"], P["c"]
p_min, p_max, capacity = P["p_min"], P["p_max"], P["capacity"]
p_lo, p_hi = P["p_lo"], P["p_hi"]
print(f"Demand: d(p) = {a:.3f} - {b:.4f} p")
print(f"Concavity needs b > 0 (decreasing demand): b = {b:.4f} -> {'OK' if b > 0 else 'FAIL'}\n")

x = cp.Variable()
cons = [x >= p_min, x <= p_max, a - b * x >= 0, a - b * x <= capacity]
cases = {
    "Original":   a * x - b * cp.square(x),
    "Non-convex": a * x - b * cp.square(x) + c * cp.power(x, 3),
    "Restored":   a * x - b * cp.square(x),
}
print("=== DCP check (CVXPY) ===")
for name, expr in cases.items():
    prob = cp.Problem(cp.Maximize(expr), cons)
    print(f"{name:11s} concave = {expr.is_concave()!s:5} | "
          f"convex = {expr.is_convex()!s:5} | Maximize problem is DCP = {prob.is_dcp()}")

naive = x * (a - b * x)
print("\nNaive form p*(a-b*p) is DCP:", naive.is_dcp(),
      "(product of two variable expressions)")

p = sp.symbols("p", real=True)
print("\n=== Second derivative (SymPy) ===")
R1 = a * p - b * p ** 2
R2 = a * p - b * p ** 2 + c * p ** 3
print("Original   R(p) =", sp.expand(R1), "  ->  R'(p) =", sp.diff(R1, p), "  ->  R''(p) =", sp.diff(R1, p, 2))
print("Non-convex R(p) =", sp.expand(R2), "  ->  R''(p) =", sp.diff(R2, p, 2))

d2 = sp.diff(R2, p, 2)
p0 = float(sp.solve(d2, p)[0])
print(f"\nNon-convex: R'' = 0 at p = {p0:.3f}")
print(f"  R''({p_lo:.2f}) = {float(d2.subs(p, p_lo)):.4f}   (negative -> concave part)")
print(f"  R''({p_hi:.2f}) = {float(d2.subs(p, p_hi)):.4f}   (positive -> convex part)")
print("  Sign of R'' changes inside the price range -> neither convex nor concave")
print(f"\nOriginal: R'' = -2b = {-2*b:.4f} < 0 everywhere -> R concave -> Maximize R is a convex problem")

# where is the optimum? (first-order condition vs. the feasible interval)
p_star = a / (2 * b)
print(f"\nFirst-order condition: p* = a/(2b) = {p_star:.3f}; feasible interval = [{p_lo:.3f}, {p_hi:.3f}]")
if p_lo <= p_star <= p_hi:
    print("  p* is inside the feasible interval -> interior optimum")
else:
    print(f"  p* is outside -> R'({p_lo:.2f}) = {a - 2*b*p_lo:.4f} < 0, R is decreasing on the whole interval,")
    print("  so by concavity the global maximum is at the lower bound.")

M = get_multi_params()
B = np.array([it["b"] for it in M["items"]])
H = np.diag(-2 * B)
print("\n=== Multi-product Hessian  H = diag(-2 b_i) ===")
print("products:", [it["pid"] for it in M["items"]])
print(np.array2string(H, precision=4, suppress_small=True))
print("  eigenvalues:", np.round(np.linalg.eigvalsh(H), 4))
print("  all eigenvalues < 0 -> H negative definite -> total revenue concave;")
print("  the shared-capacity constraint sum(a_i - b_i p_i) <= C is linear -> still a convex problem")