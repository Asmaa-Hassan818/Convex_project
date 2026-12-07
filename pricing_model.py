import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from common import get_params, get_table, finish_fig, out_path, load_data, get_multi_params

P = get_params()
a, b = P["a"], P["b"]
p_min, p_max, capacity = P["p_min"], P["p_max"], P["capacity"]

print("Product used      :", P["product_id"])
print(f"Demand fit        : d(p) = {a:.3f} - {b:.4f} * p   (R^2 = {P['r2']:.3f})")
print(f"Price bounds      : {p_min:.2f} <= p <= {p_max:.2f}")
print(f"Capacity          : {capacity:.1f} units")

_g = P["df"]
_loo = max(np.corrcoef(_g["unit_price"].drop(i), _g["qty"].drop(i))[0, 1] for i in _g.index)
print(f"\nModel limits      : fitted on only {len(_g)} rows ({_g['unit_price'].nunique()} distinct prices), R^2 = {P['r2']:.3f}")
print(f"Observed prices   : {_g['unit_price'].min():.1f} .. {_g['unit_price'].max():.1f}")

p = cp.Variable()
demand = a - b * p
constraints = [p >= p_min, p <= p_max, demand >= 0, demand <= capacity]
prob = cp.Problem(cp.Maximize(a * p - b * cp.square(p)), constraints)
prob.solve()

print("\nStatus            :", prob.status)
print(f"Optimal price     : {p.value:.3f}")
print(f"Demand at optimum : {a - b * p.value:.3f}")
print(f"Maximum revenue   : {prob.value:.3f}")
_active = [n_ for n_, v in (("lower price bound", p.value - p_min), ("upper price bound", p_max - p.value),
                           ("capacity", capacity - demand.value)) if abs(v) < 1e-3]
print("Active constraints:", ", ".join(_active) if _active else "none",
      f"(unconstrained optimum a/(2b) = {a / (2 * b):.3f})")

df = get_table()
df[["price", "demand", "revenue"]].to_csv(out_path("pricing_data.csv"), index=False)

g = P["df"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))

ax[0].scatter(g["unit_price"], g["qty"], label="Real data")
x = np.linspace(g["unit_price"].min(), g["unit_price"].max(), 100)
ax[0].plot(x, a - b * x, "r", label="Fitted demand d(p) = a - b p")
ax[0].set_xlabel("Unit price"); ax[0].set_ylabel("Quantity sold")
ax[0].set_title(f"Real data - product {P['product_id']}")
ax[0].grid(True, alpha=.4); ax[0].legend()

ax[1].scatter(g["unit_price"], g["total_price"], label="Observed revenue")
ax[1].plot(df["price"], df["revenue"], "g", label="Model revenue R(p)")
ax[1].axvspan(g["unit_price"].min(), g["unit_price"].max(), color="orange", alpha=0.12,
              label="Observed price range")
ax[1].axvline(p.value, color="gray", ls=":")
ax[1].scatter([p.value], [prob.value], color="red", zorder=5,
              label=f"Optimum p*={p.value:.1f}")
ax[1].set_xlabel("Price"); ax[1].set_ylabel("Revenue")
ax[1].set_title("Price vs Revenue")
ax[1].grid(True, alpha=.4); ax[1].legend()
finish_fig(fig, "fig0_data_and_model.png")


M = get_multi_params()
items, C_total = M["items"], M["total_capacity"]
n = len(items)
A = np.array([it["a"] for it in items])
B = np.array([it["b"] for it in items])
PMIN = np.array([it["p_min"] for it in items])
PMAX = np.array([it["p_max"] for it in items])
CAP = np.array([it["cap"] for it in items])
names = [it["pid"] for it in items]

print()
print(f"Multi-product model: n = {n} products -> {names}")
print(f"Shared capacity C_total = 80% of the independent optimum demand = {C_total:.2f} units")

pv = cp.Variable(n)
dv = A - cp.multiply(B, pv)
revenue_expr = A @ pv - B @ cp.square(pv)
shared = cp.sum(dv) <= C_total
cons_i = [pv >= PMIN, pv <= PMAX, dv >= 0, dv <= CAP]
probM = cp.Problem(cp.Maximize(revenue_expr), cons_i + [shared])
probM.solve()

probF = cp.Problem(cp.Maximize(revenue_expr), cons_i)
probF.solve()
pF = pv.value.copy()
probM.solve()
pM = pv.value.copy()

print("Status            :", probM.status, "| DCP:", probM.is_dcp())
print(f"{'product':12s}{'p (no shared cap)':>20s}{'p (shared cap)':>18s}{'demand':>10s}")
for i in range(n):
    print(f"{names[i]:12s}{pF[i]:20.3f}{pM[i]:18.3f}{A[i] - B[i] * pM[i]:10.3f}")
print(f"Total demand      : {np.sum(A - B * pM):.3f}  (limit {C_total:.3f})")
print(f"Max revenue       : {probM.value:.3f}   (without shared capacity: {probF.value:.3f})")
print(f"Shared-capacity dual (shadow price) = {shared.dual_value:.4f}  "
      f"-> {'ACTIVE (binding)' if shared.dual_value > 1e-6 else 'not active'}")

fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4.8))
xs = np.arange(n); w = 0.38
ax2[0].bar(xs - w / 2, pF, w, label="Without shared capacity")
ax2[0].bar(xs + w / 2, pM, w, label="With shared capacity")
ax2[0].set_xticks(xs); ax2[0].set_xticklabels(names)
ax2[0].set_ylabel("Optimal price"); ax2[0].set_title("Optimal prices")
ax2[0].grid(True, axis="y", alpha=.4); ax2[0].legend()
ax2[1].bar(xs - w / 2, A - B * pF, w, label="Without shared capacity")
ax2[1].bar(xs + w / 2, A - B * pM, w, label="With shared capacity")
ax2[1].set_xticks(xs); ax2[1].set_xticklabels(names)
ax2[1].set_ylabel("Demand (units)")
ax2[1].set_title(f"Demand  (total {np.sum(A - B * pM):.1f} <= C_total = {C_total:.1f})")
ax2[1].grid(True, axis="y", alpha=.4); ax2[1].legend()
finish_fig(fig2, "fig0b_multi_product.png")
