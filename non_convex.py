import cvxpy as cp
import matplotlib.pyplot as plt
from common import get_params, get_table, finish_fig, out_path

P = get_params()
df = get_table()


df[["price", "demand", "revenue", "non_convex_demand", "non_convex_revenue"]].to_csv(
    out_path("non_convex_data.csv"), index=False)

a, b, c = P["a"], P["b"], P["c"]
print(f"c = {P['c']:.6f}")


x = cp.Variable()
prob_nc = cp.Problem(cp.Maximize(a * x - b * cp.square(x) + c * cp.power(x, 3)),
                     [x >= P["p_min"], x <= P["p_max"]])
print("Non-convex problem is DCP:", prob_nc.is_dcp())

ok = (df["non_convex_demand"] >= 0) & (df["non_convex_demand"] <= P["capacity"])
print(f"Grid points violating the demand/capacity limit with the modified demand: {(~ok).sum()} of {len(df)}")
feas = df[ok]
i = int(feas["non_convex_revenue"].idxmax())
print(f"Best price on the grid (non-convex): {df['price'][i]:.3f}  "
      f"-> revenue {df['non_convex_revenue'][i]:.3f}  (demand {df['non_convex_demand'][i]:.2f})")
if abs(df["price"][i] - feas["price"].max()) < 1e-9 or abs(df["price"][i] - feas["price"].min()) < 1e-9:
    print("The best point is at a price bound, not an interior optimum.")

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(df["price"], df["revenue"], label="Original (concave)")
ax.plot(df["price"], df["non_convex_revenue"], "r", label="Non-convex (+ c p^3)")
ax.set_xlabel("Price"); ax.set_ylabel("Revenue")
ax.set_title("Original vs Non-convex revenue")
ax.grid(True, alpha=.4); ax.legend()
finish_fig(fig, "fig2a_original_vs_nonconvex.png")
