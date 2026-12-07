import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from common import (get_params, get_table, get_restored_table, restored_price_range,
                    plot_case, finish_fig, out_path)

P = get_params()
a, b, c = P["a"], P["b"], P["c"]
df = get_table()

print("--- Restored A: cubic term removed ---")
x = cp.Variable()
cons = [x >= P["p_min"], x <= P["p_max"], a - b * x >= 0, a - b * x <= P["capacity"]]
expr = a * x - b * cp.square(x)
prob = cp.Problem(cp.Maximize(expr), cons)
print("Restored problem is DCP:", prob.is_dcp())
prob.solve()
print(f"Status: {prob.status} | p* = {x.value:.3f} | max revenue = {prob.value:.3f}")

figA, axA = plt.subplots(figsize=(8, 5.5))
repA = plot_case(axA, df["price"], df["restored_revenue"],
                 "Case 3a: Restored revenue (cubic term removed)", "tab:green")
finish_fig(figA, "fig3a_restored_simple_hull.png")
print("Hull vertices:", repA["n_vertices"], "| inside:", repA["inside"], "|", repA["kind"])

lo, hi = restored_price_range()
rt = get_restored_table()
rt.to_csv(out_path("restored_data.csv"), index=False)

print(f"\n--- Restored B: cubic term kept, price restricted to [{lo:.2f}, {hi:.2f}] ---")
d2 = -2 * b + 6 * c * rt["price"].to_numpy()
print(f"max R'' on the interval = {d2.max():.6f}")
i = int(np.argmax(rt["restored_revenue"]))
print(f"Best price on the interval: {rt['price'][i]:.3f} -> revenue {rt['restored_revenue'][i]:.3f}")

fig1, ax1 = plt.subplots(figsize=(8, 5.5))
rep = plot_case(ax1, rt["price"], rt["restored_revenue"],
                "Case 3: Restored revenue (cubic kept, p <= p_mid)", "tab:green")
finish_fig(fig1, "fig3_restored_hull.png")
print("Hull vertices:", rep["n_vertices"], "| inside:", rep["inside"], "|", rep["kind"])

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
cases = [(df["price"], df["revenue"], "1) Original", "tab:blue"),
         (df["price"], df["non_convex_revenue"], "2) Non-convex", "tab:red"),
         (rt["price"], rt["restored_revenue"], "3) Restored (p <= p_mid)", "tab:green")]
print("\n=== Summary ===")
for ax, (xs, ys, title, color) in zip(axes, cases):
    r = plot_case(ax, xs, ys, title, color)
    print(f"{title:25s} hull vertices = {r['n_vertices']:3d} / {r['n_points']} -> {r['kind']}")
fig.suptitle("Price vs Revenue: Original, Non-convex and Restored", fontsize=13)
finish_fig(fig, "three_cases.png")
