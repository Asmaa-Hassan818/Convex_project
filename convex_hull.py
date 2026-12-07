import matplotlib.pyplot as plt
from common import get_params, get_table, plot_case, finish_fig

df = get_table()
fig, ax = plt.subplots(figsize=(8, 5.5))
rep = plot_case(ax, df["price"], df["revenue"], "Case 1: Original revenue", "tab:blue")
finish_fig(fig, "fig1_original_hull.png")

print("Data points   :", rep["n_points"])
print("Hull vertices :", rep["n_vertices"])
print("Inside hull   :", rep["inside"])
print("Result        :", rep["kind"])


g = get_params()["df"].sort_values("unit_price")
fig_r, ax_r = plt.subplots(figsize=(8, 5.5))
rep_r = plot_case(ax_r, g["unit_price"].to_numpy(), g["total_price"].to_numpy(),
                  "Real data: observed revenue (watches8)", "tab:blue")
finish_fig(fig_r, "fig1b_real_data_hull.png")

print("\n--- Real dataset (observed points) ---")
print("Data points   :", rep_r["n_points"])
print("Hull vertices :", rep_r["n_vertices"])
print("Inside hull   :", rep_r["inside"])
print("Result        :", rep_r["kind"])
