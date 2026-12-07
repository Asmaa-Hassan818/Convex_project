import matplotlib.pyplot as plt
from common import get_table, plot_case, finish_fig

df = get_table()
fig, ax = plt.subplots(figsize=(8, 5.5))
rep = plot_case(ax, df["price"], df["non_convex_revenue"],
                "Case 2: Non-convex revenue", "tab:red")
finish_fig(fig, "fig2_non_convex_hull.png")

print("Data points   :", rep["n_points"])
print("Hull vertices :", rep["n_vertices"])
print("Inside hull   :", rep["inside"])
print("Result        :", rep["kind"])
