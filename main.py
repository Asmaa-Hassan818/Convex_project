import runpy
import os

BASE = os.path.dirname(os.path.abspath(__file__))
steps = [
    "pricing_model.py",
    "convexity_check.py",
    "convex_hull.py",
    "non_convex.py",
    "non_convex_hull.py",
    "restore_convex.py",
]

for s in steps:
    print("\n" + "=" * 20, s, "=" * 20)
    runpy.run_path(os.path.join(BASE, s), run_name="__main__")
