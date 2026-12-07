import os
import numpy as np
import pandas as pd
import matplotlib
from scipy.spatial import ConvexHull

SHOW = False
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "retail_price.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

PRODUCT_ID = None
MIN_ROWS = 10
MIN_UNIQUE_PRICES = 8
N_POINTS = 150

def out_path(name):
    return os.path.join(OUT_DIR, name)

def finish_fig(fig, name):
    fig.tight_layout()
    fig.savefig(out_path(name), dpi=200)
    print("Saved:", out_path(name))
    if SHOW:
        plt.show()
    plt.close(fig)

def load_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            "retail_price.csv not found. Download it from the Kaggle dataset "
            "'Retail Price Optimization' and put it next to main.py"
        )
    df = pd.read_csv(DATA_FILE)
    needed = {"product_id", "qty", "unit_price", "total_price"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in retail_price.csv: {missing}")
    return df

def select_product(df):
    if PRODUCT_ID is not None:
        return PRODUCT_ID
    best_id, best_score = None, 0
    for pid, g in df.groupby("product_id"):
        if len(g) < MIN_ROWS or g["unit_price"].nunique() < MIN_UNIQUE_PRICES:
            continue
        worst = max(
            np.corrcoef(g["unit_price"].drop(i), g["qty"].drop(i))[0, 1]
            for i in g.index
        )
        if worst < best_score:
            best_id, best_score = pid, worst
    if best_id is None:
        raise ValueError("No product with a negative price-demand relation found")
    return best_id

_cache = {}

def get_params():
    if _cache:
        return _cache
    df = load_data()
    pid = select_product(df)
    g = df[df["product_id"] == pid].copy()

    slope, intercept = np.polyfit(g["unit_price"], g["qty"], 1)
    a, b = float(intercept), float(-slope)
    if b <= 0 or a <= 0:
        raise ValueError(f"Product {pid}: demand fit is not decreasing, choose another")
    r2 = float(np.corrcoef(g["unit_price"], g["qty"])[0, 1] ** 2)

    p_min = float(g["unit_price"].min())
    p_max = float(g["unit_price"].max())
    capacity = float(g["qty"].max())
    p_lo = max(p_min, (a - capacity) / b)
    p_hi = min(p_max, a / b)
    if p_lo >= p_hi:
        raise ValueError("Empty feasible interval, choose another product")

    p_mid = (p_lo + p_hi) / 2
    c = b / (3 * p_mid)

    _cache.update(dict(df=g, product_id=pid, a=a, b=b, c=c, r2=r2,
                       p_min=p_min, p_max=p_max, capacity=capacity,
                       p_lo=p_lo, p_hi=p_hi, p_mid=p_mid))
    return _cache

def revenue_original(p, a, b):
    return a * p - b * p ** 2

def revenue_non_convex(p, a, b, c):
    return a * p - b * p ** 2 + c * p ** 3

def get_table():
    P = get_params()
    a, b, c = P["a"], P["b"], P["c"]
    price = np.linspace(P["p_lo"], P["p_hi"], N_POINTS)
    return pd.DataFrame({
        "price": price,
        "demand": a - b * price,
        "revenue": revenue_original(price, a, b),
        "non_convex_demand": a - b * price + c * price ** 2,
        "non_convex_revenue": revenue_non_convex(price, a, b, c),
        "restored_revenue": revenue_original(price, a, b),
    })

def restored_price_range():
    P = get_params()
    a, b, c = P["a"], P["b"], P["c"]
    lo = P["p_lo"]
    disc = b ** 2 - 4 * c * (a - P["capacity"])
    if disc > 0:
        lo = max(lo, (b - np.sqrt(disc)) / (2 * c))
    return float(lo), float(P["p_mid"])

def get_restored_table():
    P = get_params()
    a, b, c = P["a"], P["b"], P["c"]
    lo, hi = restored_price_range()
    price = np.linspace(lo, hi, N_POINTS)
    return pd.DataFrame({
        "price": price,
        "non_convex_demand": a - b * price + c * price ** 2,
        "restored_revenue": revenue_non_convex(price, a, b, c),
    })

def select_top_products(df, n):
    ranked = []
    for pid, g in df.groupby("product_id"):
        if len(g) < MIN_ROWS or g["unit_price"].nunique() < MIN_UNIQUE_PRICES:
            continue
        worst = max(
            np.corrcoef(g["unit_price"].drop(i), g["qty"].drop(i))[0, 1]
            for i in g.index
        )
        if worst < 0:
            ranked.append((worst, pid))
    ranked.sort()
    return [pid for _, pid in ranked[:n]]

N_PRODUCTS = 4
CAPACITY_SHARE = 0.8

_multi_cache = {}

def get_multi_params():
    if _multi_cache:
        return _multi_cache
    df = load_data()
    items = []
    for pid in select_top_products(df, N_PRODUCTS + 3):
        g = df[df["product_id"] == pid]
        slope, intercept = np.polyfit(g["unit_price"], g["qty"], 1)
        a_i, b_i = float(intercept), float(-slope)
        if a_i <= 0 or b_i <= 0:
            continue
        p_min = float(g["unit_price"].min())
        p_max = float(g["unit_price"].max())
        cap = float(g["qty"].max())
        p_lo = max(p_min, (a_i - cap) / b_i)
        p_hi = min(p_max, a_i / b_i)
        if p_lo >= p_hi:
            continue
        p_free = min(max(a_i / (2 * b_i), p_lo), p_hi)
        items.append(dict(pid=pid, a=a_i, b=b_i, p_min=p_min, p_max=p_max,
                          cap=cap, p_free=p_free, d_free=a_i - b_i * p_free,
                          n_rows=len(g), p_obs_min=float(g["unit_price"].min()),
                          p_obs_max=float(g["unit_price"].max())))
        if len(items) == N_PRODUCTS:
            break
    total_cap = CAPACITY_SHARE * sum(it["d_free"] for it in items)
    _multi_cache.update(dict(items=items, total_capacity=float(total_cap)))
    return _multi_cache

def hull_report(price, rev):
    price, rev = np.asarray(price), np.asarray(rev)
    pts = np.column_stack([(price - price.min()) / np.ptp(price),
                           (rev - rev.min()) / np.ptp(rev)])
    h = ConvexHull(pts)
    inside = len(pts) - len(h.vertices)
    if inside == 0:
        mid = len(price) // 2
        chord = rev[0] + (rev[-1] - rev[0]) * (price[mid] - price[0]) / (price[-1] - price[0])
        kind = "concave (all points on the hull, curve above the chord)" if rev[mid] > chord \
            else "convex (all points on the hull, curve below the chord)"
    else:
        kind = "NOT convex and NOT concave (some points are inside the hull)"
    return dict(n_points=len(pts), n_vertices=len(h.vertices), inside=inside,
                vertices=h.vertices, kind=kind)

def plot_case(ax, price, rev, title, color):
    pts = np.column_stack([price, rev])
    rep = hull_report(price, rev)
    hv = pts[rep["vertices"]]
    hv = np.vstack([hv, hv[0]])
    ax.scatter(price, rev, s=8, color=color, label="Revenue points", zorder=3)
    ax.plot(hv[:, 0], hv[:, 1], "r--", lw=1.2, label="Convex hull")
    ax.set_xlabel("Price")
    ax.set_ylabel("Revenue")
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower center", fontsize=8)
    return rep
