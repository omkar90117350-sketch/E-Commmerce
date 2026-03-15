"""
CommerceIQ Lite — ML Prediction & AI Insights Engine
Linear Regression for revenue forecasting + rule-based AI insights
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import warnings

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
# REVENUE PREDICTION
# ──────────────────────────────────────────────

def predict_next_month_revenue(sales_rows):
    """
    Fit a linear regression on monthly revenue and predict the next month.
    Returns dict with prediction info.
    """
    if not sales_rows:
        return {"error": "No data available"}

    df = pd.DataFrame(sales_rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0)
    df["month"] = df["date"].dt.to_period("M").astype(str)

    monthly = df.groupby("month")["revenue"].sum().reset_index().sort_values("month")

    if len(monthly) < 2:
        # Fallback: just return average
        avg = float(df["revenue"].sum())
        return {
            "predicted_revenue": round(avg, 2),
            "next_month": "Next Month",
            "confidence": "low",
            "months_used": len(monthly),
            "trend": "stable",
            "change_pct": 0.0,
        }

    X = np.arange(len(monthly)).reshape(-1, 1)
    y = monthly["revenue"].values

    # Use polynomial if enough data points
    if len(monthly) >= 4:
        poly = PolynomialFeatures(degree=2)
        X_poly = poly.fit_transform(X)
        model = LinearRegression()
        model.fit(X_poly, y)
        next_X = poly.transform([[len(monthly)]])
        pred = float(model.predict(next_X)[0])
    else:
        model = LinearRegression()
        model.fit(X, y)
        pred = float(model.predict([[len(monthly)]])[0])

    pred = max(pred, 0)
    last_rev = float(monthly["revenue"].iloc[-1])
    change_pct = ((pred - last_rev) / last_rev * 100) if last_rev > 0 else 0.0

    # Compute next month label
    last_period = pd.Period(monthly["month"].iloc[-1], freq="M")
    next_month_label = str(last_period + 1)

    confidence = "high" if len(monthly) >= 6 else "medium" if len(monthly) >= 3 else "low"
    trend = "up" if change_pct > 2 else "down" if change_pct < -2 else "stable"

    return {
        "predicted_revenue": round(pred, 2),
        "next_month": next_month_label,
        "confidence": confidence,
        "months_used": len(monthly),
        "trend": trend,
        "change_pct": round(change_pct, 1),
        "monthly_history": monthly.to_dict("records"),
    }


# ──────────────────────────────────────────────
# PRODUCT DEMAND PREDICTION
# ──────────────────────────────────────────────

def predict_product_demand(sales_rows, top_n=8):
    """
    For each top product, predict next month quantity using linear regression.
    Returns list of product demand forecasts.
    """
    if not sales_rows:
        return []

    df = pd.DataFrame(sales_rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0)
    df["month"] = df["date"].dt.to_period("M").astype(str)

    top_products = (
        df.groupby("product_name")["quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )

    results = []
    for product in top_products:
        pdata = df[df["product_name"] == product]
        monthly = (
            pdata.groupby("month")["quantity"].sum().reset_index().sort_values("month")
        )

        if len(monthly) < 2:
            current_qty = int(monthly["quantity"].sum())
            results.append({
                "product": product,
                "current_qty": current_qty,
                "predicted_qty": current_qty,
                "change_pct": 0.0,
                "trend": "stable",
            })
            continue

        X = np.arange(len(monthly)).reshape(-1, 1)
        y = monthly["quantity"].values
        model = LinearRegression()
        model.fit(X, y)
        pred_qty = max(0, float(model.predict([[len(monthly)]])[0]))

        last_qty = float(monthly["quantity"].iloc[-1])
        change_pct = ((pred_qty - last_qty) / last_qty * 100) if last_qty > 0 else 0.0
        trend = "up" if change_pct > 5 else "down" if change_pct < -5 else "stable"

        results.append({
            "product": product,
            "current_qty": int(monthly["quantity"].sum()),
            "predicted_qty": round(pred_qty, 1),
            "change_pct": round(change_pct, 1),
            "trend": trend,
        })

    return results


# ──────────────────────────────────────────────
# AI BUSINESS INSIGHTS
# ──────────────────────────────────────────────

def generate_insights(sales_rows):
    """
    Rule-based AI insight generation that reads real data patterns.
    Returns list of insight dicts with icon, title, body, severity.
    """
    if not sales_rows:
        return []

    df = pd.DataFrame(sales_rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0)
    df["month"] = df["date"].dt.to_period("M").astype(str)

    insights = []
    total_rev = df["revenue"].sum()

    # 1. Top category dominance
    cat_rev = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    if len(cat_rev) > 0:
        top_cat = cat_rev.index[0]
        top_pct = (cat_rev.iloc[0] / total_rev * 100) if total_rev > 0 else 0
        if top_pct > 50:
            insights.append({
                "icon": "🏆",
                "title": f"{top_cat} Dominates Revenue",
                "body": f"{top_cat} accounts for {top_pct:.0f}% of total revenue. "
                        f"Consider diversifying or doubling down on this category.",
                "severity": "info",
            })

    # 2. Regional trend
    region_monthly = df.groupby(["location", "month"])["revenue"].sum().reset_index()
    months = sorted(df["month"].unique())
    if len(months) >= 2:
        prev_m, last_m = months[-2], months[-1]
        reg_prev = region_monthly[region_monthly["month"] == prev_m].set_index("location")["revenue"]
        reg_last = region_monthly[region_monthly["month"] == last_m].set_index("location")["revenue"]
        combined = pd.concat([reg_prev, reg_last], axis=1, keys=["prev", "last"]).fillna(0)
        declining = combined[combined["last"] < combined["prev"] * 0.85]
        growing = combined[combined["last"] > combined["prev"] * 1.15]
        if len(declining) > 0:
            reg_name = declining.index[0]
            insights.append({
                "icon": "📉",
                "title": f"Declining Sales in {reg_name}",
                "body": f"{reg_name} shows a notable sales decline between {prev_m} and {last_m}. "
                        f"Consider targeted promotions or investigate logistics issues.",
                "severity": "warning",
            })
        if len(growing) > 0:
            reg_name = growing.index[0]
            insights.append({
                "icon": "📈",
                "title": f"Strong Growth in {reg_name}",
                "body": f"{reg_name} is experiencing accelerated growth. "
                        f"Consider increasing inventory and marketing spend in this region.",
                "severity": "success",
            })

    # 3. Slow-moving products
    product_qty = df.groupby("product_name")["quantity"].sum().sort_values()
    if len(product_qty) >= 3:
        slow_threshold = product_qty.quantile(0.2)
        slow_products = product_qty[product_qty <= slow_threshold].head(3).index.tolist()
        if slow_products:
            insights.append({
                "icon": "🐌",
                "title": "Slow-Moving Inventory Detected",
                "body": f"Products with low velocity: {', '.join(slow_products[:2])}. "
                        f"Consider bundle deals or clearance promotions.",
                "severity": "warning",
            })

    # 4. Revenue momentum
    monthly_rev = df.groupby("month")["revenue"].sum().sort_values(index_col=False) if False else \
                  df.groupby("month")["revenue"].sum().reset_index().sort_values("month")
    if len(monthly_rev) >= 3:
        recent = monthly_rev["revenue"].iloc[-1]
        prev = monthly_rev["revenue"].iloc[-2]
        oldest = monthly_rev["revenue"].iloc[0]
        overall_growth = ((recent - oldest) / oldest * 100) if oldest > 0 else 0
        if overall_growth > 20:
            insights.append({
                "icon": "🚀",
                "title": "Strong Revenue Momentum",
                "body": f"Revenue has grown {overall_growth:.0f}% since your earliest recorded month. "
                        f"Business trajectory looks healthy.",
                "severity": "success",
            })
        mom_change = ((recent - prev) / prev * 100) if prev > 0 else 0
        if mom_change < -15:
            insights.append({
                "icon": "⚠️",
                "title": "Month-over-Month Revenue Drop",
                "body": f"Last month revenue dropped {abs(mom_change):.0f}% compared to the previous month. "
                        f"Investigate potential causes immediately.",
                "severity": "danger",
            })

    # 5. Customer concentration
    cust_rev = df.groupby("customer_id")["revenue"].sum().sort_values(ascending=False)
    if len(cust_rev) >= 5:
        top_5_share = cust_rev.head(5).sum() / total_rev * 100 if total_rev > 0 else 0
        if top_5_share > 60:
            insights.append({
                "icon": "👥",
                "title": "High Customer Concentration Risk",
                "body": f"Top 5 customers generate {top_5_share:.0f}% of revenue. "
                        f"Diversify your customer base to reduce dependency risk.",
                "severity": "warning",
            })

    # 6. Best performing SKU
    top_product = df.groupby("product_name")["revenue"].sum().idxmax()
    top_rev = df.groupby("product_name")["revenue"].sum().max()
    top_share = (top_rev / total_rev * 100) if total_rev > 0 else 0
    insights.append({
        "icon": "⭐",
        "title": f"Star Product: {top_product}",
        "body": f"{top_product} is your best performer, contributing {top_share:.1f}% of total revenue. "
                f"Ensure consistent stock availability.",
        "severity": "success",
    })

    return insights[:6]  # Return max 6 insights


# ──────────────────────────────────────────────
# INVENTORY INTELLIGENCE
# ──────────────────────────────────────────────

def inventory_intelligence(sales_rows):
    """
    Classify products into: Star, Rising, Stable, Slow-Mover, At-Risk
    """
    if not sales_rows:
        return {"stars": [], "rising": [], "slow": [], "atrisk": []}

    df = pd.DataFrame(sales_rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0)
    df["month"] = df["date"].dt.to_period("M").astype(str)

    months = sorted(df["month"].unique())
    product_stats = df.groupby("product_name").agg(
        total_revenue=("revenue", "sum"),
        total_qty=("quantity", "sum"),
        months_active=("month", "nunique"),
    ).reset_index()

    rev_median = product_stats["total_revenue"].median()
    qty_median = product_stats["total_qty"].median()

    classifications = {"stars": [], "rising": [], "slow": [], "atrisk": []}

    for _, row in product_stats.iterrows():
        p = row["product_name"]
        if len(months) >= 2:
            prev_m, last_m = months[-2], months[-1]
            prev_qty = df[(df["product_name"] == p) & (df["month"] == prev_m)]["quantity"].sum()
            last_qty = df[(df["product_name"] == p) & (df["month"] == last_m)]["quantity"].sum()
            growth = ((last_qty - prev_qty) / prev_qty * 100) if prev_qty > 0 else 0
        else:
            growth = 0

        is_high_rev = row["total_revenue"] > rev_median
        is_high_qty = row["total_qty"] > qty_median

        if is_high_rev and is_high_qty:
            classifications["stars"].append({"product": p, "revenue": round(row["total_revenue"], 2), "qty": int(row["total_qty"])})
        elif growth > 15:
            classifications["rising"].append({"product": p, "growth_pct": round(growth, 1), "qty": int(row["total_qty"])})
        elif not is_high_rev and not is_high_qty:
            if growth < -10:
                classifications["atrisk"].append({"product": p, "decline_pct": round(abs(growth), 1)})
            else:
                classifications["slow"].append({"product": p, "revenue": round(row["total_revenue"], 2)})

    # Cap lists
    for k in classifications:
        classifications[k] = classifications[k][:5]

    return classifications
