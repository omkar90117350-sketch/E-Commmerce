"""
CommerceIQ Lite — Main Flask Application
AI E-commerce Sales Analytics & Prediction Platform
Run: python app.py  |  Deploy: gunicorn app:app
"""
import os
import io
import re
import json

import pandas as pd
from flask import (
    Flask, request, jsonify, render_template,
    redirect, url_for, abort, send_from_directory
)

from database.db import init_db, workspace_exists, create_workspace, upsert_sales, get_sales, has_data
from ml.prediction import (
    predict_next_month_revenue,
    predict_product_demand,
    generate_insights,
    inventory_intelligence,
)

# ── App Setup ──────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,30}$")

with app.app_context():
    init_db()

REQUIRED_COLS = {
    "order_id", "product_name", "category",
    "quantity", "price", "customer_id", "location", "date"
}


# ── Helpers ────────────────────────────────────────────────────────────────

def fmt_currency(v):
    if v >= 1_000_000:
        return f"₹{v/1_000_000:.1f}M"
    if v >= 1_000:
        return f"₹{v/1_000:.1f}K"
    return f"₹{v:.0f}"


def validate_slug(slug):
    return bool(SLUG_RE.match(slug))


# ── Landing Page ───────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/workspace", methods=["POST"])
def api_create_workspace():
    data = request.get_json(silent=True) or {}
    slug = (data.get("name") or "").strip()

    if not slug:
        return jsonify({"error": "Workspace name is required."}), 400
    if not validate_slug(slug):
        return jsonify({"error": "Name must be 2–31 chars, start with a letter/number, only A-Z 0-9 _ -"}), 400

    existed = workspace_exists(slug)
    if not existed:
        create_workspace(slug)

    return jsonify({
        "redirect": f"/workspace/{slug}/dashboard",
        "is_new": not existed,
        "slug": slug,
    })


# ── Workspace Pages ────────────────────────────────────────────────────────

@app.route("/workspace/<slug>/dashboard")
def dashboard(slug):
    if not workspace_exists(slug):
        return render_template("index.html", error=f'Workspace "{slug}" does not exist.'), 404
    return render_template("dashboard.html", workspace=slug, active="dashboard")


@app.route("/workspace/<slug>/upload")
def upload_page(slug):
    if not workspace_exists(slug):
        return redirect(url_for("index"))
    return render_template("upload.html", workspace=slug, active="upload")


@app.route("/workspace/<slug>/prediction")
def prediction_page(slug):
    if not workspace_exists(slug):
        return redirect(url_for("index"))
    return render_template("prediction.html", workspace=slug, active="prediction")


# ── CSV Upload API ─────────────────────────────────────────────────────────

@app.route("/workspace/<slug>/api/upload", methods=["POST"])
def api_upload(slug):
    if not workspace_exists(slug):
        return jsonify({"error": "Workspace not found"}), 404

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f = request.files["file"]
    if not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are accepted"}), 400

    try:
        content = f.read().decode("utf-8-sig")  # handle BOM
        df = pd.read_csv(io.StringIO(content))
    except Exception as e:
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400

    # Normalize column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        return jsonify({"error": f"Missing columns: {', '.join(sorted(missing))}"}), 400

    # Clean & cast
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    df["revenue"] = df["quantity"] * df["price"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])

    rows = df[list(REQUIRED_COLS) + ["revenue"]].to_dict("records")
    upsert_sales(slug, rows)

    return jsonify({"success": True, "rows_imported": len(rows)})


# ── Analytics API ──────────────────────────────────────────────────────────

@app.route("/workspace/<slug>/api/analytics")
def api_analytics(slug):
    if not workspace_exists(slug):
        return jsonify({"error": "Not found"}), 404

    rows = get_sales(slug)
    if not rows:
        return jsonify({"empty": True})

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0)
    df = df.dropna(subset=["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)

    total_revenue = df["revenue"].sum()
    total_orders = df["order_id"].nunique()
    aov = total_revenue / total_orders if total_orders else 0
    unique_customers = df["customer_id"].nunique()

    # Monthly revenue trend
    monthly = df.groupby("month")["revenue"].sum().reset_index().sort_values("month")

    # Top products (revenue)
    top_products = (df.groupby("product_name")["revenue"]
                    .sum().sort_values(ascending=False).head(8).reset_index())

    # Category performance
    category = df.groupby("category")["revenue"].sum().reset_index().sort_values("revenue", ascending=False)

    # Monthly sales (quantity)
    monthly_qty = df.groupby("month")["quantity"].sum().reset_index().sort_values("month")

    # Regional sales
    regional = (df.groupby("location")["revenue"]
                .sum().sort_values(ascending=False).head(10).reset_index())

    # Customer growth (unique per month)
    cust_growth = df.groupby("month")["customer_id"].nunique().reset_index()
    cust_growth.columns = ["month", "customers"]
    cust_growth = cust_growth.sort_values("month")

    return jsonify({
        "kpi": {
            "total_revenue": round(total_revenue, 2),
            "total_revenue_fmt": fmt_currency(total_revenue),
            "total_orders": total_orders,
            "aov": round(aov, 2),
            "aov_fmt": fmt_currency(aov),
            "unique_customers": unique_customers,
        },
        "monthly_trend": monthly.rename(columns={"revenue": "value"}).to_dict("records"),
        "top_products": top_products.rename(columns={"product_name": "label", "revenue": "value"}).to_dict("records"),
        "category": category.rename(columns={"category": "label", "revenue": "value"}).to_dict("records"),
        "monthly_qty": monthly_qty.rename(columns={"quantity": "value"}).to_dict("records"),
        "regional": regional.rename(columns={"location": "label", "revenue": "value"}).to_dict("records"),
        "customer_growth": cust_growth.to_dict("records"),
    })


# ── Prediction API ─────────────────────────────────────────────────────────

@app.route("/workspace/<slug>/api/prediction")
def api_prediction(slug):
    if not workspace_exists(slug):
        return jsonify({"error": "Not found"}), 404

    rows = get_sales(slug)
    if not rows:
        return jsonify({"empty": True})

    revenue_pred = predict_next_month_revenue(rows)
    demand_pred = predict_product_demand(rows)
    insights = generate_insights(rows)
    inventory = inventory_intelligence(rows)

    return jsonify({
        "revenue_prediction": revenue_pred,
        "demand_prediction": demand_pred,
        "insights": insights,
        "inventory": inventory,
    })


# ── Sample Data API ────────────────────────────────────────────────────────

@app.route("/workspace/<slug>/api/sample", methods=["POST"])
def api_sample(slug):
    """Load 600 rows of realistic sample data into the workspace."""
    if not workspace_exists(slug):
        return jsonify({"error": "Not found"}), 404

    import random
    from datetime import datetime, timedelta

    random.seed(42)
    products = [
        ("Wireless Earbuds Pro", "Electronics"), ("Laptop Stand Aluminium", "Electronics"),
        ("Mechanical Keyboard RGB", "Electronics"), ("USB-C Hub 7-in-1", "Electronics"),
        ("Running Shoes Ultra", "Footwear"), ("Leather Sneakers Classic", "Footwear"),
        ("Yoga Mat Premium", "Sports"), ("Resistance Bands Set", "Sports"),
        ("Protein Powder Whey", "Health"), ("Vitamin D3 Capsules", "Health"),
        ("Coffee Maker Pour-Over", "Kitchen"), ("Air Fryer 4L", "Kitchen"),
        ("Minimalist Backpack", "Bags"), ("Laptop Sleeve 15in", "Bags"),
        ("Desk Lamp LED Touch", "Home"), ("Plant Pot Ceramic Set", "Home"),
    ]
    locations = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
                 "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Surat"]
    customers = [f"CUST{i:04d}" for i in range(1, 151)]

    rows = []
    base = datetime(2024, 1, 1)

    for i in range(600):
        product, category = random.choice(products)
        qty = random.randint(1, 12)
        # Realistic price ranges per category
        price_map = {
            "Electronics": (799, 6999), "Footwear": (999, 3999),
            "Sports": (299, 1999), "Health": (349, 1499),
            "Kitchen": (699, 4999), "Bags": (599, 2499),
            "Home": (299, 1599),
        }
        lo, hi = price_map.get(category, (299, 2999))
        price = round(random.uniform(lo, hi), 2)
        date = base + timedelta(days=random.randint(0, 364))
        rows.append({
            "order_id": f"ORD{10000 + i}",
            "product_name": product,
            "category": category,
            "quantity": qty,
            "price": price,
            "customer_id": random.choice(customers),
            "location": random.choice(locations),
            "date": date.strftime("%Y-%m-%d"),
            "revenue": round(qty * price, 2),
        })

    upsert_sales(slug, rows)
    return jsonify({"success": True, "rows_imported": len(rows)})


# ── Static uploads (optional direct serving) ──────────────────────────────

@app.route("/workspace/<slug>/status")
def ws_status(slug):
    return jsonify({
        "exists": workspace_exists(slug),
        "has_data": has_data(slug),
        "slug": slug,
    })


# ── Run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)
