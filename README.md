# CommerceIQ Lite 📊

**AI E-Commerce Sales Analytics & Prediction Platform**

A production-grade SaaS platform that transforms raw e-commerce CSV data into actionable analytics, ML-powered revenue forecasts, and AI-generated business insights.

---

## Features

| Feature | Details |
|---|---|
| 🏢 Workspace System | No login required — your workspace name is your private key |
| 📊 Analytics Dashboard | Revenue, orders, AOV, customers — 6 interactive Chart.js charts |
| 🤖 ML Predictions | Linear Regression (scikit-learn) for next-month revenue & product demand |
| 💡 AI Insights | 6+ auto-generated insights: growth, decline, concentration risks |
| 📦 Inventory Intel | Auto-classify SKUs: Stars, Rising, Slow-Movers, At-Risk |
| 📄 CSV Upload | Drag & drop with validation, 20MB limit |
| 🧪 Sample Data | 600-row demo dataset for instant exploration |

---

## Tech Stack

- **Backend:** Python · Flask
- **Database:** SQLite (WAL mode)
- **ML:** scikit-learn (LinearRegression, PolynomialFeatures) · pandas · numpy
- **Frontend:** Jinja2 · Chart.js 4 · Custom CSS (no framework dependency)
- **Fonts:** Playfair Display + Epilogue (Google Fonts)
- **Deployment:** Render · gunicorn

---

## Project Structure

```
commerceiq/
├── app.py                  ← Flask app — all routes
├── requirements.txt
├── Procfile                ← gunicorn entry point
├── render.yaml             ← Render auto-deploy config
├── .gitignore
├── README.md
│
├── database/
│   ├── __init__.py
│   └── db.py               ← SQLite helpers, workspace isolation
│
├── ml/
│   ├── __init__.py
│   └── prediction.py       ← Revenue prediction, demand forecast, insights, inventory
│
├── templates/
│   ├── base.html           ← Shared sidebar layout
│   ├── index.html          ← Landing / workspace creation
│   ├── dashboard.html      ← Analytics dashboard
│   ├── upload.html         ← CSV upload page
│   └── prediction.html     ← ML predictions + insights
│
├── static/                 ← CSS / JS assets (CDN-based)
└── uploads/                ← Runtime upload staging (git-ignored)
```

---

## CSV Format

Your CSV must include these columns (case-insensitive, spaces normalized):

```csv
Order_ID,Product_Name,Category,Quantity,Price,Customer_ID,Location,Date
ORD1001,Wireless Earbuds,Electronics,2,1999,CUST101,Mumbai,2024-03-15
ORD1002,Yoga Mat,Sports,1,799,CUST102,Delhi,2024-04-01
```

- **Revenue** is auto-calculated as `Quantity × Price`
- **Date** accepts any format pandas can parse (`YYYY-MM-DD` recommended)
- Max file size: **20 MB**

---

## Run Locally

```bash
# 1. Clone the repo
cd commerceiq

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python app.py
# → http://localhost:10000
```

---

## Deploy to Render

> ⚠️ **Critical:** Render defaults to Python 3.14 which is incompatible with pandas/numpy.
> This project pins **Python 3.11.9** via `.python-version` and `render.yaml`. Do NOT remove these files.

### Option A — Dashboard (Recommended)

1. Push this folder to a **GitHub repository**
2. Go to [render.com](https://render.com) → **New** → **Web Service**
3. Connect your GitHub repo
4. Configure:
   | Setting | Value |
   |---|---|
   | **Name** | `commerceiq-lite` (or anything) |
   | **Environment** | `Python 3` |
   | **Build Command** | `pip install -r requirements.txt` |
   | **Start Command** | `gunicorn app:app` |
5. Under **Advanced → Environment Variables**, add:
   - Key: `PYTHON_VERSION` → Value: `3.11.9`
6. Click **Create Web Service**
7. Wait ~3 minutes for first deploy (pandas compiles from source)

### Option B — render.yaml (Auto-detect)

The included `render.yaml` already sets `PYTHON_VERSION=3.11.9`.
Just push to GitHub, connect repo on Render, and click **Apply**.

### Why Python 3.11?

Render's default Python (3.14) is pre-release and incompatible with pandas C extensions.
Python 3.11 is the stable LTS with full pandas/numpy/scikit-learn support.

### Troubleshooting

| Error | Fix |
|---|---|
| `pandas metadata-generation-failed` | `PYTHON_VERSION` env var not set — add `3.11.9` |
| `gunicorn: command not found` | Ensure `gunicorn` is in `requirements.txt` |
| `ModuleNotFoundError: database` | Start command must be `gunicorn app:app` from project root |

### Data Persistence Note

> Render Free Tier uses an ephemeral filesystem — SQLite data resets on redeployment.
> For persistence, add a **Render Disk** at `/data` and update `DB_PATH` in `database/db.py` to `/data/commerceiq.db`.


---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Landing page |
| `POST` | `/api/workspace` | Create or enter workspace |
| `GET` | `/workspace/<slug>/dashboard` | Analytics dashboard |
| `GET` | `/workspace/<slug>/upload` | Upload page |
| `GET` | `/workspace/<slug>/prediction` | Predictions page |
| `POST` | `/workspace/<slug>/api/upload` | Upload CSV file |
| `GET` | `/workspace/<slug>/api/analytics` | JSON analytics data |
| `GET` | `/workspace/<slug>/api/prediction` | JSON ML predictions |
| `POST` | `/workspace/<slug>/api/sample` | Load 600-row sample dataset |
| `GET` | `/workspace/<slug>/status` | Workspace health check |

---

## ML Model Details

### Revenue Prediction
- Groups monthly revenue from historical data
- Uses `LinearRegression` (≤3 months) or `PolynomialFeatures(degree=2)` (≥4 months)
- Predicts next period's value and computes % change vs. last month
- Confidence: `high` (≥6 months), `medium` (≥3), `low` (<3)

### Product Demand Forecast
- Per-product linear regression on monthly quantity
- Ranks by predicted growth rate
- Falls back gracefully with sparse data

### AI Insights
- 6 rule-based pattern detectors: category dominance, regional trends, slow movers, revenue momentum, customer concentration, star SKU
- Returns severity levels: `success`, `warning`, `danger`, `info`

---

## License

MIT — build whatever you want.
