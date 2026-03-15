"""
CommerceIQ Lite — Database Layer
SQLite with full workspace isolation
"""
import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "commerceiq.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS workspaces (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            slug       TEXT UNIQUE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS sales (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            workspace    TEXT NOT NULL,
            order_id     TEXT,
            product_name TEXT,
            category     TEXT,
            quantity     INTEGER,
            price        REAL,
            customer_id  TEXT,
            location     TEXT,
            date         TEXT,
            revenue      REAL,
            FOREIGN KEY (workspace) REFERENCES workspaces(slug)
        )
    """)
    c.execute("CREATE INDEX IF NOT EXISTS idx_sales_ws ON sales(workspace)")
    conn.commit()
    conn.close()


def workspace_exists(slug):
    conn = get_conn()
    row = conn.execute("SELECT id FROM workspaces WHERE slug=?", (slug,)).fetchone()
    conn.close()
    return row is not None


def create_workspace(slug):
    conn = get_conn()
    conn.execute("INSERT OR IGNORE INTO workspaces (slug) VALUES (?)", (slug,))
    conn.commit()
    conn.close()


def upsert_sales(workspace, rows):
    """Replace all sales for a workspace with fresh rows."""
    conn = get_conn()
    conn.execute("DELETE FROM sales WHERE workspace=?", (workspace,))
    conn.executemany(
        """INSERT INTO sales
               (workspace, order_id, product_name, category, quantity, price,
                customer_id, location, date, revenue)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        [(workspace, r["order_id"], r["product_name"], r["category"],
          r["quantity"], r["price"], r["customer_id"], r["location"],
          r["date"], r["revenue"]) for r in rows],
    )
    conn.commit()
    conn.close()


def get_sales(workspace):
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM sales WHERE workspace=? ORDER BY date", (workspace,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def has_data(workspace):
    conn = get_conn()
    n = conn.execute(
        "SELECT COUNT(*) as n FROM sales WHERE workspace=?", (workspace,)
    ).fetchone()["n"]
    conn.close()
    return n > 0
