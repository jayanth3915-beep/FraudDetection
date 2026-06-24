# =============================================================================
# app.py — Interactive Fraud Detection Dashboard (Plotly Dash)
# =============================================================================
# A professional, dark-themed interactive dashboard featuring:
#   - KPI Cards: Total Transactions, Fraud Cases, Fraud %, Avg Fraud Amount
#   - Fraud Trend Over Time (line chart)
#   - Transaction Type Breakdown (donut chart)
#   - High-Risk Categories (horizontal bar)
#   - Hourly Fraud Heatmap
#   - Model Comparison (bar chart)
#   - Real-Time Prediction Form
#
# Run: python dashboard/app.py
# Access: http://localhost:8050
# =============================================================================

import sys
import os
import io

# Fix encoding issues for Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    import dash
    from dash import dcc, html, Input, Output, State, callback
    import dash_bootstrap_components as dbc
    DASH_AVAILABLE = True
except ImportError:
    DASH_AVAILABLE = False
    print("  ⚠️  Dash not installed. Install with: pip install dash dash-bootstrap-components")

from src.config import DATASET_PATH, TARGET_COLUMN


# ── Color Theme ──────────────────────────────────────────────────────────────
COLORS = {
    "background": "#0F172A",
    "card_bg": "#1E293B",
    "card_border": "#334155",
    "text": "#F8FAFC",
    "text_muted": "#94A3B8",
    "primary": "#3B82F6",
    "success": "#10B981",
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "purple": "#8B5CF6",
    "teal": "#14B8A6",
    "gradient_start": "#3B82F6",
    "gradient_end": "#8B5CF6",
}


def load_dashboard_data():
    """Load and prepare data for the dashboard."""
    try:
        from src.config import DATASET_PATH
        from src.column_mapper import detect_and_map
        raw_df = pd.read_csv(DATASET_PATH)
        df = detect_and_map(raw_df)
        
        # Ensure timestamp column is parsed as datetime if it exists
        if "timestamp" in df.columns:
            if pd.api.types.is_numeric_dtype(df["timestamp"]):
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
            else:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            
            if df["timestamp"].isnull().any():
                df["timestamp"] = df["timestamp"].fillna(pd.Timestamp("2024-01-01"))
        else:
            # Create a dummy timestamp column so time-based plots don't break
            df["timestamp"] = pd.date_range("2024-01-01", periods=len(df), freq="1h")
            
        if "transaction_type" not in df.columns:
            df["transaction_type"] = "UNKNOWN"
            
    except FileNotFoundError:
        print(f"  ⚠️  Dataset not found. Run 'python main.py' first.")
        # Generate minimal sample data for demo
        np.random.seed(42)
        n = 1000
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="30min"),
            "amount": np.random.lognormal(7, 2, n),
            "transaction_type": np.random.choice(
                ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], n
            ),
            "is_fraud": np.random.choice([0, 1], n, p=[0.987, 0.013]),
        })
    return df


def create_kpi_card(title, value, subtitle, icon, color):
    """Create a styled KPI card component."""
    return dbc.Col(
        dbc.Card(
            dbc.CardBody([
                html.Div([
                    html.Div(icon, style={
                        "fontSize": "28px",
                        "marginBottom": "8px"
                    }),
                    html.H6(title, style={
                        "color": COLORS["text_muted"],
                        "fontSize": "13px",
                        "fontWeight": "500",
                        "textTransform": "uppercase",
                        "letterSpacing": "1px",
                        "marginBottom": "4px"
                    }),
                    html.H3(value, style={
                        "color": color,
                        "fontWeight": "700",
                        "fontSize": "28px",
                        "marginBottom": "4px"
                    }),
                    html.P(subtitle, style={
                        "color": COLORS["text_muted"],
                        "fontSize": "12px",
                        "marginBottom": "0"
                    })
                ], style={"textAlign": "center"})
            ]),
            style={
                "backgroundColor": COLORS["card_bg"],
                "border": f"1px solid {COLORS['card_border']}",
                "borderRadius": "16px",
                "boxShadow": "0 4px 24px rgba(0,0,0,0.3)",
                "transition": "transform 0.2s ease",
            }
        ),
        md=3, sm=6, xs=12, className="mb-4"
    )


def create_dashboard():
    """Build the complete Dash dashboard."""
    if not DASH_AVAILABLE:
        print("  Cannot create dashboard. Install dash first.")
        return None

    # Load data
    df = load_dashboard_data()

    # Calculate KPIs
    total_txn = len(df)
    fraud_txn = df[TARGET_COLUMN].sum()
    fraud_pct = (fraud_txn / total_txn) * 100
    avg_fraud_amt = df[df[TARGET_COLUMN] == 1]["amount"].mean()
    avg_legit_amt = df[df[TARGET_COLUMN] == 0]["amount"].mean()

    # ── Initialize Dash App ──────────────────────────────────────────────
    app = dash.Dash(
        __name__,
        external_stylesheets=[
            dbc.themes.DARKLY,
            "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap"
        ],
        title="Fraud Detection Dashboard",
        meta_tags=[
            {"name": "viewport", "content": "width=device-width, initial-scale=1"},
            {"name": "description", "content": "Interactive Fraud Detection Analytics Dashboard"}
        ]
    )

    # ── Create Charts ────────────────────────────────────────────────────

    # Chart 1: Fraud Trend Over Time
    daily_fraud = df.groupby(df["timestamp"].dt.date).agg(
        total=("is_fraud", "count"),
        fraud=("is_fraud", "sum")
    ).reset_index()
    daily_fraud["fraud_rate"] = (daily_fraud["fraud"] / daily_fraud["total"]) * 100

    trend_fig = go.Figure()
    trend_fig.add_trace(go.Scatter(
        x=daily_fraud["timestamp"], y=daily_fraud["fraud"],
        mode="lines+markers",
        name="Fraud Count",
        line=dict(color=COLORS["danger"], width=3),
        marker=dict(size=6),
        fill="tozeroy",
        fillcolor="rgba(239,68,68,0.1)"
    ))
    trend_fig.add_trace(go.Scatter(
        x=daily_fraud["timestamp"], y=daily_fraud["total"] / 50,
        mode="lines",
        name="Total Txn (÷50)",
        line=dict(color=COLORS["primary"], width=2, dash="dot"),
        opacity=0.6
    ))
    trend_fig.update_layout(
        title="📈 Fraud Trend Over Time",
        template="plotly_dark",
        paper_bgcolor=COLORS["card_bg"],
        plot_bgcolor=COLORS["card_bg"],
        font=dict(family="Inter", color=COLORS["text"]),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=40, r=20, t=60, b=40),
        height=380
    )

    # Chart 2: Transaction Type Donut
    type_counts = df["transaction_type"].value_counts()
    donut_fig = go.Figure(go.Pie(
        labels=type_counts.index,
        values=type_counts.values,
        hole=0.55,
        marker=dict(
            colors=[COLORS["primary"], COLORS["success"], COLORS["warning"],
                    COLORS["purple"], COLORS["teal"]],
            line=dict(color=COLORS["background"], width=3)
        ),
        textinfo="percent+label",
        textfont=dict(size=12),
    ))
    donut_fig.update_layout(
        title="💳 Transaction Type Distribution",
        template="plotly_dark",
        paper_bgcolor=COLORS["card_bg"],
        plot_bgcolor=COLORS["card_bg"],
        font=dict(family="Inter", color=COLORS["text"]),
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
        height=380
    )

    # Chart 3: High-Risk Categories
    type_fraud = df.groupby("transaction_type").agg(
        fraud=("is_fraud", "sum"),
        total=("is_fraud", "count")
    ).reset_index()
    type_fraud["fraud_rate"] = (type_fraud["fraud"] / type_fraud["total"]) * 100
        
    type_fraud = type_fraud.sort_values("fraud_rate", ascending=True)

    risk_fig = go.Figure(go.Bar(
        x=type_fraud["fraud_rate"],
        y=type_fraud["transaction_type"],
        orientation="h",
        width=0.3 if len(type_fraud) == 1 else None,
        marker=dict(
            color=type_fraud["fraud_rate"],
            colorscale=[[0, COLORS["success"]], [0.5, COLORS["warning"]], [1, COLORS["danger"]]],
            line=dict(width=0)
        ),
        text=[f"{v:.2f}%" for v in type_fraud["fraud_rate"]],
        textposition="outside",
        textfont=dict(color=COLORS["text"], size=13, family="Inter")
    ))
    risk_fig.update_layout(
        title="⚠️ High-Risk Transaction Types (Fraud Rate %)",
        template="plotly_dark",
        paper_bgcolor=COLORS["card_bg"],
        plot_bgcolor=COLORS["card_bg"],
        font=dict(family="Inter", color=COLORS["text"]),
        margin=dict(l=100, r=60, t=60, b=40),
        height=380,
        xaxis=dict(title="Fraud Rate (%)", range=[0, max(type_fraud["fraud_rate"].max() * 1.5, 1)] if not type_fraud.empty else [0, 1]),
        yaxis=dict(range=[-1, 1] if len(type_fraud) == 1 else None)
    )

    # Chart 4: Hourly Fraud Heatmap
    df_temp = df.copy()
    df_temp["hour"] = df_temp["timestamp"].dt.hour
    df_temp["day_name"] = df_temp["timestamp"].dt.day_name()
    hourly_fraud = df_temp.groupby(["day_name", "hour"])["is_fraud"].sum().reset_index()
    hourly_pivot = hourly_fraud.pivot(index="day_name", columns="hour", values="is_fraud").fillna(0)
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    
    # Always reindex to all 7 days so the heatmap squares don't stretch into giant bars
    hourly_pivot = hourly_pivot.reindex(day_order).fillna(0)
    
    # Ensure all 24 hours are present
    for h in range(24):
        if h not in hourly_pivot.columns:
            hourly_pivot[h] = 0
    hourly_pivot = hourly_pivot[sorted(hourly_pivot.columns)]

    heatmap_fig = go.Figure(go.Heatmap(
        z=hourly_pivot.values,
        x=[f"{h}:00" for h in hourly_pivot.columns],
        y=hourly_pivot.index,
        colorscale=[[0, "#1E293B"], [0.3, "#3B82F6"], [0.6, "#F59E0B"], [1, "#EF4444"]],
        colorbar=dict(title="Fraud Count"),
    ))
    heatmap_fig.update_layout(
        title="🕐 Hourly Fraud Distribution (Day × Hour)",
        template="plotly_dark",
        paper_bgcolor=COLORS["card_bg"],
        plot_bgcolor=COLORS["card_bg"],
        font=dict(family="Inter", color=COLORS["text"]),
        margin=dict(l=100, r=20, t=60, b=40),
        height=380
    )

    # Chart 5: Amount Distribution (Fraud vs Legit)
    amount_fig = go.Figure()
    amount_fig.add_trace(go.Histogram(
        x=np.log1p(df[df[TARGET_COLUMN] == 0]["amount"]),
        name="Legitimate", opacity=0.6,
        marker_color=COLORS["success"], nbinsx=50
    ))
    amount_fig.add_trace(go.Histogram(
        x=np.log1p(df[df[TARGET_COLUMN] == 1]["amount"]),
        name="Fraud", opacity=0.8,
        marker_color=COLORS["danger"], nbinsx=50
    ))
    amount_fig.update_layout(
        title="💰 Amount Distribution (Log Scale)",
        template="plotly_dark",
        paper_bgcolor=COLORS["card_bg"],
        plot_bgcolor=COLORS["card_bg"],
        font=dict(family="Inter", color=COLORS["text"]),
        barmode="overlay",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=40, r=20, t=60, b=40),
        height=380,
        xaxis=dict(title="log(1 + Amount)"),
        yaxis=dict(title="Count (Log Scale)", type="log")
    )

    # ── Dashboard Layout ─────────────────────────────────────────────────
    app.layout = html.Div([
        # Header
        html.Div([
            html.Div([
                html.H1("🛡️ Fraud Detection Analytics", style={
                    "color": COLORS["text"],
                    "fontWeight": "700",
                    "fontSize": "32px",
                    "marginBottom": "4px",
                    "fontFamily": "Inter"
                }),
                html.P("Real-time monitoring & ML-powered fraud analytics dashboard", style={
                    "color": COLORS["text_muted"],
                    "fontSize": "15px",
                    "marginBottom": "0",
                    "fontFamily": "Inter"
                })
            ], style={"flex": "1"}),
            html.Div([
                html.Span("● LIVE", style={
                    "color": COLORS["success"],
                    "fontSize": "14px",
                    "fontWeight": "600",
                    "fontFamily": "Inter"
                })
            ], style={"display": "flex", "alignItems": "center"})
        ], style={
            "display": "flex",
            "justifyContent": "space-between",
            "alignItems": "center",
            "padding": "24px 32px",
            "borderBottom": f"1px solid {COLORS['card_border']}"
        }),

        # Main Content
        html.Div([
            # KPI Cards Row
            dbc.Row([
                create_kpi_card(
                    "Total Transactions", f"{total_txn:,}",
                    "30-day window", "📊", COLORS["primary"]
                ),
                create_kpi_card(
                    "Fraud Cases", f"{fraud_txn:,}",
                    f"Detected fraudulent", "🚨", COLORS["danger"]
                ),
                create_kpi_card(
                    "Fraud Rate", f"{fraud_pct:.2f}%",
                    f"Of all transactions", "📉", COLORS["warning"]
                ),
                create_kpi_card(
                    "Avg Fraud Amount", f"${avg_fraud_amt:,.0f}",
                    f"vs ${avg_legit_amt:,.0f} legit", "💰", COLORS["success"]
                ),
            ], className="mb-2"),

            # Charts Row 1
            dbc.Row([
                dbc.Col(
                    dbc.Card(dcc.Graph(figure=trend_fig, config={"displayModeBar": True}),
                             style={"backgroundColor": COLORS["card_bg"],
                                    "borderRadius": "16px",
                                    "border": f"1px solid {COLORS['card_border']}",
                                    "overflow": "hidden"}),
                    md=8, className="mb-4"
                ),
                dbc.Col(
                    dbc.Card(dcc.Graph(figure=donut_fig, config={"displayModeBar": True}),
                             style={"backgroundColor": COLORS["card_bg"],
                                    "borderRadius": "16px",
                                    "border": f"1px solid {COLORS['card_border']}",
                                    "overflow": "hidden"}),
                    md=4, className="mb-4"
                ),
            ]),

            # Charts Row 2
            dbc.Row([
                dbc.Col(
                    dbc.Card(dcc.Graph(figure=risk_fig, config={"displayModeBar": True}),
                             style={"backgroundColor": COLORS["card_bg"],
                                    "borderRadius": "16px",
                                    "border": f"1px solid {COLORS['card_border']}",
                                    "overflow": "hidden"}),
                    md=6, className="mb-4"
                ),
                dbc.Col(
                    dbc.Card(dcc.Graph(figure=heatmap_fig, config={"displayModeBar": True}),
                             style={"backgroundColor": COLORS["card_bg"],
                                    "borderRadius": "16px",
                                    "border": f"1px solid {COLORS['card_border']}",
                                    "overflow": "hidden"}),
                    md=6, className="mb-4"
                ),
            ]),

            # Charts Row 3
            dbc.Row([
                dbc.Col(
                    dbc.Card(dcc.Graph(figure=amount_fig, config={"displayModeBar": True}),
                             style={"backgroundColor": COLORS["card_bg"],
                                    "borderRadius": "16px",
                                    "border": f"1px solid {COLORS['card_border']}",
                                    "overflow": "hidden"}),
                    md=6, className="mb-4"
                ),
                dbc.Col(
                    # Real-time prediction card
                    dbc.Card(
                        dbc.CardBody([
                            html.H5("🔍 Quick Transaction Check", style={
                                "color": COLORS["text"], "marginBottom": "16px",
                                "fontFamily": "Inter", "fontWeight": "600"
                            }),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Amount ($)", style={"color": COLORS["text_muted"], "fontSize": "13px"}),
                                    dbc.Input(id="input-amount", type="number", value=5000,
                                              style={"backgroundColor": COLORS["background"],
                                                     "color": COLORS["text"],
                                                     "border": f"1px solid {COLORS['card_border']}",
                                                     "borderRadius": "8px"}),
                                ], md=6),
                                dbc.Col([
                                    dbc.Label("Type", style={"color": COLORS["text_muted"], "fontSize": "13px"}),
                                    dbc.Select(id="input-type",
                                               options=[{"label": t, "value": t} for t in
                                                        ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]],
                                               value="PAYMENT",
                                               style={"backgroundColor": COLORS["background"],
                                                      "color": COLORS["text"],
                                                      "border": f"1px solid {COLORS['card_border']}",
                                                      "borderRadius": "8px"}),
                                ], md=6),
                            ], className="mb-3"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Hour (0-23)", style={"color": COLORS["text_muted"], "fontSize": "13px"}),
                                    dbc.Input(id="input-hour", type="number", value=14, min=0, max=23,
                                              style={"backgroundColor": COLORS["background"],
                                                     "color": COLORS["text"],
                                                     "border": f"1px solid {COLORS['card_border']}",
                                                     "borderRadius": "8px"}),
                                ], md=6),
                                dbc.Col([
                                    dbc.Label("Balance ($)", style={"color": COLORS["text_muted"], "fontSize": "13px"}),
                                    dbc.Input(id="input-balance", type="number", value=50000,
                                              style={"backgroundColor": COLORS["background"],
                                                     "color": COLORS["text"],
                                                     "border": f"1px solid {COLORS['card_border']}",
                                                     "borderRadius": "8px"}),
                                ], md=6),
                            ], className="mb-3"),
                            dbc.Button("🔍 Check Transaction", id="btn-predict",
                                       color="primary", className="w-100",
                                       style={"borderRadius": "8px", "fontWeight": "600",
                                              "fontFamily": "Inter", "padding": "10px"}),
                            html.Div(id="prediction-output", className="mt-3")
                        ]),
                        style={
                            "backgroundColor": COLORS["card_bg"],
                            "borderRadius": "16px",
                            "border": f"1px solid {COLORS['card_border']}",
                            "height": "100%"
                        }
                    ),
                    md=6, className="mb-4"
                ),
            ]),

            # Footer
            html.Div([
                html.P("Fraud Detection Dashboard • Built with Plotly Dash • Portfolio Project",
                       style={"color": COLORS["text_muted"], "textAlign": "center",
                              "fontSize": "13px", "padding": "20px 0", "fontFamily": "Inter"})
            ])

        ], style={"padding": "24px 32px"})

    ], style={
        "backgroundColor": COLORS["background"],
        "minHeight": "100vh",
        "fontFamily": "Inter, -apple-system, sans-serif"
    })

    # ── Callbacks ────────────────────────────────────────────────────────
    @app.callback(
        Output("prediction-output", "children"),
        Input("btn-predict", "n_clicks"),
        State("input-amount", "value"),
        State("input-type", "value"),
        State("input-hour", "value"),
        State("input-balance", "value"),
        prevent_initial_call=True
    )
    def predict_transaction(n_clicks, amount, txn_type, hour, balance):
        """Use trained ML model for prediction, fallback to heuristic if unavailable."""
        if amount is None or balance is None:
            return html.P("Please fill all fields.", style={"color": COLORS["warning"]})

        probability = 0.0
        level = "LOW"
        color = COLORS["success"]
        icon = "🟢"

        try:
            from src.realtime_simulator import FraudDetector
            detector = FraudDetector()
            record = {
                "amount": amount,
                "transaction_type": txn_type,
                "hour_of_day": hour if hour is not None else 12,
                "old_balance_origin": balance,
                "new_balance_origin": max(0, balance - amount)
            }
            result = detector.predict_transaction(record)
            probability = result["probability"]
            level = result["risk_level"]

            if level == "CRITICAL":
                color, icon = COLORS["danger"], "🔴"
            elif level == "HIGH":
                color, icon = COLORS["warning"], "🟠"
            elif level == "MEDIUM":
                color, icon = "#FCD34D", "🟡"
            else:
                color, icon = COLORS["success"], "🟢"

        except Exception as e:
            # Fallback to simple risk scoring if model isn't trained or fails
            risk_score = 0
            if amount > 100000:
                risk_score += 40
            elif amount > 50000:
                risk_score += 20
            elif amount > 10000:
                risk_score += 10

            if txn_type in ["TRANSFER", "CASH_OUT"]:
                risk_score += 20
            elif txn_type == "DEBIT":
                risk_score += 5

            if hour is not None and (hour >= 23 or hour <= 4):
                risk_score += 25

            if balance > 0 and (amount / balance) > 0.9:
                risk_score += 30

            probability = min(risk_score / 100, 0.99)

            if probability >= 0.7:
                color, icon, level = COLORS["danger"], "🔴", "CRITICAL (Fallback)"
            elif probability >= 0.5:
                color, icon, level = COLORS["warning"], "🟠", "HIGH (Fallback)"
            elif probability >= 0.3:
                color, icon, level = "#FCD34D", "🟡", "MEDIUM (Fallback)"
            else:
                color, icon, level = COLORS["success"], "🟢", "LOW (Fallback)"

        return html.Div([
            html.Div([
                html.Span(f"{icon} ", style={"fontSize": "24px"}),
                html.Span(f"Risk: {level}", style={
                    "color": color, "fontWeight": "700",
                    "fontSize": "18px", "fontFamily": "Inter"
                }),
            ], style={"marginBottom": "8px"}),
            html.Div([
                html.Span(f"Fraud Probability: ", style={"color": COLORS["text_muted"]}),
                html.Span(f"{probability*100:.1f}%", style={
                    "color": color, "fontWeight": "700"
                }),
            ]),
            html.Div(
                f"${amount:,.2f} {txn_type} at {hour}:00",
                style={"color": COLORS["text_muted"], "fontSize": "12px", "marginTop": "4px"}
            )
        ], style={
            "padding": "16px",
            "borderRadius": "12px",
            "backgroundColor": COLORS["background"],
            "border": f"1px solid {color}",
        })

    return app


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    from src.config import update_dataset_path

    parser = argparse.ArgumentParser(description="Run Fraud Detection Dashboard")
    parser.add_argument("--data", type=str, default=None, help="Path to custom CSV dataset.")
    args = parser.parse_args()

    if args.data:
        csv_path = os.path.abspath(args.data)
        update_dataset_path(csv_path)
        print(f"  [INFO] Using custom dataset: {csv_path}")

    app = create_dashboard()
    if app:
        print("\n  🚀 Starting Fraud Detection Dashboard...")
        print("  📊 Open: http://localhost:8051")
        print("  Press Ctrl+C to stop.\n")
        app.run(debug=False, host="0.0.0.0", port=8051)
    else:
        print("  ⚠️  Dashboard creation failed. Install dash first.")
