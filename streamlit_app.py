import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from datetime import date, timedelta

st.set_page_config(
    page_title="AI Stock Market Reader",
    page_icon="📈",
    layout="wide"
)

# -----------------------------
# Styling
# -----------------------------

st.markdown(
    """
    <style>
    .main-answer {
        padding: 1.2rem;
        border-radius: 14px;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        margin-bottom: 1rem;
    }
    .answer-title {
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .answer-text {
        font-size: 1rem;
        line-height: 1.55;
    }
    .small-note {
        color: #64748b;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Data functions
# -----------------------------

@st.cache_data(show_spinner=False, ttl=1800)
def load_stock_data(tickers, start_date, end_date):
    try:
        data = yf.download(
            tickers,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True,
            threads=True,
            group_by="column"
        )
    except Exception:
        return pd.DataFrame()

    if data.empty:
        return pd.DataFrame()

    try:
        if isinstance(data.columns, pd.MultiIndex):
            if "Close" in data.columns.get_level_values(0):
                prices = data["Close"].copy()
            elif "Adj Close" in data.columns.get_level_values(0):
                prices = data["Adj Close"].copy()
            else:
                return pd.DataFrame()
        else:
            if "Close" in data.columns:
                prices = data[["Close"]].copy()
                prices.columns = [tickers[0]]
            elif "Adj Close" in data.columns:
                prices = data[["Adj Close"]].copy()
                prices.columns = [tickers[0]]
            else:
                return pd.DataFrame()
    except Exception:
        return pd.DataFrame()

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.dropna(how="all")
    prices = prices.ffill().dropna()

    valid_columns = []
    for col in prices.columns:
        if prices[col].dropna().shape[0] >= 60:
            valid_columns.append(col)

    return prices[valid_columns]


def calculate_returns(prices):
    return prices.pct_change().dropna()


def calculate_stock_metrics(prices, risk_free_rate):
    daily_returns = calculate_returns(prices)
    ann_return = daily_returns.mean() * 252
    ann_volatility = daily_returns.std() * np.sqrt(252)
    sharpe = (ann_return - risk_free_rate) / ann_volatility.replace(0, np.nan)
    total_return = (prices.iloc[-1] / prices.iloc[0]) - 1
    max_drawdown = {}

    for ticker in prices.columns:
        cumulative = prices[ticker] / prices[ticker].iloc[0]
        running_max = cumulative.cummax()
        drawdown = cumulative / running_max - 1
        max_drawdown[ticker] = drawdown.min()

    metrics = pd.DataFrame({
        "Total Return": total_return,
        "Annual Return": ann_return,
        "Annual Volatility": ann_volatility,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": pd.Series(max_drawdown)
    })

    metrics = metrics.replace([np.inf, -np.inf], np.nan).dropna()
    return metrics, daily_returns


def simulate_portfolios(daily_returns, simulations, risk_free_rate):
    tickers = list(daily_returns.columns)
    mean_returns = daily_returns.mean() * 252
    cov_matrix = daily_returns.cov() * 252

    rows = []

    for _ in range(simulations):
        weights = np.random.random(len(tickers))
        weights = weights / np.sum(weights)

        port_return = float(np.sum(mean_returns * weights))
        port_volatility = float(np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))))
        sharpe = float((port_return - risk_free_rate) / port_volatility) if port_volatility > 0 else 0

        row = {
            "Return": port_return,
            "Volatility": port_volatility,
            "Sharpe Ratio": sharpe
        }

        for ticker, weight in zip(tickers, weights):
            row[f"{ticker} Weight"] = float(weight)

        rows.append(row)

    sim_df = pd.DataFrame(rows)

    max_sharpe = sim_df.loc[sim_df["Sharpe Ratio"].idxmax()]
    min_risk = sim_df.loc[sim_df["Volatility"].idxmin()]

    return sim_df, max_sharpe, min_risk


def get_weights(best_row, tickers):
    weights = {}
    for ticker in tickers:
        weights[ticker] = float(best_row.get(f"{ticker} Weight", 0))
    return weights


def normalize_prices(prices):
    return prices / prices.iloc[0] * 100


def backtest(prices, weights):
    if len(prices) < 120:
        return pd.Series(dtype=float), pd.Series(dtype=float), None

    split = int(len(prices) * 0.75)
    test_prices = prices.iloc[split:].copy()
    test_returns = test_prices.pct_change().dropna()

    aligned_weights = np.array([weights.get(ticker, 0) for ticker in test_returns.columns])

    if aligned_weights.sum() <= 0:
        return pd.Series(dtype=float), pd.Series(dtype=float), None

    aligned_weights = aligned_weights / aligned_weights.sum()

    portfolio_returns = test_returns.dot(aligned_weights)
    portfolio_curve = (1 + portfolio_returns).cumprod() * 100

    equal_weight_returns = test_returns.mean(axis=1)
    benchmark_curve = (1 + equal_weight_returns).cumprod() * 100

    result = {
        "Portfolio Return": portfolio_curve.iloc[-1] / portfolio_curve.iloc[0] - 1,
        "Benchmark Return": benchmark_curve.iloc[-1] / benchmark_curve.iloc[0] - 1,
        "Portfolio Final": portfolio_curve.iloc[-1],
        "Benchmark Final": benchmark_curve.iloc[-1]
    }

    return portfolio_curve, benchmark_curve, result


def random_forest_prediction(prices, ticker):
    series = prices[ticker].dropna()

    if len(series) < 150:
        return None, None, None

    df = pd.DataFrame({"Close": series})
    df["Lag 1"] = df["Close"].shift(1)
    df["Lag 2"] = df["Close"].shift(2)
    df["Lag 3"] = df["Close"].shift(3)
    df["Lag 5"] = df["Close"].shift(5)
    df["Rolling 7"] = df["Close"].rolling(7).mean()
    df["Rolling 21"] = df["Close"].rolling(21).mean()
    df["Momentum 7"] = df["Close"] / df["Close"].shift(7) - 1
    df = df.dropna()

    features = ["Lag 1", "Lag 2", "Lag 3", "Lag 5", "Rolling 7", "Rolling 21", "Momentum 7"]
    X = df[features]
    y = df["Close"]

    split = int(len(df) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))

    pred_df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions
    }, index=y_test.index)

    latest_features = X.iloc[[-1]]
    next_prediction = float(model.predict(latest_features)[0])
    latest_price = float(series.iloc[-1])

    direction = "upside" if next_prediction > latest_price else "downside"
    expected_move = (next_prediction / latest_price) - 1

    summary = {
        "Latest Price": latest_price,
        "Predicted Next Price": next_prediction,
        "Expected Move": expected_move,
        "Direction": direction,
        "RMSE": rmse
    }

    return pred_df, rmse, summary


def risk_label(volatility):
    if volatility < 0.18:
        return "Low to moderate risk"
    if volatility < 0.30:
        return "Moderate to high risk"
    return "High risk"


def pct(x):
    return f"{x:.2%}"


def money(x):
    return f"₹{x:,.0f}"


def answer_box(title, text):
    st.markdown(
        f"""
        <div class="main-answer">
            <div class="answer-title">{title}</div>
            <div class="answer-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.title("Input")

ticker_input = st.sidebar.text_input(
    "Enter stock tickers",
    value="AAPL, MSFT, GOOGL, AMZN, TSLA"
)

today = date.today()
start_date = st.sidebar.date_input("Start date", value=today - timedelta(days=365 * 5))
end_date = st.sidebar.date_input("End date", value=today)

risk_free_rate = st.sidebar.slider(
    "Risk-free rate",
    min_value=0.00,
    max_value=0.15,
    value=0.04,
    step=0.005
)

simulations = st.sidebar.slider(
    "Portfolio simulations",
    min_value=1000,
    max_value=30000,
    value=8000,
    step=1000
)

investment_amount = st.sidebar.number_input(
    "Investment amount",
    min_value=1000,
    value=100000,
    step=1000
)

portfolio_choice = st.sidebar.radio(
    "Portfolio strategy",
    ["Max Sharpe", "Minimum Risk"]
)

run = st.sidebar.button("Analyze now", type="primary")

# -----------------------------
# Main app
# -----------------------------

st.title("AI Stock Market Reader")
st.caption("On-spot stock analysis, portfolio optimization, allocation, backtest, and prediction.")

st.warning("Educational tool only. This app does not provide financial advice or buy/sell recommendations.")

if not run:
    st.markdown("### Enter tickers in the sidebar and click **Analyze now**.")
    st.stop()

tickers = [x.strip().upper() for x in ticker_input.split(",") if x.strip()]

if len(tickers) < 2:
    st.error("Please enter at least two valid tickers.")
    st.stop()

if start_date >= end_date:
    st.error("Start date must be earlier than end date.")
    st.stop()

with st.spinner("Fetching stock data and generating analysis..."):
    prices = load_stock_data(tickers, start_date, end_date)

if prices.empty or len(prices.columns) < 2:
    st.error("The app could not fetch enough valid stock data. Check the ticker symbols and date range.")
    st.stop()

valid_tickers = list(prices.columns)

metrics, daily_returns = calculate_stock_metrics(prices, risk_free_rate)

if metrics.empty or daily_returns.empty:
    st.error("The app could not calculate enough metrics from the selected data.")
    st.stop()

sim_df, max_sharpe, min_risk = simulate_portfolios(daily_returns, simulations, risk_free_rate)

selected_portfolio = max_sharpe if portfolio_choice == "Max Sharpe" else min_risk
weights = get_weights(selected_portfolio, valid_tickers)

portfolio_curve, benchmark_curve, backtest_result = backtest(prices, weights)

# -----------------------------
# Direct answer section
# -----------------------------

st.header("On-Spot Answer")

best_stock = metrics["Sharpe Ratio"].idxmax()
highest_return_stock = metrics["Annual Return"].idxmax()
lowest_risk_stock = metrics["Annual Volatility"].idxmin()

portfolio_risk = risk_label(selected_portfolio["Volatility"])

top_allocations = sorted(weights.items(), key=lambda x: x[1], reverse=True)
top_allocations = [(ticker, weight) for ticker, weight in top_allocations if weight > 0.01]

allocation_text = ", ".join([f"{ticker}: {weight:.1%}" for ticker, weight in top_allocations[:5]])

answer_box(
    "Overall reading",
    f"Based on the selected period, <b>{best_stock}</b> has the strongest risk-adjusted performance among the selected stocks. "
    f"The highest annual return comes from <b>{highest_return_stock}</b>, while the lowest volatility comes from <b>{lowest_risk_stock}</b>."
)

answer_box(
    "Best portfolio",
    f"The selected strategy is <b>{portfolio_choice}</b>. The portfolio expects an annual return of <b>{pct(selected_portfolio['Return'])}</b>, "
    f"with expected volatility of <b>{pct(selected_portfolio['Volatility'])}</b> and a Sharpe ratio of <b>{selected_portfolio['Sharpe Ratio']:.3f}</b>. "
    f"Risk level: <b>{portfolio_risk}</b>."
)

answer_box(
    "Suggested allocation",
    f"For an investment amount of <b>{money(investment_amount)}</b>, the largest allocations are: <b>{allocation_text}</b>."
)

if backtest_result:
    outperform = backtest_result["Portfolio Return"] - backtest_result["Benchmark Return"]
    if outperform >= 0:
        backtest_sentence = (
            f"The optimized portfolio outperformed the equal-weight benchmark by <b>{pct(outperform)}</b> during the test window."
        )
    else:
        backtest_sentence = (
            f"The optimized portfolio underperformed the equal-weight benchmark by <b>{pct(abs(outperform))}</b> during the test window."
        )

    answer_box(
        "Backtest result",
        f"The optimized portfolio returned <b>{pct(backtest_result['Portfolio Return'])}</b>, while the equal-weight benchmark returned "
        f"<b>{pct(backtest_result['Benchmark Return'])}</b>. {backtest_sentence}"
    )

# -----------------------------
# KPI row
# -----------------------------

st.header("Portfolio Metrics")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Expected Return", pct(selected_portfolio["Return"]))
c2.metric("Volatility", pct(selected_portfolio["Volatility"]))
c3.metric("Sharpe Ratio", f"{selected_portfolio['Sharpe Ratio']:.3f}")
c4.metric("Valid Stocks", len(valid_tickers))

# -----------------------------
# Allocation
# -----------------------------

st.header("Investment Allocation")

allocation_df = pd.DataFrame({
    "Ticker": valid_tickers,
    "Weight": [weights[t] for t in valid_tickers],
    "Amount": [weights[t] * investment_amount for t in valid_tickers]
})

allocation_df = allocation_df[allocation_df["Weight"] > 0.001].sort_values("Weight", ascending=False)

allocation_display = allocation_df.copy()
allocation_display["Weight"] = allocation_display["Weight"].map(lambda x: f"{x:.2%}")
allocation_display["Amount"] = allocation_display["Amount"].map(money)

left, right = st.columns([1, 1])

with left:
    st.dataframe(allocation_display, use_container_width=True, hide_index=True)

with right:
    fig_alloc = px.pie(
        allocation_df,
        names="Ticker",
        values="Weight",
        title="Portfolio Allocation"
    )
    st.plotly_chart(fig_alloc, use_container_width=True)

# -----------------------------
# Stock metrics
# -----------------------------

st.header("Stock-Level Analysis")

metrics_display = metrics.copy()
for col in ["Total Return", "Annual Return", "Annual Volatility", "Max Drawdown"]:
    metrics_display[col] = metrics_display[col].map(pct)
metrics_display["Sharpe Ratio"] = metrics_display["Sharpe Ratio"].map(lambda x: f"{x:.3f}")

st.dataframe(metrics_display, use_container_width=True)

# -----------------------------
# Charts
# -----------------------------

st.header("Charts")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Price Performance",
    "Efficient Frontier",
    "Correlation",
    "Backtest",
    "Prediction"
])

with tab1:
    norm = normalize_prices(prices)

    fig = go.Figure()
    for ticker in valid_tickers:
        fig.add_trace(
            go.Scatter(
                x=norm.index,
                y=norm[ticker],
                mode="lines",
                name=ticker
            )
        )

    fig.update_layout(
        title="Normalized Price Performance",
        xaxis_title="Date",
        yaxis_title="Value, base 100",
        height=550
    )

    st.plotly_chart(fig, use_container_width=True)

with tab2:
    frontier = go.Figure()

    frontier.add_trace(
        go.Scatter(
            x=sim_df["Volatility"],
            y=sim_df["Return"],
            mode="markers",
            marker=dict(
                size=6,
                color=sim_df["Sharpe Ratio"],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Sharpe")
            ),
            name="Simulated portfolios"
        )
    )

    frontier.add_trace(
        go.Scatter(
            x=[selected_portfolio["Volatility"]],
            y=[selected_portfolio["Return"]],
            mode="markers",
            marker=dict(size=18, symbol="star", color="red"),
            name="Selected portfolio"
        )
    )

    frontier.update_layout(
        title="Efficient Frontier",
        xaxis_title="Volatility",
        yaxis_title="Expected Return",
        height=550
    )

    st.plotly_chart(frontier, use_container_width=True)

with tab3:
    corr = daily_returns.corr()

    heatmap = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmin=-1,
            zmax=1
        )
    )

    heatmap.update_layout(
        title="Stock Return Correlation",
        height=550
    )

    st.plotly_chart(heatmap, use_container_width=True)

with tab4:
    if backtest_result:
        backtest_fig = go.Figure()

        backtest_fig.add_trace(
            go.Scatter(
                x=portfolio_curve.index,
                y=portfolio_curve,
                mode="lines",
                name="Optimized portfolio"
            )
        )

        backtest_fig.add_trace(
            go.Scatter(
                x=benchmark_curve.index,
                y=benchmark_curve,
                mode="lines",
                name="Equal-weight benchmark"
            )
        )

        backtest_fig.update_layout(
            title="Backtest Performance",
            xaxis_title="Date",
            yaxis_title="Value, base 100",
            height=550
        )

        st.plotly_chart(backtest_fig, use_container_width=True)
    else:
        st.warning("Backtest requires more data.")

with tab5:
    selected_ticker = st.selectbox("Select ticker for prediction", valid_tickers)
    pred_df, rmse, pred_summary = random_forest_prediction(prices, selected_ticker)

    if pred_df is None:
        st.warning("Prediction requires more historical data.")
    else:
        move_text = "higher" if pred_summary["Expected Move"] > 0 else "lower"

        answer_box(
            f"{selected_ticker} prediction reading",
            f"The latest price is <b>{pred_summary['Latest Price']:.2f}</b>. "
            f"The model's next estimated price is <b>{pred_summary['Predicted Next Price']:.2f}</b>, "
            f"which is <b>{pct(abs(pred_summary['Expected Move']))}</b> {move_text}. "
            f"Model RMSE is <b>{pred_summary['RMSE']:.2f}</b>."
        )

        pred_fig = go.Figure()
        pred_fig.add_trace(
            go.Scatter(
                x=pred_df.index,
                y=pred_df["Actual"],
                mode="lines",
                name="Actual"
            )
        )
        pred_fig.add_trace(
            go.Scatter(
                x=pred_df.index,
                y=pred_df["Predicted"],
                mode="lines",
                name="Predicted"
            )
        )

        pred_fig.update_layout(
            title=f"{selected_ticker} Actual vs Predicted Price",
            xaxis_title="Date",
            yaxis_title="Price",
            height=550
        )

        st.plotly_chart(pred_fig, use_container_width=True)

# -----------------------------
# Footer
# -----------------------------

st.divider()
st.markdown(
    "<div class='small-note'>Data comes from Yahoo Finance through yfinance. "
    "Results depend on historical data and selected inputs. This app is educational and should not be treated as investment advice.</div>",
    unsafe_allow_html=True
)
