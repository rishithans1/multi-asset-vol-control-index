import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import yfinance as yf


# ==========================================
# 1. EWMA COVARIANCE & EQUAL RISK CONTRIBUTION
# ==========================================
def compute_ewma_cov(returns: pd.DataFrame, halflife: int = 21) -> np.ndarray:
    """Computes annualized exponentially weighted covariance matrix."""
    cov_df = returns.ewm(halflife=halflife).cov().iloc[-len(returns.columns) :]
    return cov_df.values * 252.0


def solve_erc_weights(
    cov: np.ndarray, min_w: float = 0.02, max_w: float = 0.45
) -> np.ndarray:
    """Solves for Equal Risk Contribution (ERC) weights via constrained SLSQP.

    Each asset i satisfies: w_i * (Sigma * w)_i = (w^T * Sigma * w) / N.
    """
    n = cov.shape[0]
    w0 = np.ones(n) / n

    def risk_budget_obj(w):
        port_var = w.T @ cov @ w
        sigma_p = np.sqrt(port_var + 1e-12)
        marginal_rc = (cov @ w) / sigma_p
        risk_contrib = w * marginal_rc
        target_rc = sigma_p / n
        return np.sum((risk_contrib - target_rc) ** 2)

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = tuple((min_w, max_w) for _ in range(n))

    res = minimize(
        risk_budget_obj,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    return res.x if res.success else w0


# ==========================================
# 2. INDEX CALCULATION & VOLATILITY CONTROL
# ==========================================
def run_multi_asset_vol_control_index(
    prices: pd.DataFrame,
    rf_annual: pd.Series,
    target_vol: float = 0.08,
    max_leverage: float = 1.50,
    tc_bps: float = 5.0,
    base_level: float = 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Constructs Total Return (TR), Excess Return (ER), and Volatility-Controlled ER indices."""
    rets = prices.pct_change().fillna(0.0)
    rf_daily = rf_annual / 252.0

    # Month-end rebalance schedule (after 60-day warmup)
    rebal_dates = set(rets.resample("ME").last().index)
    weights_df = pd.DataFrame(
        index=rets.index, columns=rets.columns, dtype=float
    )
    current_w = np.ones(len(rets.columns)) / len(rets.columns)

    for i, dt in enumerate(rets.index):
        if i >= 60 and dt in rebal_dates:
            window = rets.iloc[max(0, i - 252) : i]
            cov = compute_ewma_cov(window, halflife=21)
            current_w = solve_erc_weights(cov)
        weights_df.loc[dt] = current_w

    # T-1 implementation lag to eliminate look-ahead bias
    lagged_w = weights_df.shift(1).bfill()

    # Base Basket Returns & Transaction Cost Drag
    gross_ret = (lagged_w * rets).sum(axis=1)
    turnover = lagged_w.diff().abs().sum(axis=1).fillna(0.0)
    tc_drag = turnover * (tc_bps / 10000.0)

    tr_ret = gross_ret - tc_drag
    er_ret = tr_ret - rf_daily.reindex(tr_ret.index).fillna(0.0)

    tr_index = base_level * (1.0 + tr_ret).cumprod()
    er_index = base_level * (1.0 + er_ret).cumprod()

    # MSCI-Style Volatility Control Overlay: max(20d Vol, 60d Vol) with T-2 lag
    vol_20d = er_ret.rolling(20).std() * np.sqrt(252.0)
    vol_60d = er_ret.rolling(60).std() * np.sqrt(252.0)
    realized_vol = np.maximum(vol_20d, vol_60d)

    raw_exposure = (target_vol / realized_vol).clip(
        lower=0.0, upper=max_leverage
    )
    exposure = raw_exposure.shift(2).fillna(0.0)

    vc_er_ret = exposure * er_ret
    vc_er_index = base_level * (1.0 + vc_er_ret).cumprod()

    # Equal-Weight Benchmark (Rebased to 100)
    ew_ret = rets.mean(axis=1) - rf_daily.reindex(rets.index).fillna(0.0)
    ew_er_index = base_level * (1.0 + ew_ret).cumprod()

    index_df = pd.DataFrame(
        {
            "ERC_TR_Index": tr_index,
            "ERC_ER_Index": er_index,
            "VolControl_8pct_ER_Index": vc_er_index,
            "EqualWeight_ER_Benchmark": ew_er_index,
            "Dynamic_Exposure": exposure,
            "Realized_Vol_Pct": realized_vol * 100.0,
            "Daily_Turnover_Pct": turnover * 100.0,
        },
        index=rets.index,
    )

    return index_df, lagged_w


# ==========================================
# 3. EXECUTE BACKTEST & GENERATE OUTPUTS
# ==========================================
def calculate_metrics(
    index_series: pd.Series, is_excess_return: bool = True
) -> dict:
    rets = index_series.pct_change().dropna()
    years = len(rets) / 252.0
    cagr = (index_series.iloc[-1] / index_series.iloc[0]) ** (1.0 / years) - 1.0
    ann_vol = rets.std() * np.sqrt(252.0)
    sharpe = (
        (rets.mean() * 252.0) / (ann_vol + 1e-12) if is_excess_return else np.nan
    )
    dd = (index_series - index_series.cummax()) / index_series.cummax()
    max_dd = dd.min()
    return {
        "CAGR (%)": round(cagr * 100, 2),
        "Ann. Volatility (%)": round(ann_vol * 100, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Max Drawdown (%)": round(max_dd * 100, 2),
        "Calmar Ratio": round(cagr / abs(max_dd), 2),
    }


def main():
    print("1. Downloading multi-asset universe data (2017-present)...")
    tickers = {
        "Equities (SPY)": "SPY",
        "Treasuries (IEF)": "IEF",
        "Gold (GLD)": "GLD",
        "US Dollar FX (UUP)": "UUP",
        "Crypto (BTC)": "BTC-USD",
        "RF_RATE": "^IRX",
    }
    raw = yf.download(
        list(tickers.values()), start="2017-01-01", auto_adjust=True, progress=False
    )["Close"]
    df = (
        raw.rename(columns={v: k for k, v in tickers.items()})
        .dropna(subset=["Equities (SPY)"])
        .ffill()
        .bfill()
    )

    rf = (df["RF_RATE"] / 100.0).clip(lower=0.0)
    asset_prices = df[
        [
            "Equities (SPY)",
            "Treasuries (IEF)",
            "Gold (GLD)",
            "US Dollar FX (UUP)",
            "Crypto (BTC)",
        ]
    ]

    print(
        "2. Running Multi-Asset ERC + 8% Target Volatility Index simulation..."
    )
    index_df, weights_df = run_multi_asset_vol_control_index(
        asset_prices, rf, target_vol=0.08, max_leverage=1.50
    )

    print("\n=== INDEX PERFORMANCE TEAR SHEET (EXCESS RETURN BASIS) ===")
    summary = pd.DataFrame({
        "8% Vol-Control ERC (ER)": calculate_metrics(
            index_df["VolControl_8pct_ER_Index"], True
        ),
        "Base ERC Basket (ER)": calculate_metrics(
            index_df["ERC_ER_Index"], True
        ),
        "Equal-Weight 5-Asset (ER)": calculate_metrics(
            index_df["EqualWeight_ER_Benchmark"], True
        ),
    })
    print(summary)

    print("\n=== AVERAGE ASSET SLEEVE ALLOCATION (%) ===")
    print(weights_df.mean().mul(100).round(2).astype(str) + "%")

    index_df.to_csv("multi_asset_index_levels.csv")
    weights_df.to_csv("multi_asset_erc_weights.csv")

    # 3-Panel Publication Chart
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(
        index_df.index,
        index_df["VolControl_8pct_ER_Index"],
        label="8% Vol-Controlled ERC Index (ER)",
        lw=2,
        color="#1f77b4",
    )
    axes[0].plot(
        index_df.index,
        index_df["ERC_ER_Index"],
        label="Uncapped Base ERC Index (ER)",
        lw=1.4,
        color="#2ca02c",
    )
    axes[0].plot(
        index_df.index,
        index_df["EqualWeight_ER_Benchmark"],
        label="Equal-Weight 5-Asset Benchmark (ER)",
        lw=1.1,
        alpha=0.7,
        color="#7f7f7f",
    )
    axes[0].set_title(
        "Multi-Asset Equal Risk Contribution (ERC) & 8% Volatility-Controlled Index",
        fontweight="bold",
    )
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.3)

    axes[1].stackplot(
        weights_df.index, weights_df.T.values * 100.0, labels=weights_df.columns
    )
    axes[1].set_title(
        "Monthly Rebalanced Equal Risk Contribution (ERC) Sleeve Weights (%)",
        fontweight="bold",
    )
    axes[1].set_ylabel("Weight (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend(loc="upper left", ncol=3, fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(
        index_df.index,
        index_df["Dynamic_Exposure"] * 100.0,
        label="Dynamic Leverage / Exposure (%)",
        color="#d62728",
        lw=1.5,
    )
    axes[2].axhline(100.0, color="black", linestyle=":", alpha=0.5)
    ax2_t = axes[2].twinx()
    ax2_t.plot(
        index_df.index,
        index_df["Realized_Vol_Pct"],
        label="Max(20d, 60d) Realized Vol (%)",
        color="#9467bd",
        lw=1.2,
        alpha=0.8,
    )
    axes[2].set_title(
        "Volatility Control Overlay: Dynamic Leverage Multiplier & Realized Volatility",
        fontweight="bold",
    )
    axes[2].set_ylabel("Exposure (%)", color="#d62728")
    ax2_t.set_ylabel("Realized Vol (%)", color="#9467bd")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("project2_multi_asset_summary.png", dpi=150)
    print(
        "\nSaved 'project2_multi_asset_summary.png', 'multi_asset_index_levels.csv', and 'multi_asset_erc_weights.csv'."
    )
    plt.show()


if __name__ == "__main__":
    main()