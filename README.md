# Multi-Asset Volatility-Controlled Risk Parity Index

A quantitative multi-asset index engine combining **Equities (`SPY`)**, **Sovereign Treasuries (`IEF`)**, **Gold (`GLD`)**, **US Dollar FX (`UUP`)**, and **Digital Assets (`BTC-USD`)** via monthly **Equal Risk Contribution (ERC)** optimization, wrapped in an institutional **8% Target Volatility Risk-Control Overlay**.

![Multi-Asset Vol-Control Summary](project2_multi_asset_summary.png)

## Index Methodology & Construction Rules

1. **Cross-Asset Universe:** 5 distinct macro sleeves covering Equities, Fixed Income, Commodities, FX, and Crypto, denominated in USD Excess Return (net of daily overnight Treasury financing rates) and Total Return variants.
2. **Equal Risk Contribution (ERC) Allocation:**
   - Rebalanced on the last business day of each month using a 252-day rolling window with exponentially weighted covariance ($\text{halflife} = 21\text{ days}$, $\lambda \approx 0.967$).
   - Weights $w \in [0.02, 0.45]$ are solved via Sequential Least Squares Programming (`SLSQP`) so every asset sleeve contributes identical marginal risk:
     $$w_i \frac{(\Sigma w)_i}{\sqrt{w^T \Sigma w}} = \frac{\sqrt{w^T \Sigma w}}{N}$$
   - Applied with a $T-1$ implementation lag and $5\text{ bps}$ one-way turnover transaction cost deduction.
3. **Volatility-Control Overlay ($8\%$ Target Vol):**
   - Daily realized volatility is measured conservatively as $\sigma_t = \max(\sigma_{20d}, \sigma_{60d})$ to de-lever rapidly during volatility spikes and re-lever gradually during recoveries.
   - Dynamic exposure $E_t = \min\left(1.50, \frac{0.08}{\sigma_{t-2}}\right)$ incorporates a $T-2$ observation lag and a $150\%$ leverage cap.

## Quickstart

```bash
pip install -r requirements.txt
python multi_asset_index.py