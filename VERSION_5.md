# Inventory Decision Attribution — Streamlit MVP

This app adapts the user's multi-location inventory simulation, objective function, random-search references, distance-based benchmark selection, and antithetic permutation Shapley estimator into a **single-SKU, single-location** dashboard. It additionally attributes planned-vs-actual lead-time deviations.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Inputs

- `demand.csv`: `period,demand` (integer periods 0…T−1; unconstrained demand, not merely sales when there are stockouts).
- `orders.csv`: `order_id,period,quantity,planned_lead,actual_lead` (period/lead columns are nonnegative integers; one unique ID per order).
- Optional `inventory.csv`: `period,ending_inventory` (used for auditing only).
- Set initial on-hand inventory and max order quantity in the sidebar. Existing pre-horizon pipeline and partial receipts are not yet supported.

The app provides editable example data if you have not uploaded files. The algorithm includes each changed order quantity and each changed lead-time realization as a separate player. Its coalition value starts from observed orders/actual leads and switches the selected players to reference quantities/planned leads. The Shapley sum equals observed loss minus the **weighted mean of the individual reference losses**; do not evaluate a rounded weighted-average reference policy and expect its nonlinear loss to match this mean.

**Limits:** Best-found stochastic search does not guarantee a global optimum. The app uses a realized demand path (perfect hindsight), no supplier/shared-capacity constraints, no split deliveries, no ordering while goods are already in transit before t=0, and no multi-location coupling. Its objective is stockout-period frequency plus normalized average ending inventory, not units of lost demand. If only sales are available and stockouts occurred, demand is censored and cannot be substituted without an estimate.

## Methodology page

Use **Navigation → Methodology & computation** in the sidebar for a detailed explanation of the actual objective, simulation, reference search and selection, lead-time counterfactuals, Shapley estimation, uncertainty, endpoints, and interpretation. The page is implemented in `methodology.py`.

## Inventory Policy Simulation & Evaluation (new)

From the sidebar choose **Inventory policy simulation**. Supply a chronological CSV with a
`demand` column and optionally a `period` (0-based consecutive) or regularly spaced
`date` column. A synthetic example is provided. Configure forecasting model (moving
average, ridge, random forest, gradient boosting, MLP), lag window `W`, lead time `L`,
review interval `I`, safety coefficient `alpha`, initial on-hand inventory, first
training length, test-window length and stockout objective weight.

The new module conducts **expanding-window rolling-origin backtests**. Forecasting
models are refit before each window, and test windows do not overlap. At a review
period `t`, immediately after demand, the algorithm uses a recursive `L+I` step
forecast and computes (1) projected end-of-`t+L` inventory, including prior pipeline
receipts, and (2) target demand for periods `t+L+1` through `t+L+I` multiplied
by `1+alpha`. The nonnegative, rounded-up order arrives at the **start of period
`t+L+1`**. Order times are relative to each test window's start.

Each window resets to the specified initial inventory and starts with **no
outstanding orders**. During the test period only fulfilled sales, not hidden
unmet demand, enter the forecast lag history. The uploaded data is assumed to be
uncensored demand for ground-truth evaluation. Results include stockout frequency,
fill rate, normalized average inventory, composite objective, trajectory charts,
and downloadable CSV reports. Across-window histograms/quantiles are descriptive,
not independent-replicate confidence intervals.

## Version 4: Diagnostics, run selection, and computation documentation

- The **Methodology & computation** page now contains full mathematical and statistical documentation for the Inventory Policy Simulation & Evaluation page, including one-step accuracy definitions, recursive multi-step forecasts, order timing, inventory balances, rolling backtest construction, and limitations. The simulation page links to this documentation instead of repeating the long derivation.
- Forecast diagnostics (per test run): in-sample training-fit **RMSE, MAE, WAPE, and signed bias**; out-of-sample **one-step** test RMSE, MAE, WAPE, and bias. Test predictions are made immediately before the period's demand is observed, with previous fulfilled sales in the lag context. The results are *not* directly multi-horizon recursive forecasting accuracy. WAPE is missing if total demand equals zero.
- Histogram hover now displays the **value interval, number of windows, and constituent run IDs**. The word "Windows: 1" in the old chart was simply the number of windows in that histogram bin, not an identification of Run 1.
- Completed backtest data is stored in Streamlit session state: selecting a different run no longer erases the charts. If a parameter or dataset changes, the last results remain visible but are explicitly marked **stale** until rerun.
- Choose **number of chronological test windows** and whether to evaluate the **earliest** or **most recent** eligible complete non-overlapping windows. The maximum available count is floor((N - initial_training_periods) / test_window_length). For the "most recent" option, candidates remain anchored to the initial training boundary and any incomplete trailing window is excluded.

The prior **Analysis dashboard** remains unchanged in its computational behavior.

## Version 5: clearer policy-performance charts

- For fewer than 10 windows, inventory-performance distributions are displayed as per-run dot plots rather than thin, misleading histogram bars. For 10+ windows, the app shows a genuine count histogram with mean/median reference lines and hover information identifying contributing run IDs. Choose `Individual windows` or `Histogram` to override the default.
- Historical-window performance is now displayed with **three independent bar charts** (stockout frequency, normalized average inventory, composite loss), not overlaid lines on a common y-axis.
- Computation documentation explains these display choices. The Shapley attribution dashboard and existing simulator algorithms are unchanged.
