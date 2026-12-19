# Inventory lab · Version 6.3

A Streamlit research app for one product at one location. One chronological CSV, one objective and three analyses. The included 560-period demonstration is synthetic. The app places no actual orders.

## Run locally

On Windows, extract the complete ZIP and open **Start_Windows.cmd**. The launcher uses Python on PATH, creates a local .venv directory, installs the requirements from the package index and starts a local Streamlit server. Use Python 3.12 if setting up a new environment. An internet connection is needed for the first installation. Keep the terminal open while using the app.

Alternatively, open a terminal in the folder containing app.py and run

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For an existing deployment copy the extracted **contents** to the directory already containing the deployed app.py. Keep all the Python modules included here together, including policy_simulation_engine.py for forecasting. Keep the hidden .streamlit folder for the theme. Exclude local .venv folders, private records and credentials. Verify the sidebar says VERSION 6.3. For confidential records, use an authorized environment. Uploaded histories are held in the active Streamlit session. Reloading the browser may end the session.

## First run

Click **How to use this app** on the home page or **How to use** in the sidebar. The first exercise walks you through finding a stockout in the built-in demo. With the original defaults, Policy 1 has unmet demand in 10 of 28 periods in window 5. Each task has a button that opens its working page. Expand **Step-by-step instructions** there to keep the directions beside the controls. The guide also covers CSV errors, short histories, changing settings and exports.

1. Try the built-in demo or open **History & objective → Upload history or change settings**. Apply the form to commit changes. New history or settings clear prior results.
2. Compare one to six forecast policies under **Policy risk**. Use the same windows for all comparisons. The empirical exceedance rate is the share of windows with stockout frequency strictly above your limit.
3. Under **Root causes**, choose both endpoints, then explain the gap. Include the original order date when investigating a delay. Pre-window commitments are frozen. Positive contributions mean modeled reductions in loss. The best searched benchmark uses hindsight.
4. Under **Learn an order policy**, train and evaluate against a forecast rule. Check stockouts and inventory as well as the weighted score. Under **Next review**, edit current stock, recent sales and incoming deliveries. A zero quantity is valid. The suggestion updates without retraining.
5. **Methods** explains assumptions, calculations and model limits.

## File format

Use examples/blank.csv for the three required columns or examples/example.csv for all supported columns. One row represents one complete period. Use the same interval throughout. Blank quantities are invalid. Zero is allowed. If both date and period are omitted, file order determines chronology.

| Header | Meaning |
| --- | --- |
| sales | Units fulfilled in this period |
| order_qty | Whole units ordered at this period's close, zero if none |
| ending_inventory | Physical on-hand stock at the close, excluding outstanding orders |
| date or period | Optional regularly spaced date or consecutive integer index |
| demand | Optional total unconstrained demand, including fulfilled sales. Supply on every row or just the estimated periods. |
| review | Optional 1 for an ordering opportunity, including a deliberate zero, and 0 otherwise. Defaults to 1 only on positive orders. |
| planned_lead | Periods from this order to promised delivery. Positive integer, defaults to the historical lead setting. |
| actual_lead | Periods from this order to delivery. Defaults to planned lead. Use equal leads on rows without orders. |
| prior_receipts | Deliveries during this period from orders placed before the file starts. Defaults to zero. |
| receipts | Optional total deliveries for checking balances. Include any prior_receipts. |

For a Monday order of 50 due Wednesday and received Thursday, enter 50, 2 and 3 in Monday's order_qty, planned_lead and actual_lead. If recording receipts, enter those 50 in Thursday's receipts. Skip both lead columns for constant on-time delivery. A receipts total alone cannot establish which order was delayed. One full shipment per order is assumed. Include the eventual lead for any open order that is overdue, using a working estimate if the actual date is unknown. The app cannot independently distinguish estimated lead times from observed ones.

Every row must satisfy opening stock + receipts − sales = ending stock. The first opening balance can be inferred from that identity or checked against a supplied value. Adjust for transfers, returns and inventory corrections before importing. Missing demand defaults to sales, plus an optional user-specified uplift only when stock closes at zero. This is a sensitivity scenario. Shortages are unidentifiable from sales alone.

## Policy risk charts

Select the number of policies, then choose a model, lag count, safety coefficient and review interval for each. Models can repeat. Set the test length and number of complete windows, review the split dates and click **Compare policies**. Each policy is evaluated on the same dates. Each fit uses only earlier observations, with the training history expanding between windows. Demand, starting stock and outstanding orders can vary by window.

- **Histogram** counts windows per metric range for each policy, using shared edges and scales. For example, a height of 4 means four test windows scored in that range. The final range includes its upper edge. Hover for contributing window IDs or export the complete bin table.
- **By window** plots the individual scores in chronological order. The first window is the oldest. Hover for dates. Choose a policy and test window below to see its inventory trajectory.
- Select weighted loss, stockout frequency, stock / demand, fill rate, mean ending stock or lost units. P10, median and P90 summarize the original window scores. Shared training data and serial dependence limit statistical interpretation. The charts describe historical variation and give no guarantee about future outcomes.

## Policy evaluation

The shared loss weights stockout-period frequency and mean closing stock divided by mean demand. Set the stockout weight on the history page. A weight of 0.75 leaves 0.25 for inventory. A lead of one means tomorrow's opening for daily data. Orders respect the maximum unit quantity, with no minimum order. Policy risk supports different review intervals. RL reviews every period. New orders have fixed lead times. Existing pending orders at a replay origin use planned dates, with overdue deliveries placed at the next opening. The historical replay for Shapley uses actual delivery dates.

The RL option is a simulator-trained REINFORCE policy over a limited set of inventory coverage targets. It uses actual sales as recent observations and a separate demand series or scenario as the environment. Each training episode replays part of the training prefix. Training batches do not create additional historical data. The final test is excluded from learning. The current order calculator uses the frozen tested model and allows editing the current state. Its policy probabilities describe action selection, not predictive confidence.

With 14 lags and a two-period lead, the app requires at least 120 training periods plus 30 later test periods. These screens are design choices and cannot guarantee accurate learning. Longer histories covering different seasons and demand levels are preferable. Changing settings after looking at the holdout can lead to overfitting. Reserve a fresh evaluation period before adopting a rule. Keep historical risk, hindsight attribution and learned recommendations distinct when interpreting the results.

## Checks

```sh
python -m unittest -v test_unified
python -m unittest -v test_workspace
```

The new tests cover ledger validation, partial estimates, pre-window commitments, delays, loss reconciliation, order timing, matched policy trials, the size screen, quantity limits and separation between learning and holdout periods.
