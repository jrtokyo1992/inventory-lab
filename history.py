"""Shared single-product ledger, objective and date-bounded attribution."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from engine import Config, simulate, allocate, select_references
from policy_simulation_engine import demo_demand


@dataclass(frozen=True)
class Rules:
    weight: float = .75
    lead: int = 2
    interval: int = 1
    cap: int = 180
    pack: int = 1

    def __post_init__(self):
        if not 0 <= self.weight <= 1 or min(self.interval, self.lead, self.pack) < 1 or self.cap < self.pack:
            raise ValueError("Choose a valid weight, positive lead and interval, and a cap of at least one pack.")

    def constrain(self, q):
        return np.clip(np.ceil(np.asarray(q) / self.pack - 1e-10), 0, self.cap // self.pack) * self.pack


def example():
    d = demo_demand(560).demand.to_numpy()
    rng = np.random.default_rng(7)
    a = np.zeros(len(d)+10)
    stock = 70
    rows = []
    for t, dem in enumerate(d):
        review = int(t % 4 == 0)
        lag = 2 + (int(rng.choice([0, 1, 2], p=[.67, .22, .11])) if review else 0)
        qty = max(0, int(125 + .023*t + rng.integers(-24, 24) - max(0, stock + a[t] - dem) - a[t+1:t+5].sum())) if review else 0
        sales = min(stock + a[t], dem)
        stock += a[t] - sales
        a[t+lag] += qty
        rows.append((t, int(sales), qty, int(stock), dem, review, 2, lag, int(a[t]), 0))
    out = pd.DataFrame(rows, columns="period sales order_qty ending_inventory demand review planned_lead actual_lead receipts prior_receipts".split())
    out.insert(0, 'date', pd.date_range('2024-01-01', periods=len(d)).strftime('%Y-%m-%d'))
    return out


def numbers(frame, col, default=None, integer=False):
    if col not in frame and default is None:
        raise ValueError(f"Missing column {col}. Download the example for column names.")
    v = pd.to_numeric(frame[col], errors="coerce").to_numpy(float) if col in frame else np.broadcast_to(default, len(frame)).astype(float)
    bad = ~np.isfinite(v) | (v < 0)
    if integer:
        bad |= (v != np.floor(v)) | (v > 10**9)
    if bad.any():
        raise ValueError(f"Check {col} at row {np.flatnonzero(bad)[0]+1} of the data. Use finite, nonnegative " +
                         ("integers." if integer else "numbers."))
    return v.astype(int) if integer else v


def ledger(raw, default_lead=2, opening=None, extra=0.):
    if len(raw) < 2:
        raise ValueError("Provide at least two periods.")
    f = raw.reset_index(drop=True).copy()
    ix = np.arange(len(f))
    if 'period' in f:
        p = numbers(f, 'period', integer=True)
        if (np.diff(p) != 1).any():
            raise ValueError("Periods must be consecutive and increasing.")
    if 'date' in f:
        dates = pd.to_datetime(f.date, errors="raise")
        if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing or (len(f)>2 and pd.infer_freq(dates) is None):
            raise ValueError("Use regularly spaced dates in ascending order with no duplicates.")
        labels = dates.astype(str)
    else:
        labels = f.period.astype(str) if 'period' in f else pd.Series(ix).astype(str)
    sales, end = numbers(f, 'sales'), numbers(f, 'ending_inventory')
    q = numbers(f, 'order_qty', integer=True)
    review = numbers(f, 'review', q>0, True)
    if np.any(review > 1) or np.any((review == 0) & (q > 0)):
        raise ValueError("Review must be 0 or 1. Every positive order requires review=1.")
    if 'planned_lead' in f:
        f['planned_lead'] = f.planned_lead.fillna(default_lead)
    plan = numbers(f, 'planned_lead', default_lead, True)
    if 'actual_lead' in f:
        f['actual_lead'] = f.actual_lead.fillna(pd.Series(plan))
    actual = numbers(f, 'actual_lead', plan, True)
    if min(plan.min(),actual.min()) < 1:
        raise ValueError("Lead times must be positive. Use 1 for next-period delivery.")
    if ((q == 0) & (actual != plan)).any():
        raise ValueError("For zero orders, set actual_lead equal to planned_lead.")
    prior = numbers(f, 'prior_receipts', 0)
    received = prior.copy()
    due = ix + actual
    valid = due < len(f)
    np.add.at(received, due[valid], q[valid])
    def check(x, y, msg):
        mismatch = np.flatnonzero(~np.isclose(x,y,atol=1e-7,rtol=0))
        if len(mismatch):
            i = mismatch[0]
            raise ValueError(f"{msg} at {labels.iloc[i]}. Expected {x[i]:g}, found {y[i]:g}.")
    if 'receipts' in f:
        check(received, numbers(f,'receipts'), "Receipt mismatch. Check lead times and prior_receipts")
    if opening is None:
        opening = end[0] + sales[0] - received[0]
    if not np.isfinite(opening) or opening < -1e-8:
        raise ValueError("Opening stock cannot be negative. Check first-period receipts.")
    starts = np.r_[max(0.,opening),end[:-1]]
    available = starts + received
    check(available - sales, end, "Inventory imbalance. Check sales, orders, stock and prior_receipts")
    fallback = sales + (end<=1e-9)*extra
    if 'demand' in f:
        f['demand'] = f.demand.fillna(pd.Series(fallback))
    demand = numbers(f,'demand',fallback)
    check(np.minimum(available,demand), sales, "Sales differ from the lesser of demand and available stock")
    return pd.DataFrame(dict(label=labels,opening=starts,receipts=received,sales=sales,demand=demand,
        ending_inventory=end,order_qty=q,review=review,planned_lead=plan,actual_lead=actual,
        prior_receipts=prior,actual_due=due,planned_due=ix+plan))


def score(d, stock, lost, w):
    demand = np.mean(d)
    oos = float(np.mean(np.asarray(lost)>1e-9))
    inv = float(np.mean(stock))
    norm = inv/max(demand,1e-8)
    return dict(stockout_rate=oos, normalized_inventory=norm, avg_inventory=inv,
                fill_rate=1-np.sum(lost)/max(np.sum(d),1e-8), loss=w*oos+(1-w)*norm,
                lost_units=float(np.sum(lost)))


def open_orders(f, start):
    # At the close of start-1 only outstanding status and plans are known.
    old = f.iloc[:start]
    pending = old[(old.actual_due>=start) & (old.order_qty>0)]
    return [(max(1,int(r.planned_due-start+1)),int(r.order_qty)) for r in pending.itertuples()]


def fast_loss(d,idx,q,leads,fixed,cfg):
    # Reflect cumulative net flow at zero for the lost-sales model.
    inflow=fixed.copy()
    due=idx+leads
    inside=due<len(d)
    np.add.at(inflow,due[inside],q[inside])
    net=cfg.initial_inventory+np.cumsum(inflow-d)
    cumulative_lost=np.maximum.accumulate(np.maximum(0.,-net))
    freq=(np.diff(cumulative_lost,prepend=0.)>1e-9).mean()
    return cfg.weight*freq+(1-cfg.weight)*(net+cumulative_lost).mean()/max(d.mean(),1e-8)


def attribute(f, first, last, rules, budget=400, pairs=150, k=1, seed=42):
    """All rows before the selection are fixed. Include receipts from earlier orders."""
    if not 0 <= first <= last < len(f):
        raise ValueError('Select a valid period range.')
    part = f.iloc[first:last+1]
    events = part[part.review==1]
    idx = events.index.to_numpy()-first
    q, actual, plan = (events[c].to_numpy(int) for c in ('order_qty','actual_lead','planned_lead'))
    fixed = part.receipts.to_numpy(float).copy()
    due = idx + actual
    inside = due<len(part)
    np.add.at(fixed,due[inside],-q[inside])
    cfg = Config(rules.weight,0,rules.cap,float(part.opening.iloc[0]),
                 tuple((int(i),float(fixed[i])) for i in np.flatnonzero(fixed)))
    d = part.demand.to_numpy()
    def sim(v, leads=plan):
        return simulate(d,idx,v,leads,cfg)
    obs = sim(q,actual)
    np.testing.assert_allclose(obs['trajectory'].ending_inventory,part.ending_inventory,atol=1e-7)
    # Late orders with neither endpoint inside the range cannot influence this loss.
    movable = idx+plan < len(d)
    base = np.array([d[t:min(t+rules.interval,len(d))].sum() for t in idx+plan])
    rng = np.random.default_rng(seed)
    candidates = set()
    def add(x):
        candidates.add(tuple(np.where(movable, rules.constrain(x), q).astype(int)))
    for x in (base, q, base*.8, base*1.2, q*0):
        add(x)
    for j in range(budget):
        x = (q if j%2 else base) + rng.normal(0, max(1,d.mean()), len(q))
        add(x)
    def evaluate(v, leads):
        return fast_loss(d,idx,np.asarray(v),leads,fixed,cfg)
    scored = sorted((evaluate(x,plan),x) for x in candidates)
    if k==1:
        refs=[dict(policy=np.asarray(scored[0][1],int),loss=scored[0][0],weight=1.)]
    else:
        refs=select_references(scored[:8],q,k,weighting='distance')
    n = sum(any(r['policy'][i]!=v for r in refs) for i,v in enumerate(q))+sum(actual!=plan)
    attr,audit = allocate(d,idx,q,actual,plan,refs,cfg,M=pairs,seed=seed,exact=n<=10,loss_evaluator=evaluate)
    if len(attr):
        attr.insert(0,"decision_period", events.label.to_numpy()[attr.order_index.to_numpy()-1])
        attr = attr.sort_values('contribution',ascending=False)
    audit['observed'] = obs['loss']
    audit['reference'] = sum(r['weight']*r['loss'] for r in refs)
    audit['exact'] = n<=10
    audit['fixed_receipts'] = fixed.sum()
    if abs(attr.contribution.sum() - (audit['observed']-audit['reference']))>1e-7:
        raise ArithmeticError("Failed to reconcile the attribution to the loss difference.")
    trace = part[['label','ending_inventory']].copy()
    orders = events[['label','order_qty','planned_lead','actual_lead']].copy()
    for j,r in enumerate(refs,1):
        name = f"Reference {j} ({r['weight']:.1%})"
        trace[name]=sim(r['policy'])['trajectory'].ending_inventory.to_numpy()
        orders[name]=r['policy']
    return attr,audit,trace,orders
