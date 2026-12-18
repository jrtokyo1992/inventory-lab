"""Common future-policy simulator and simulator-trained REINFORCE policy."""
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from policy_simulation_engine import DemandForecaster, MODEL_OPTIONS
from history import Rules, score, open_orders


@dataclass(frozen=True)
class Strategy:
    model: str = 'Ridge'
    context: int = 14
    safety: float = .2
    review: int = 1

    def __post_init__(self):
        if self.model not in MODEL_OPTIONS or self.context<1 or self.safety<0 or self.review<1:
            raise ValueError("Choose a model, positive context and nonnegative safety coefficient.")

    @property
    def title(self):
        return f"{self.model} · W={self.context} · I={self.review} · {self.safety:.1%}"


def coverage(r):
    return r.lead + r.interval - 1


def demand_order(model, history, onhand, pipeline, r, safety):
    """Decision before the next period opens. pipeline[0] is due next period."""
    forecast = model.forecast(history, coverage(r))
    pre = r.lead-1
    net = onhand + pipeline[:pre].sum() - forecast[:pre].sum()
    target = (1+safety)*forecast[pre:].sum()
    return float(r.constrain(target-net-pipeline[pre:coverage(r)].sum()))


def backtest(f, start, stop, rules, policy, fitted=None):
    """Replay [start,stop) with the first review at close of start-1."""
    train = f.iloc[:start]
    if start<policy.context+2 or stop>len(f) or stop<=start:
        raise ValueError('Allow enough training history and at least one test period.')
    if isinstance(policy,Strategy) and fitted is None:
        fitted = DemandForecaster(policy.model,policy.context,42).fit(train.demand)
    sales = list(train.sales.tail(policy.context))
    stock = float(train.ending_inventory.iloc[-1])
    h = coverage(rules)
    pipe = np.zeros(stop-start+h+1)
    for offset,qty in open_orders(f,start):
        if offset<=len(pipe):
            pipe[offset-1] += qty
    rows = []
    for j,t in enumerate(range(start,stop)):
        order = 0.
        if j % rules.interval==0:
            incoming = pipe[j:j+h]
            if isinstance(policy,Strategy):
                order = demand_order(fitted,sales,stock,incoming,rules,policy.safety)
            else:
                order = policy.decision(stock,sales,incoming)[0]
            pipe[j+rules.lead-1] += order
        available = stock + pipe[j]
        d = float(f.demand.iat[t])
        sold = min(available,d)
        sales.append(sold)
        stock = max(available-d,0.)
        rows.append((f.label.iat[t], f.label.iat[t-1], order, pipe[j],d,sold,d-sold,stock))
    path=pd.DataFrame(rows,columns=['period','previous_close','order_at_previous_close','receipts',
                                    'demand','fulfilled_sales','lost','ending_inventory'])
    result=score(path.demand,path.ending_inventory,path.lost,rules.weight)
    return result,path


def compare(f,rules,policies,horizon,n,progress=None):
    if not policies or n<1 or horizon<1 or len(f)-horizon*n < max(p.context for p in policies)+2:
        raise ValueError("Reduce the window count, horizon or lag length to leave enough training history.")
    results,paths=[],[]
    for run,s in enumerate(range(len(f)-horizon*n,len(f),horizon),1):
        cache={}
        for i,p in enumerate(policies,1):
            key=(p.model,p.context)
            if key not in cache:
                cache[key]=DemandForecaster(*key,seed=42).fit(f.demand.iloc[:s])
            metrics,path=backtest(f,s,s+horizon,replace(rules,interval=p.review),p,cache[key])
            title=f'{i} · {p.title}'
            results.append(dict(policy=title,run=run,start=f.label.iat[s],end=f.label.iat[s+horizon-1],**metrics))
            paths.append(path.assign(policy=title,run=run))
            if progress:
                progress(((run-1)*len(policies)+i)/(len(policies)*n))
    return pd.DataFrame(results),pd.concat(paths,ignore_index=True)


def minimum(r,w):
    """Engineering guardrails, not statistical guarantees."""
    return max(120,w+30*r.interval+2*r.lead), max(30,10*r.interval,2*coverage(r))


# A policy on coverage levels induces state-dependent, pack-constrained orders.
LEVELS=np.array([0.,.60,.80,.95,1.,1.10,1.25,1.50,1.85])
@dataclass
class Agent:
    rules: Rules
    context: int
    mean: float
    theta: np.ndarray

    def choices(self,stock,recent,pipe):
        r=self.rules
        h=coverage(r)
        local=recent.mean(axis=1)
        scale=self.mean
        rate=.65*local+.35*scale
        before=pipe[:,:r.lead-1].sum(axis=1)
        pending=pipe[:,:h].sum(axis=1)
        # Include the due-date profile in the policy, alongside stock position.
        weights=np.arange(h,0,-1)/h
        early=(pipe[:,:h]*weights).sum(axis=1)
        size=h*scale
        features=np.column_stack([np.ones(len(stock)),local/scale-1,
             recent[:,-min(3,self.context):].mean(axis=1)/scale-local/scale,
             recent.std(axis=1)/scale,stock/size,before/size,early/size,pending/size,
             (stock+pending)/size-1,(recent==0).mean(axis=1)]).clip(-4,4)
        quantities=r.constrain(rate[:,None]*h*LEVELS[None,:]-(stock+pending)[:,None])
        logits=features@self.theta
        # Mask repeated feasible actions caused by caps, zero floors and packs.
        logits[:,1:]=np.where(np.diff(quantities,axis=1)>0,logits[:,1:],-np.inf)
        probs=np.exp(logits-logits.max(axis=1,keepdims=True))
        probs/=probs.sum(axis=1,keepdims=True)
        return features,quantities,probs

    def decision(self,stock,sales,pipe):
        if len(sales)<self.context or len(pipe)!=coverage(self.rules):
            raise ValueError("Supply the full sales context and planned receipts for the protection horizon.")
        values=np.r_[stock,sales,pipe].astype(float)
        if not np.isfinite(values).all() or np.any(values<0):
            raise ValueError('All state values must be finite and nonnegative.')
        _,q,p=self.choices(np.array([float(stock)]),np.array([sales[-self.context:]],float),np.array([pipe],float))
        table=pd.DataFrame(dict(quantity=q[0].astype(int),policy_probability=p[0]))
        return int(q[0,p[0].argmax()]), table[table.policy_probability>0].reset_index(drop=True)


def train_agent(train,r,w,steps=64,seed=42,progress=None):
    """Monte Carlo policy gradient. The function receives only pre-holdout rows."""
    if w<1 or len(train)<minimum(r,w)[0] or train.demand.mean()<=0:
        raise ValueError("Insufficient training history or zero training demand.")
    rng=np.random.default_rng(seed)
    agent=Agent(r,w,float(train.demand.mean()),np.zeros((10,len(LEVELS))))
    agent.theta[0,4]=.05
    episode=12*r.interval+r.lead
    h=coverage(r)
    batch=64
    times=np.arange(w,len(train)-episode+1)
    sales=train.sales.to_numpy()
    demand=train.demand.to_numpy()
    inventory=train.ending_inventory.to_numpy()
    scheduled=np.zeros((len(train),h))
    # Outstanding status at an origin is observable. Never expose future delay lengths.
    for j,qty,plan,due in train[['order_qty','planned_due','actual_due']].itertuples():
        if qty>0:
            a=np.arange(max(j+1,plan-h+1),min(len(train),due+1))
            scheduled[a,np.maximum(0,plan-a)]+=qty
    curve=[]
    first=second=0.
    for step in range(1,steps+1):
        # Two independent actions paths per start. Each serves as the other's baseline.
        starts=np.repeat(rng.choice(times,batch//2),2)
        recent=sales[starts[:,None]+np.arange(-w,0)]
        stock=inventory[starts-1].copy()
        pipe=np.zeros((batch,episode+h))
        pipe[:,:h]=scheduled[starts]
        rewards=np.empty((batch,episode))
        idx=np.arange(batch)
        records=[]
        for j in range(episode):
            if j%r.interval==0 and j+r.lead<=episode:
                x,q,p=agent.choices(stock,recent,pipe[:,j:j+h])
                act=np.minimum((rng.random((batch,1))>p.cumsum(axis=1)).sum(axis=1),len(LEVELS)-1)
                pipe[:,j+r.lead-1]+=q[idx,act]
                grad=-p
                grad[idx,act]+=1
                records.append((j,x,grad))
            available=stock+pipe[:,j]
            d=demand[starts+j]
            sold=np.minimum(d,available)
            stock=available-sold
            recent=np.column_stack((recent[:,1:],sold))
            rewards[:,j]=-(r.weight*((d-sold)>1e-9)+(1-r.weight)*stock/agent.mean)
        returns=rewards[:,::-1].cumsum(axis=1)[:,::-1]
        g=np.zeros_like(agent.theta)
        for j,x,grad in records:
            advantage=returns[:,j] - returns[idx^1,j]
            g+=x.T@(advantage[:,None]*grad)
        g/=batch*episode
        first=.9*first+.1*g
        second=.999*second+.001*g*g
        agent.theta+=.055*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1e-8)
        curve.append(dict(update=step,mean_training_cost=-rewards.mean()))
        if progress:
            progress(step/steps)
    return agent,pd.DataFrame(curve)


def evaluate_agent(f,r,w,holdout,baseline,progress=None):
    need,minimum_test=minimum(r,w)
    start=len(f)-holdout
    if start<need or holdout<minimum_test or start<baseline.context+2:
        raise ValueError(f"Reserve at least {need} training and {minimum_test} test periods.")
    agent,curve=train_agent(f.iloc[:start],r,w,progress=progress)
    results=[]; paths=[]
    for title,policy in [('Learned policy',agent),('Forecast rule',baseline)]:
        metrics,path=backtest(f,start,len(f),r,policy)
        results.append(dict(policy=title,**metrics))
        paths.append(path.assign(policy=title))
    return agent,curve,pd.DataFrame(results),pd.concat(paths,ignore_index=True)
