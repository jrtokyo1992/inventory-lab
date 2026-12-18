"""Single-product workflow for policy comparisons, attribution and ordering."""
import hashlib
import io
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from history import example, ledger, Rules, score, attribute, open_orders
from decisions import Strategy, compare, evaluate_agent, minimum, coverage, MODEL_OPTIONS

PAGES = ['History & objective','Policy risk','Root causes','Learn an order policy','Methods']
TEAL, BLUE, ORANGE = '#08796c', '#3864ab', '#c35a31'


def csv(df,name,label):
    st.download_button(label,df.to_csv(index=False).encode('utf-8-sig'),name+'.csv','text/csv',key='csv_'+name)


def switch(page):
    st.session_state.section = page


def init():
    if 'project' not in st.session_state:
        frame=example()
        st.session_state.project=dict(data=ledger(frame),raw=frame,rules=Rules(),name='Synthetic demo',
                                      mode='Demand supplied',default=2,extra=0.,opening=None,version=0)


def heading(p):
    f,r=p['data'],p['rules']
    st.caption(f"{p['name']}   /   {len(f):,} periods   /   {f.label.iloc[0]} – {f.label.iloc[-1]}   /   {p['mode']}")
    if 'demand' not in p['raw'] or p['raw'].demand.isna().any():
        st.warning("Unmet demand is unknown. Treat these results as a sales-based scenario. Historical stockouts can be understated, especially with no added demand on empty days.")
    if f.demand.sum()==0:
        st.warning("All demand is zero. Normalized inventory is uninformative. Add a demand scenario before comparing policies.")


def sales_chart(df):
    long=df[['label','sales','ending_inventory']].rename(columns={'ending_inventory':'Ending stock','sales':'Sales'}).melt('label',var_name='series',value_name='units')
    long['period']=np.tile(np.arange(len(df)),2)
    chart=alt.Chart(long).mark_line(strokeWidth=1.7).encode(
        x=alt.X('period:Q',title='Period index',axis=alt.Axis(tickMinStep=1)),
        y=alt.Y('units:Q',title='Units'),color=alt.Color('series:N',scale=alt.Scale(range=[TEAL,BLUE]),legend=alt.Legend(orient='top',title=None)),
        tooltip=['label:N','series:N','units:Q'])
    st.altair_chart(chart.properties(height=200),width='stretch')


def home(p):
    st.title('Inventory decisions')
    st.write('Load one product at one location. Use the same history and loss function to compare policies, explain a past gap and test a new order.')
    f,r=p['data'],p['rules']
    with st.expander('Upload history or change settings',expanded=False):
        st.caption('Minimum CSV columns  ·  sales, order_qty, ending_inventory. You can also include date, demand and delivery information.')
        with st.form('history_form'):
            source=st.radio('Without a new upload',['Keep active history','Synthetic demo'],horizontal=True)
            up=st.file_uploader('Product history · CSV with headers',type=['csv'])
            st.caption('A new file takes priority. Use one row per period, oldest first. Example files are below.')
            a,b,c=st.columns(3)
            default=a.number_input('Historical lead if omitted',1,365,p['default'])
            infer=b.checkbox('Infer initial stock',value=p['opening'] is None)
            initial=c.number_input('Initial stock before receipts',min_value=0.,value=float(f.opening.iat[0]))
            extra=st.number_input('Extra units if stock ends at zero and demand is unknown',min_value=0.,value=float(p['extra']),help='A scenario assumption. Zero means replay sales as demand. Supplied demand values always win.')
            st.markdown('**Shared objective**')
            weight=st.slider('Stockout weight',0.,1.,r.weight,.05)
            st.caption('The remaining weight applies to mean ending inventory divided by mean demand. The inventory term can exceed one.')
            a,b=st.columns(2)
            lead=a.number_input('Future delivery lead in periods',1,90,r.lead)
            cap=b.number_input('Maximum order per period in units',1,10**8,r.cap)
            st.caption('The learned policy reviews every period and can order any of its candidate quantities from zero up to this limit.')
            st.caption('An order placed after demand today arrives before demand L periods later. Historical order dates and recorded leads stay fixed for attribution.')
            apply=st.form_submit_button('Apply history and settings',type='primary')
        if apply:
            try:
                if up is not None:
                    raw=pd.read_csv(io.BytesIO(up.getvalue()))
                    name=up.name
                elif source=='Synthetic demo':
                    raw,name=example(),'Synthetic demo'
                else:
                    raw,name=p['raw'],p['name']
                rules=Rules(weight,lead,1,cap,1)
                data=ledger(raw,default,None if infer else initial,extra)
                mode='Demand supplied' if 'demand' in raw and not raw.demand.isna().any() else ('Partial estimates' if 'demand' in raw and raw.demand.notna().any() else 'Sales proxy') + f' · empty-period uplift {extra:g}'
                new=dict(data=data,raw=raw,name=name,mode=mode,rules=rules,extra=extra,default=default,
                         opening=None if infer else initial,version=p['version']+1)
                st.session_state.project=new
                for key in ('risk_result','cause_result','rl_result'):
                    st.session_state.pop(key,None)
                st.rerun()
            except (ValueError,TypeError,UnicodeError,pd.errors.ParserError) as exc:
                st.error(f'{exc} The previous history remains active.')
    with st.expander('CSV format and sample data'):
        st.markdown("""Use **sales**, **order_qty** and **ending_inventory** on every row. Use 0 for periods without an order. Choose a consistent time unit. An optional **period** or **date** identifies each row.

- **demand** gives the full demand including lost sales. You can supply estimates only on stockout dates. Leave the rest blank or omit the column.
- **planned_lead** and **actual_lead** give positive period counts on each row. Omitted actual lead uses plan. Omitted plan uses the historical default. Leave unused cells blank. A Monday order due Wednesday but delivered Thursday has planned lead 2 and actual lead 3 with daily rows.
- **review** marks order opportunities as 1, including deliberate zero quantities. With no such column only positive orders can change in attribution.
- **prior_receipts** records deliveries from orders placed before the file starts. **receipts** optionally checks total arrivals. Full deliveries and one order per period are assumed. Resolve returns, transfers and adjustments before upload.
""")
        csv(example(),'inventory_history','Download full example CSV')
        csv(example().iloc[:0][['date','sales','order_qty','ending_inventory','demand']],'product_template','Download blank template')
    if p['version']==0:
        st.info('A 560-period example is ready. Explore it below, or expand Upload history or change settings to use your own data.')
    st.subheader('Active history')
    heading(p)
    metrics=score(f.demand,f.ending_inventory,f.demand-f.sales,r.weight)
    a,b,c,d=st.columns(4)
    a.metric('Order decisions',int(f.review.sum()))
    b.metric('Late orders',int(((f.order_qty>0)&(f.actual_lead>f.planned_lead)).sum()))
    c.metric('Empty periods',int((f.ending_inventory<=1e-9).sum()))
    d.metric('Historical loss',f"{metrics['loss']:.3f}")
    sales_chart(f.tail(1500).reset_index(drop=True))
    if len(f)>1500:
        st.caption('Chart shows the last 1,500 periods. The table includes the complete history.')
    with st.expander('Check the reconciled ledger'):
        st.caption('Due indices start at 0. An index beyond the last recorded period indicates an outstanding order.')
        st.dataframe(f,width='stretch')
        csv(f,'verified_ledger','Export ledger')
    if 'actual_lead' not in p['raw'] or p['raw'].actual_lead.isna().all():
        st.info('Actual leads were omitted. The analysis assumes on-time receipts, so it cannot identify delay contributions.')
    cols=st.columns(3)
    for col,page,desc in zip(cols,PAGES[1:4],['Compare service levels and inventory across matched windows.','Explain a period using order and delivery corrections.','Test a learned policy and calculate the next order.']):
        with col:
            st.button(page,on_click=switch,args=(page,),width='stretch')
            st.caption(desc)


def configure(key,default_model='Ridge',safety=.2):
    risk=key!='baseline'
    cols=st.columns([2,1,1,1] if risk else [2,1,1])
    a,b,c=cols[:3]
    model=a.selectbox('Forecast model',MODEL_OPTIONS,index=MODEL_OPTIONS.index(default_model),key=key+'_model')
    w=b.number_input('Sales lags',1,365,14,key=key+'_lags')
    alpha=c.number_input('Safety coefficient',0.,5.,safety,step=.05,key=key+'_alpha')
    interval=cols[3].number_input('Review every',1,90,1,key=key+'_interval') if risk else 1
    return Strategy(model,w,alpha,interval)


def result(key,signature,clicked,work):
    if clicked:
        try:
            with st.spinner('Running analysis…'):
                output=work()
            st.session_state[key]=(signature,output)
        except (ValueError,ArithmeticError,RuntimeError) as exc:
            st.error(str(exc))
            return None
    stored=st.session_state.get(key)
    if stored and stored[0]!=signature:
        st.info('Settings changed. Run again to update the results.')
        return None
    return stored[1] if stored else None


def trace_plot(paths,choice):
    d=paths[paths.policy==choice]
    st.line_chart(d.set_index('period')[['ending_inventory','demand','fulfilled_sales']],height=220)
    st.caption('Each row includes the order entered at the previous close and the receipt at this opening.')
    st.dataframe(d,hide_index=True,width='stretch')


def risks(p):
    st.title('Policy risk')
    heading(p)
    f,r=p['data'],p['rules']
    st.write('Compare forecasting and safety-stock choices on the same recent windows. Each starts with its recorded stock and pending orders. Choose how often each policy orders. New orders use the shared lead and quantity limit.')
    a,b,c=st.columns(3)
    n=a.number_input('Policies',1,5,2,key='count')
    h=b.number_input('Periods per window',1,10000,28,key='horizon')
    limit=c.slider('Stockout frequency limit',0.,1.,.10,.01,format='%.2f',help='0.10 means a stockout in 10% of periods.')
    models=['Ridge','Moving average','Random forest','Gradient boosting','MLP']
    plans=[]
    for j in range(n):
        st.markdown(f'**Policy {j+1}**')
        plans.append(configure(f'p{j}',models[j],.20 if j==0 else .10))
    max_n=(len(f)-max(x.context for x in plans)-2)//h
    if max_n<1:
        st.warning('Reduce the period count or lag length. There is too little training history for this test.')
        return
    runs=st.number_input('Most recent complete windows',1,int(max_n),min(6,int(max_n)),key=f'nruns{max_n}')
    st.caption(f'The first training sample contains {len(f)-runs*h} periods. Each later sample includes one more completed window.')
    if h<r.lead:
        st.warning('No new order can arrive during a window this short.')
    def work():
        bar=st.progress(0.)
        try:
            return compare(f,r,plans,h,runs,bar.progress)
        finally:
            bar.empty()
    out=result('risk_result',(p['version'],tuple(plans),runs,h),st.button('Compare policies',type='primary'),work)
    if out is None:
        return
    s,paths=out
    table=s.assign(above_limit=s.stockout_rate>limit).groupby('policy',sort=False).agg(
        mean_loss=('loss','mean'), mean_stockout=('stockout_rate','mean'),fill_rate=('fill_rate','mean'),
        inventory_ratio=('normalized_inventory','mean'),windows_over_limit=('above_limit','sum'),
        share_over_limit=('above_limit','mean'),p90_loss=('loss',lambda x:x.quantile(.9)))
    st.subheader('Service and inventory trade-off')
    view=table.reset_index().rename(columns={'policy':'Policy','mean_loss':'Mean loss','mean_stockout':'Stockout rate',
        'fill_rate':'Fill rate','inventory_ratio':'Stock / demand','windows_over_limit':'Above limit','share_over_limit':'Share above','p90_loss':'P90 loss'})
    for col in ('Stockout rate','Fill rate','Share above'):
        view[col]=view[col].map('{:.1%}'.format)
    st.dataframe(view.round(4),hide_index=True,width='stretch')
    st.caption(f'Over limit means more than {limit:.0%} of periods had unmet demand. The share uses {runs} historical windows. They may be correlated. Treat these as descriptive results, not future probabilities.')
    field=st.radio('Compare by',['loss','stockout_rate','normalized_inventory','fill_rate'],horizontal=True)
    chart=alt.Chart(s).mark_bar().encode(x=alt.X('run:O',title='Window · oldest to newest'),
        xOffset='policy:N',y=alt.Y(field+':Q',title=field.replace('_',' ').title()),
        color=alt.Color('policy:N',legend=alt.Legend(orient='bottom',title=None,columns=1,labelLimit=400)),
        tooltip=['policy','start','end',alt.Tooltip(field+':Q',format='.4f')])
    st.altair_chart(chart.properties(height=240),width='stretch')
    csv(s,'risk_by_window','Export window scores')
    a,b=st.columns(2)
    run=a.selectbox('Test window',list(range(1,runs+1)))
    title=b.selectbox('Inspect policy',s.policy.unique())
    trace_plot(paths[paths.run==run],title)
    csv(paths,'policy_paths','Export all simulated paths')


def causes(p):
    st.title('Root causes')
    heading(p)
    f,r=p['data'],p['rules']
    st.write('Choose a window to explain. Opening inventory and receipts from earlier decisions stay fixed. Orders placed inside the window and deviations from planned delivery are separate Shapley factors.')
    v=p['version']
    a,b=st.columns(2)
    labels=f.label.tolist()
    first=a.selectbox('First period',labels,index=max(0,len(f)-28),key=f'first{v}')
    last=b.selectbox('Last period',labels,index=len(f)-1,key=f'last{v}')
    start,end=labels.index(first),labels.index(last)
    if start>end:
        st.error('The end must follow or equal the start.')
        return
    part=f.iloc[start:end+1]
    a,b,c=st.columns(3)
    a.metric('Opening units',f'{part.opening.iat[0]:g}')
    b.metric('Decisions',int(part.review.sum()))
    c.metric('Lead deviations',int((part.actual_lead!=part.planned_lead).sum()))
    if not part.review.sum():
        st.info('No eligible order opportunities here. Include earlier orders or mark zero-quantity decisions with review=1.')
        return
    if (part.order_qty>r.cap).any() or (part.order_qty%r.pack!=0).any():
        st.warning('Some actual quantities violate the future limits. They are preserved in the observed history. The search applies current limits to adjustable reference orders.')
    with st.expander('Reference search and sampling'):
        k=st.selectbox('Reference policies',[1,3],help='1 uses the best simulated candidate. 3 favors nearby policies from the best eight.')
        budget=st.slider('Random proposals',100,2000,400,100)
        pairs=st.slider('Permutation pairs above 10 factors',10,600,150,10)
    out=result('cause_result',(v,start,end,k,budget,pairs),st.button('Explain the gap',type='primary'),
               lambda:attribute(f,start,end,r,budget,pairs,k))
    if out is None:
        return
    attr,audit,trace,orders=out
    a,b,c=st.columns(3)
    for col,name,key in zip((a,b,c),['Observed loss','Reference loss','Loss reduction'],['observed','reference','gap']):
        col.metric(name,f'{audit[key]:.4f}')
    st.caption(f"Fixed receipts from earlier orders total {audit['fixed_receipts']:g} units. The reference uses realized demand in hindsight and planned lead times. Random search cannot certify optimality.")
    if audit['gap']<0:
        st.warning('The chosen benchmark performed worse than the observed history.')
    if len(attr):
        attr=attr.copy()
        attr['event']=attr.decision_period+' · '+attr.type
        grouped=attr.groupby('type').contribution.sum()
        st.markdown(f"**Order quantities** {grouped.get('Order',0):+.4f}　 **Delivery timing** {grouped.get('Delay',0):+.4f}")
        top=attr.iloc[attr.contribution.abs().argsort()[::-1][:24]]
        chart=alt.Chart(top).mark_bar().encode(x=alt.X('contribution:Q',title='Contribution to loss reduction'),
            y=alt.Y('event:N',sort='-x',title=None,axis=alt.Axis(labelOverlap=False)),color=alt.Color('type:N',scale=alt.Scale(domain=['Order','Delay'],range=[TEAL,ORANGE])),
            tooltip=['event','observed_order','reference_order_weighted','actual_lead','planned_lead','contribution','se'])
        st.altair_chart(chart.properties(height=max(140,len(top)*26)),width='stretch')
        st.caption('Up to 24 largest absolute effects. Positive values mean a correction reduced modeled loss on average. These are model-based contributions. Earlier commitments can also explain shortages.')
        st.dataframe(attr,hide_index=True,width='stretch')
        csv(attr,'root_causes','Export all contributions')
    else:
        st.info('No order or delivery changes separate these scenarios.')
    st.caption(f"{'Exact allocation' if audit['exact'] else 'Paired permutation estimates'} · {audit['n_players']} factors · residual {audit['residual']:+.2e}")
    st.line_chart(trace.set_index('label'),height=235)
    st.dataframe(orders,hide_index=True,width='stretch')
    csv(orders,'reference_orders','Export reference quantities')


def learn(p):
    st.title('Learn an order policy')
    heading(p)
    f,r=p['data'],p['rules']
    st.write('Train a reinforcement learning policy on historical demand scenarios, then compare it with a forecasting rule on the same later periods. Both policies start with the same inventory and expected receipts.')
    w=st.number_input('Recent sales periods for learning',1,365,14,key='learning_lags')
    tr,te=minimum(r,w)
    st.caption(f'With these settings the app requires {tr} training periods and {te} test periods. This is a screening rule. Adequacy still depends on the number of review cycles and the range of demand conditions.')
    if len(f)<tr+te or f.demand.sum()<=0:
        st.warning(f'Training unavailable. Provide at least {tr+te} periods including positive demand. You have {len(f)} periods.')
        return
    holdout=st.number_input('Final periods reserved for testing',te,len(f)-tr,min(len(f)-tr,max(te,len(f)//5)),key=f"testlen{p['version']}_{te}_{tr}")
    start=len(f)-holdout
    st.write(f"Training through **{f.label.iat[start-1]}** · Testing **{f.label.iat[start]} – {f.label.iat[-1]}**")
    if f.demand.iloc[:start].sum()==0 or f.demand.iloc[start:].sum()==0:
        st.error('Both training and test samples need positive total demand for a useful comparison.')
        return
    st.markdown('**Forecast rule for comparison**')
    base=configure('baseline')
    if base.context+2>start:
        st.warning('Shorten the forecast context to leave at least two training targets.')
        return
    st.caption('The learned policy reviews every period and chooses among capped integer quantities. It can underperform the forecast rule. Keep a separate future sample if you tune settings from these results.')
    def work():
        bar=st.progress(0.)
        try:
            return evaluate_agent(f,r,w,holdout,base,bar.progress)
        finally:
            bar.empty()
    sig=(p['version'],w,holdout,base)
    out=result('rl_result',sig,st.button('Train and evaluate',type='primary'),work)
    if out is None:
        return
    agent,curve,res,paths=out
    st.subheader('Held-out performance')
    view=res.rename(columns={'policy':'Policy','loss':'Loss','stockout_rate':'Stockout rate',
        'fill_rate':'Fill rate','normalized_inventory':'Stock / demand','avg_inventory':'Mean stock','lost_units':'Lost units'})
    for col in ('Stockout rate','Fill rate'):
        view[col]=view[col].map('{:.1%}'.format)
    st.dataframe(view.round(4),hide_index=True,width='stretch')
    delta=res.loss.iat[0]-res.loss.iat[1]
    delta_oos=res.stockout_rate.iat[0]-res.stockout_rate.iat[1]
    msg=f'Learned minus forecast rule  ·  loss {delta:+.4f}  ·  stockout frequency {100*delta_oos:+.1f} percentage points.'
    if delta>=0:
        st.warning(msg+' The learned policy did not beat the forecast rule here.')
    elif delta_oos>0:
        st.warning(msg+' The learned policy lowered loss while increasing stockout frequency.')
    else:
        st.info(msg+' Performance on other periods may differ.')
    with st.expander('Training curve and test paths'):
        st.caption('Average simulated cost per period in each training batch. This is a training diagnostic.')
        st.line_chart(curve.set_index('update'),height=150)
        trace_plot(paths,st.selectbox('View a policy',res.policy.tolist()))
        csv(paths,'holdout_paths','Export holdout paths')
        csv(res,'holdout_scores','Export holdout scores')
    st.subheader('Next review')
    st.write('Assume you are placing an order now, after demand. Enter the stock still on hand, recent fulfilled sales and previously committed deliveries. Exclude units already on hand from incoming quantities.')
    key=hashlib.sha256(repr(sig).encode()).hexdigest()[:12]
    stock=st.number_input('Current on-hand units',min_value=0.,value=float(f.ending_inventory.iat[-1]),key='onhand'+key)
    h=coverage(r)
    pipe=np.zeros(h)
    for offset,qty in open_orders(f,len(f)):
        if offset<=h:
            pipe[offset-1]+=qty
    a,b=st.columns(2)
    with a:
        st.markdown('**Recent sales · oldest first**')
        recent=st.data_editor(pd.DataFrame({'period':f.label.tail(w).to_numpy(),'sales':f.sales.tail(w).to_numpy()}),
            disabled=['period'],hide_index=True,key='recent'+key,width='stretch',height=230)
    with b:
        st.markdown('**Expected receipts · 1 means next period**')
        incoming=st.data_editor(pd.DataFrame({'periods_ahead':np.arange(1,h+1),'units':pipe}),
            disabled=['periods_ahead'],hide_index=True,key='inbound'+key,width='stretch',height=230)
    try:
        q,choices=agent.decision(stock,recent.sales.to_numpy(float),incoming.units.to_numpy(float))
    except (ValueError,TypeError) as exc:
        st.error(str(exc))
        return
    a,b,c=st.columns(3)
    a.metric('Learned order · units',f'{q:,}')
    b.metric('Order limit',r.cap)
    c.metric('Arrival',f'+{r.lead} periods')
    if len(choices)==1:
        st.info('Current stock and scheduled receipts already cover every target in the learned policy. The only candidate quantity is zero.')
    st.caption(f'This suggestion assumes a review every period. Pending orders use their planned dates, with overdue receipts assumed due next period. Confirm the schedule above.')
    if stock>f.ending_inventory.iloc[:start].max() or recent.sales.max()>f.sales.iloc[:start].max():
        st.warning('At least one input exceeds its historical training maximum. The suggestion is extrapolative.')
    with st.expander('Candidate quantities and policy weights'):
        st.caption('The policy picks the largest action probability. These probabilities describe the trained decision rule and do not measure confidence in its performance.')
        st.dataframe(choices,hide_index=True,width='stretch')
    export=choices.assign(selected=choices.quantity==q,current_stock=stock,lead=r.lead,interval=r.interval,
                          stockout_weight=r.weight,pack_size=r.pack,cap=r.cap,
                          recent_sales=' '.join(map(str,recent.sales)),receipts=' '.join(map(str,incoming.units)))
    csv(export,'order_scenario','Export decision and inputs')


def methods(p):
    st.title('Methods for the shared history')
    st.markdown(r"""
### One clock and one objective

Rows represent consecutive periods for the same product and location. Opening inventory plus receipts less sales must equal closing stock. A decision at the end of $t$ arrives before demand at $t+L$. For a one-period lead the delivery arrives at the next opening. Demand that exceeds availability is lost. A zero ending balance alone does not establish a shortage.

The shared loss is lower when performance improves. $S$ is ending stock, $U$ is unserved demand, and $D$ is total demand per period.

$$J=w\,\mathrm{mean}(\mathbf{1}_{U>10^{-9}})+(1-w)\frac{\overline S}{\max(\overline D,10^{-8})}.$$

The inventory term measures periods of demand held. It can exceed one. The fill rate uses fulfilled units divided by total demand, with a value of one for a zero-demand window. Where a demand estimate is missing, the app adds the chosen number of units to sales wherever closing stock is zero. This sensitivity scenario cannot identify lost sales. Replaying sales alone implies zero historical unmet demand on a balanced ledger. Verify demand before relying on a recommendation.

### Policy risk

The latest complete test windows end at the last observation. For each window the forecast model fits the preceding demand history using lagged examples, then uses the most recent fulfilled sales to forecast recursively. The first decision occurs just before the first test period, then every $I$ periods. Every policy starts with the recorded previous closing stock. Pending orders use their plans at the window boundary. Overdue receipts are assumed due at the next opening. New orders use the shared fixed lead. This tests demand variation under stipulated supply conditions. It does not simulate random future delays.

For a review at $t$, let $H=L+I-1$. Considering only previously scheduled receipts $R$, the forecast rule is

$$q_t=\mathrm{packclip}\left(\sum_{h=1}^{L-1}\hat D_{t+h}+(1+\alpha)\sum_{h=L}^H\hat D_{t+h}-S_t-\sum_{h=1}^H R_{t+h}\right).$$

Quantities round up to whole units, bounded by zero and the order limit. This net stock projection can compensate for predicted shortages even when lost sales cannot be recovered. Compare mean loss, service, inventory, the 90th percentile and the fraction of windows exceeding the chosen stockout limit. Windows share training data and may be serially dependent. These historical frequencies are descriptive.

### Root causes

The selected range is inclusive. Carry in recorded opening stock and freeze receipts from earlier commitments. To study a late shipment ordered before the range, extend the start to include its decision. The app replays observed orders at actual leads and checks the stock path. It searches quantity-constrained alternatives only at recorded review opportunities, scoring them under planned delivery and realized demand. Orders with planned arrivals after the window keep their original quantities. One search seed uses demand on the scheduled arrival date. Other seeds use observed quantities, low and high coverage, and zero. Random perturbations around observed and coverage quantities use a standard deviation of at least one unit, otherwise mean demand.

The default reference minimizes loss among searched alternatives. The three-reference option takes up to three nearest policies by normalized Euclidean distance from the best eight and weights them by inverse distance with a $10^{-6}$ offset. Each quantity change and lead deviation is a separate player. Its improvement is the average fall in loss when corrected across correction orders and reference weights. The app evaluates all subsets through ten players and samples permutations and their reversals above ten. The contribution sum reconciles with the observed loss less the weighted mean reference loss. This hindsight explanation depends on the reference and the demand assumptions.

### Learning and evaluating an order policy

The training environment replays contiguous demand segments from the training prefix. It assumes demand is exogenous. It can simulate unobserved orders because the inventory accounting is specified. Logged orders supply the starting commitments. This is simulator-based policy learning. Historical actions are never used as optimal labels.

The learned rule reviews every period ($I=1$). The stochastic policy is a linear softmax over coverage multipliers 0, 0.60, 0.80, 0.95, 1, 1.10, 1.25, 1.50 and 1.85. At each review the demand rate blends the last $W$ fulfilled sales (65%) and training mean demand (35%). Each multiplier times rate times $H$ gives an inventory target. Subtract current stock and scheduled receipts over $H$, round and cap as above, then remove duplicate quantities. The policy features include recent sales level, trend, variation, share of zeros, on-hand stock, pending units and their timing. Features use the training demand scale. Evaluation and the calculator take the highest-probability action.

The REINFORCE update uses 64 batches, each with 32 sampled starts and two independent action paths per start. Episodes span $12I+L$ periods. The reward is negative weighted stockout and inventory cost. The inventory denominator is fixed at **training mean demand** so future demand is unavailable to the policy. Evaluation uses each test window's mean demand. The other path at the same start serves as a baseline for the undiscounted return from review $t$ to episode end.

$$\Delta\theta\ \propto\ \sum_t (G_t-G'_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t).$$

Adam updates the coefficients. The seed is 42. The learned policy stays frozen during the final chronological test and when editing current conditions. A new scenario assumes the current period is a review. Inspect the benchmark and service trade-off. Neither optimality nor future gains are guaranteed.

### Data sufficiency

For sales context $W$ the default screen requires at least $\max(120,W+30I+2L)$ training periods and $\max(30,10I,2H)$ later periods for testing, both with positive total demand. These are product design heuristics. Repeated episodes reuse the same history and do not add independent observations. Include relevant seasonal cycles, high-demand periods and delay conditions in your review. If you tune using the holdout, reserve a fresh future period before relying on the result.

### Reproducing Version 5

The sidebar retains the standalone tools and their own settings. The original simulator counts intervening periods, so set its lead to the shared lead minus one. Its first order follows the first test demand, and it restarts without pending orders. The new shared workflow reviews before that first demand and carries in commitments. The standalone methodology covers the older pages.
""")


def show():
    init()
    p=st.session_state.project
    st.sidebar.title('Inventory lab')
    st.sidebar.caption('VERSION 6   /   SINGLE PRODUCT')
    section=st.sidebar.radio('Shared workspace',PAGES+['Version 5 tools'],key='section')
    # Keep widgets owned by inactive sections alive through Streamlit's cleanup.
    for key in list(st.session_state):
        risk_control = key.startswith(('p0_','p1_','p2_','p3_','p4_','nruns')) or key in ('count','horizon')
        rl_control = key.startswith(('baseline_','testlen','onhand')) or key=='learning_lags'
        cause_control = key.startswith(('first','last'))
        if ((risk_control and section!=PAGES[1]) or (rl_control and section!=PAGES[3])
                or (cause_control and section!=PAGES[2])):
            st.session_state[key]=st.session_state[key]
    if section=='Version 5 tools':
        return False
    r=p['rules']
    st.sidebar.divider()
    st.sidebar.markdown('**Active objective**')
    st.sidebar.progress(r.weight)
    st.sidebar.caption(f'{r.weight:.0%} stockouts · {1-r.weight:.0%} inventory')
    st.sidebar.caption(f'Lead {r.lead} · Cap {r.cap} units')
    st.sidebar.caption(f'{len(p["data"])} periods · {p["mode"]}')
    if section!='History & objective':
        st.sidebar.button('Edit history or objective',on_click=switch,args=(PAGES[0],))
    dict(zip(PAGES,[home,risks,causes,learn,methods]))[section](p)
    return True
