"""Evaluate all targets, including flagged sources and out-of-scope predictions."""
from baseline import *
from scipy.stats import binomtest
from sklearn.metrics import precision_recall_fscore_support
PRIMARY=['RRab','RRc','EB','DSCT']
TYPES=['RRab','RRc','EA','EW','DSCT']
def cat(r):
    return np.select([abs(r/k-1)<.01 for k in (1,.5,2)],['correct','half','double'],'other')
def annotate(p):
    p['true_class']=p.type.replace({'EA':'EB','EW':'EB'})
    p['pred_class']=p.predicted_label.replace({'RRL_ab':'RRab','RRL_c':'RRc','EB_EC':'EB','EB_ED':'EB','EB_ESD':'EB'})
    p['correct_class']=p.true_class==p.pred_class
    p['ratio']=p.final_period/p.catalog_period
    p['raw_group']=cat(p.raw_ls_period/p.catalog_period)
    p['period_group']=cat(p.ratio)
    p['period_correct']=p.period_group=='correct'
    p['false_double']=(p.raw_group=='correct') & (p.doubled==1)
    p['recovered']=(p.raw_group=='half') & p.period_correct
    p['alias_candidate']=False
    for h in (1,2):
        for a in (-2,-1,1,2):
            p['alias_candidate'] |= (abs(1/p.final_period-abs(h/p.catalog_period+a*1.0027379))<.003)&(p.period_group=='other')
    return p
def period_table(method,g):
    for t in TYPES+['EB','pulsators','all']:
        h=g if t=='all' else g[g.true_class!='EB'] if t=='pulsators' else g[g.true_class==t] if t=='EB' else g[g.type==t]
        row=dict(method=method,type=t,n=len(h))
        for catname in ['correct','half','double','other']:
            row[catname]=int((h.period_group==catname).sum())
            row[catname+'_rate']=row[catname]/len(h)
        for k in ['doubled','false_double','recovered','alias_candidate']:
            row[k]=int(h[k].sum())
            row[k+'_rate_all']=h[k].mean()
        row['raw_half']=int((h.raw_group=='half').sum())
        row['raw_correct']=int((h.raw_group=='correct').sum())
        row['recovery_rate']=row['recovered']/row['raw_half'] if row['raw_half'] else np.nan
        row['false_double_rate']=row['false_double']/row['raw_correct'] if row['raw_correct'] else np.nan
        assert sum(row[k] for k in ['correct','half','double','other'])==len(h)
        yield row

def levels(g):
    yield 'primary',g.true_class,g.pred_class,PRIMARY
    yield 'super',g.true_class.replace({'RRab':'RRL','RRc':'RRL'}),g.pred_class.replace(
        {'RRab':'RRL','RRc':'RRL','RRL_d':'RRL','RRL_e':'RRL'}),['RRL','EB','DSCT']
    yield 'proxy5',g.type,g.predicted_label.replace({'RRL_ab':'RRab','RRL_c':'RRc','EB_EC':'EW','EB_ED':'EA','EB_ESD':'EA'}),TYPES

def scores(method,g,mc,mat):
    eb=g.true_class=='EB'
    ds=g.type=='DSCT'
    a=(g.pred_class[eb]=='DSCT').sum()
    b=(g.pred_class[ds]=='EB').sum()
    common=dict(method=method,n=len(g),EB_to_DSCT=a,EB_to_DSCT_rate=a/eb.sum(),DSCT_to_EB=b,DSCT_to_EB_rate=b/ds.sum(),flagged=g.flag.sum(),period_accuracy=g.period_correct.mean())
    for lvl,true,pred,labs in list(levels(g))+[('raw',g.type,g.predicted_label,TYPES)]:
        cm=pd.crosstab(true,pred)
        for l in labs:
            for c in sorted(set(cm.columns)|(set(labs) if lvl!='raw' else set())):
                v=cm.at[l,c] if c in cm else 0
                mat.append(dict(method=method,level=lvl,true=l,predicted=c,count=v,row_percent=100*v/cm.loc[l].sum()))
        if lvl=='raw': continue
        pr,re,f1,n=precision_recall_fscore_support(true,pred,labels=labs,zero_division=0)
        totals=dict(**common,level=lvl,accuracy=(true==pred).mean(),balanced_accuracy=re.mean(),macro_F1=f1.mean(),weighted_F1=np.average(f1,weights=n))
        for i,k in enumerate(labs):
            mc.append(dict(**totals,label=k,support=n[i],precision=pr[i],recall=re[i],F1=f1[i]))
        if lvl=='primary':
            log(method,'N correct period/class',g.period_correct.sum(),g.correct_class.sum(),'acc macro-F1',round(totals['accuracy'],5),round(f1.mean(),5),'EB->DSCT / reverse',a,b)

def stats(g):
    # Binary indicators for resampling with identical star weights across methods.
    a=g.true_class.to_numpy()
    b=g.pred_class.to_numpy()
    return np.column_stack([g.period_correct,g.correct_class,(a=='EB')&(b=='DSCT'),(a=='DSCT')&(b=='EB'),
        g.false_double&(a!='EB'),*((a==k)&(b==k) for k in PRIMARY),*(b==k for k in PRIMARY)]).astype(float)
def summarize(z,n,raw_ok):
    tp=z[:,5:9]
    f=2*tp/(n+z[:,9:13])
    return np.column_stack([z[:,:5]/[n.sum(),n.sum(),n[2],n[3],raw_ok],
        (tp/n).mean(1),f.mean(1),f@n/n.sum(),tp[:,3]/n[3],f[:,3]])
def intervals(p):
    groups={m:g.sort_values('star_id') for m,g in p.groupby('method',sort=False)}
    orig=groups['original']
    arr={m:stats(g) for m,g in groups.items()}
    for g in groups.values(): assert np.array_equal(g.star_id,orig.star_id)
    rng=np.random.default_rng(SEED)
    strata=[np.where(orig.type==t)[0] for t in TYPES]
    n=np.array([(orig.true_class==t).sum() for t in PRIMARY])
    raw_ok=((orig.raw_group=='correct')&(orig.true_class!='EB')).values
    data=np.hstack([*arr.values(),raw_ok[:,None]])
    est=[data.sum(axis=0,keepdims=True)]
    for _ in range(40):
        weights=np.zeros((100,len(orig)))
        for ids in strata:
            weights[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=100)
        est.append(weights@data)
    est=np.vstack(est)
    out=[]
    base=None
    for m,z in zip(groups,np.split(est[:,:-1],len(groups),axis=1)):
        values=summarize(z,n,est[0,-1])
        values[:,4]=z[:,4]/est[:,-1]
        if base is None: base=values
        for j,k in enumerate(['period_accuracy','accuracy','EB_to_DSCT_rate','DSCT_to_EB_rate','false_double_pulsators','balanced_accuracy','macro_F1','weighted_F1','DSCT_recall','DSCT_F1']):
            v=values[:,j]
            delta=v-base[:,j]
            lo,hi=np.quantile(v[1:],[.025,.975])
            dl,dh=np.quantile(delta[1:],[.025,.975])
            row=dict(method=m,metric=k,value=v[0],lo95=lo,hi95=hi,delta=delta[0],delta_lo95=dl,delta_hi95=dh)
            if j<4:
                change=arr[m][:,j]-arr['original'][:,j]
                plus=int((change>0).sum())
                minus=int((change<0).sum())
                row.update(added=plus,removed=minus,p_exact=binomtest(plus,plus+minus).pvalue if plus+minus else 1.)
            out.append(row)
    pd.DataFrame(out).to_csv(R/'paired_intervals.csv',index=False)
def evaluate(p):
    p=annotate(p)
    assert p.groupby('method').size().eq(5204).all() and not p.duplicated(['star_id','method']).any()
    p.to_csv(R/'predictions.csv',index=False)
    p[~p.correct_class].to_csv(R/'misclassified_stars.csv',index=False)
    pt,mc,cm=[],[],[]
    for m,g in p.groupby('method',sort=False):
        pt.extend(period_table(m,g))
        scores(m,g,mc,cm)
    pd.DataFrame(pt).to_csv(R/'period_metrics.csv',index=False)
    pd.DataFrame(mc).to_csv(R/'classification_metrics.csv',index=False)
    pd.DataFrame(cm).to_csv(R/'confusion_matrices.csv',index=False)
    intervals(p)
if __name__=='__main__': evaluate(read(W/'base.csv'))
