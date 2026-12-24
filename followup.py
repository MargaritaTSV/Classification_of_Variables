"""Follow-up checks added after the documented run. Needs results/ and cache/ of run_science.py.

1. posthoc_baseline.csv: double the LS period of every star that the original forest calls a binary.
2. dsct_veto.csv: keep original classes, drop DSCT candidates that the boosting rule doubles (exploratory).
3. snr_sensitivity.csv: Linear-CV refitted with log(SNR_odd), because a few SNR_odd values are extreme.
"""
from metrics import *
from sklearn.linear_model import LogisticRegression

def period_row(d,method,double):
    eb=d.type.isin(['EA','EW'])
    raw=cat(d.raw_ls_period/d.catalog_period)
    good=cat(d.raw_ls_period*(1+double.astype(int))/d.catalog_period)=='correct'
    return dict(method=method,n=len(d),doubled=int(double.sum()),correct=int(good.sum()),period_accuracy=good.mean(),
        halved_EB=int((eb&(raw=='half')).sum()),recovered_EB=int((eb&(raw=='half')&good).sum()),
        correct_pulsators=int((~eb&(raw=='correct')).sum()),false_double_pulsators=int((~eb&(raw=='correct')&double).sum()),
        false_double_EB=int((eb&(raw=='correct')&double).sum()))

def posthoc(d):
    rows=[period_row(d,'UPSILoN',pd.Series(False,index=d.index)),
        period_row(d,'Post-hoc doubling',d.O_label.str.startswith('EB_')),
        period_row(d,'Linear-CV',d.cv_score>0),period_row(d,'Boost-full',d.double.astype(bool))]
    pd.DataFrame(rows).to_csv(R/'posthoc_baseline.csv',index=False)
    for r in rows: log('posthoc',r['method'],'correct',r['correct'],'recovered',r['recovered_EB'],'pulsators spoiled',r['false_double_pulsators'])

def dsct_row(d,method,selected):
    tp=int((selected&(d.type=='DSCT')).sum())
    n=int(selected.sum())
    total=int((d.type=='DSCT').sum())
    return dict(method=method,candidates=n,true_DSCT=tp,EB=int((selected&d.type.isin(['EA','EW'])).sum()),
        RRL=int((selected&d.type.isin(['RRab','RRc'])).sum()),precision=tp/n,recall=tp/total,F1=2*tp/(n+total))

def veto(d):
    double=d.double.astype(bool)
    o=d.O_label=='DSCT'
    full=pd.Series(np.where(double,d.D_label,d.P_label),index=d.index)=='DSCT'
    a=pd.DataFrame([dsct_row(d,'UPSILoN',o),dsct_row(d,'Boost-full',full),dsct_row(d,'DSCT filter',o&~double)])
    a.to_csv(R/'dsct_veto.csv',index=False)
    log('DSCT veto',a.iloc[-1].to_dict())

def snr(d):
    names=list(pdbl._TUNED_FEATURES)
    s=pd.read_csv(W/'scenarios.csv',float_precision='round_trip')
    rows=[]
    for name,f in [('Linear-CV',lambda v:v),('Linear-CV with log SNR_odd',np.log)]:
        x=s[names].assign(snr_odd=f(s.snr_odd)).values
        t=d[names].assign(snr_odd=f(d.snr_odd)).values
        score=np.full(len(d),np.nan)
        for fold,tr,va,te in splits(d):
            # Same fitting and threshold procedure as calibrate.fit.
            train=s.idx.isin(tr).values
            valid=s.idx.isin(va).values & ~d.type.iloc[s.idx].isin(['EA','EW']).values
            mu,sd=x[train].mean(axis=0),x[train].std(axis=0)
            clf=LogisticRegression(class_weight='balanced',max_iter=5000,C=1.,random_state=SEED+fold).fit((x[train]-mu)/sd,s.half[train])
            neg=np.sort(clf.decision_function((x[valid]-mu)/sd))[::-1]
            score[te]=clf.decision_function((t[te]-mu)/sd)-neg[int(.02*len(neg))]
        double=pd.Series(score>0,index=d.index)
        pred=pd.Series(np.where(double,d.D_label,d.P_label),index=d.index)
        rows.append(dict(**period_row(d,name,double),EB_to_DSCT=int(((pred=='DSCT')&d.type.isin(['EA','EW'])).sum())))
    pd.DataFrame(rows).to_csv(R/'snr_sensitivity.csv',index=False)
    log('SNR_odd median',d.snr_odd.median(),'max',d.snr_odd.max(),'correct periods',[r['correct'] for r in rows])

if __name__=='__main__':
    d=read(R/'diagnostics.csv.gz')
    assert len(d)==5204 and d.star_id.is_unique
    posthoc(d)
    veto(d)
    snr(d)
