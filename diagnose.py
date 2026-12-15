from metrics import *
from extension import design
import pickle
def contrast(d,p):
    g=p[p.method=='original'].reset_index(drop=True)
    mask=(g.true_class=='EB')&(g.raw_group=='half')
    rows=[]
    for method,a in p.groupby('method',sort=False):
        a=a.reset_index(drop=True)
        for t,sel in [('all',g.type.notna()),('n80',g.n_points>=80),('short',g.n_points<80),('half_EB',mask),('EB_DSCT',(g.true_class=='EB')&(g.pred_class=='DSCT')),('pulsators',g.true_class!='EB')]:
            rows.append(dict(method=method,subset=t,n=sel.sum(),period_correct=a.period_correct[sel].sum(),correct=a.correct_class[sel].sum(),
                EB_DSCT=((g.true_class=='EB')&(a.pred_class=='DSCT')&sel).sum(),changed_labels=(a.predicted_label[sel]!=g.predicted_label[sel]).sum(),
                gains=(sel&~g.correct_class&a.correct_class).sum(),losses=(sel&g.correct_class&~a.correct_class).sum()))
    pd.DataFrame(rows).to_csv(R/'sensitivity.csv',index=False)
    # Force each representation on the same true half-period EBs. Diagnostic only.
    x=features(d,'O')[mask]
    z=features(d,'D')[mask]
    names=get_feature_set()
    i=names.index('period')
    only=x.copy()
    only[:,i]=z[:,i]
    shape=z.copy()
    shape[:,i]=x[:,i]
    rf=Forest()
    labs=rf.classes_[rf.predict_proba(np.vstack([x,only,shape,z])).argmax(axis=1)]
    a=d.loc[mask,['star_id','type']].copy()
    a[['original','period_only','fourier_only','both']]=np.array(np.split(labs,4)).T
    assert (a.both==d.D_label[mask]).all()
    a.to_csv(R/'rf_ablation.csv',index=False)
    q=d.loc[mask].groupby('type')[[k+'_'+v for k in 'OD' for v in ['amplitude','r21','r31','phi21','phi31']]].quantile([.25,.5,.75])
    q.to_csv(R/'fourier_quantiles.csv')
    w=p[p.method=='weighted_CV'].reset_index(drop=True)
    pd.crosstab(g.pred_class[g.true_class=='EB'],w.pred_class[g.true_class=='EB']).to_csv(R/'eb_transitions.csv')
def comparators(d):
    # Candidate selection only. No global PDM period search.
    data=pickle.load(open(W/'lc.pkl','rb'))
    out=[]
    for r in d.itertuples():
        t,m,e=data[r.star_id]
        def score(p):
            u=(t%p)/p
            a=design(u,3)
            resid=m-a@np.linalg.lstsq(a,m,rcond=None)[0]
            idx=np.minimum((u*20).astype(int),19)
            counts=np.bincount(idx,minlength=20)
            means=np.bincount(idx,weights=m,minlength=20)/np.maximum(counts,1)
            return (resid@resid,np.sum((m-means[idx])**2)/(len(t)-np.count_nonzero(counts))/m.var(ddof=1))
        v=np.array([score(r.raw_ls_period),score(r.raw_ls_period*2)])
        out.append([r.star_id,r.type,*v.ravel()])
    a=pd.DataFrame(out,columns=['star_id','type','rss3_p','theta_p','rss3_d','theta_d'])
    for k,b in [('mh3',a.rss3_d<a.rss3_p),('pdm20',a.theta_d<a.theta_p)]:
        a[k+'_double']=b
        a[k+'_correct']=abs((1+b.astype(int))*d.raw_ls_period/d.catalog_period-1)<.01
        log(k,'correct',a[k+'_correct'].sum(),'pulsator actions',sum(b&~d.type.isin(['EA','EW'])))
    a.to_csv(R/'candidate_checks.csv',index=False)
if __name__=='__main__':
    d=read(R/'diagnostics.csv.gz')
    contrast(d,read(R/'predictions.csv'))
    comparators(d)
