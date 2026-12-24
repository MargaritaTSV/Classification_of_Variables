"""Exploratory extension specified after the five baseline runs."""
from metrics import *
from sklearn.ensemble import HistGradientBoostingClassifier
import pickle
def design(u,k):
    arg=2*np.pi*u[:,None]*np.arange(1,k+1)
    return np.column_stack((np.ones(len(u)),np.sin(arg),np.cos(arg)))
def weighted(t,m,e,p):
    x=t-t.min()
    w=1/e
    y=(m-np.average(m,weights=w*w))*w
    def solve(u,k):
        X=design(u,k)*w[:,None]
        b=np.linalg.lstsq(X,y,rcond=None)[0]
        return np.sum((X@b-y)**2),b
    scan=np.arange(-4,5)/12/x.max()+1/p
    vals=[solve(x*f,4) for f in scan]
    j=np.argmin([v[0] for v in vals])
    rss,b=vals[j]
    rss2,b2=solve(x*scan[j]/2,8)
    a=np.hypot(b[1:5],b[5:])
    aa=np.hypot(b2[1:9],b2[9:])
    angle=np.arctan2(b[5:],b[1:5])
    diff=angle[1]-2*angle[0]
    # Predicted magnitude at the deepest phase of the common P template
    # and at the corresponding phase one P later in the 2P fit.
    grid=np.arange(128)/128
    u=grid[np.argmax(design(grid,4)@b)]
    depth=abs(np.diff(design(np.array([u/2,u/2+.5]),8)@b2)[0])
    def bic(r,s): return len(t)*np.log(max(r,1e-12)/max(s,1e-12))-8*np.log(len(t))
    return dict(refined=1/scan[j],w_bic=bic(rss,rss2),w0_bic=bic(vals[4][0],solve(x/p/2,8)[0]),
        w_odd=np.linalg.norm(aa[::2])/(np.linalg.norm(aa)+1e-12),w_depth=depth,
        w_r21=a[1]/max(a[0],1e-12),w_r31=a[2]/max(a[0],1e-12),w_sin=np.sin(diff),w_cos=np.cos(diff),
        w_quality=1-rss/(y@y),w_gain=1-rss/vals[4][0])
def extension(d):
    lc=pickle.load(open(W/'lc.pkl','rb'))
    path=W/'weighted.csv'
    if not path.exists():
        a=[dict(star_id=r.star_id,**weighted(*lc[r.star_id],r.raw_ls_period)) for r in d.itertuples()]
        pd.DataFrame(a).to_csv(path,index=False)
    d=d.merge(read(path),on='star_id',validate='1:1')
    cols=['raw_ls_period','period_SNR','n_points',*pdbl._TUNED_FEATURES,*[v for v in d if v.startswith('w_')]]
    X=d[cols].values
    y=cat(d.raw_ls_period/d.catalog_period)=='half'
    params=dict(max_iter=100,max_leaf_nodes=12,learning_rate=.07,l2_regularization=2.,early_stopping=False,random_state=SEED)
    thresholds=[]
    d['score']=np.nan
    d['cut']=np.nan
    for fold,tr,va,te in splits(d):
        assert (d.fold.iloc[te]==fold).all()
        clf=HistGradientBoostingClassifier(**params).fit(X[tr],y[tr])
        v=clf.predict_proba(X[va])[:,1]
        cut=.5
        for t in ['RRab','RRc','DSCT']:
            z=np.sort(v[d.type.iloc[va].values==t])[::-1]
            cut=max(cut,z[int(.01*len(z))])
        thresholds.append(float(cut))
        d.loc[te,'score']=clf.predict_proba(X[te])[:,1]
        d.loc[te,'cut']=cut
    assert np.isfinite(d.score).all()
    log('extension validation thresholds',thresholds)
    (R/'extension.json').write_text(json.dumps(dict(columns=cols,thresholds=thresholds,params=params,
      rule='score > max(0.5, per pulsator type validation threshold at 1% actions)',frequency_offsets='j/(12*baseline), j=-4..4',weights='1/err^2',
      gate='Original unless doubled, original label DSCT, and D label starts with EB_'),indent=2))
    double=d.score>d.cut
    direct=variant(d,'Boost-full',double)
    preserve=variant(d,'Boost-hybrid',double,True)
    switch=double & (d.O_label=='DSCT') & d.D_label.str.startswith('EB_')
    gate=variant(d,'Boost-gated',switch,True)
    gate['doubled']=double.astype(int)
    gate['final_period']=direct.final_period
    # The flag in this branch refers to the period actually input to the RF.
    d['switch']=switch
    d['double']=double
    d.to_csv(R/'diagnostics.csv.gz',index=False)
    ab=[]
    for name,q in [('LS',d.raw_ls_period),('LS refined',d.refined),('BIC only',d.raw_ls_period*(1+(d.delta_bic>0).astype(int))),
         ('Weighted BIC',d.raw_ls_period*(1+(d.w0_bic>0).astype(int))),
         ('Weighted BIC refined',d.refined*(1+(d.w_bic>0).astype(int))),
         ('Boost-full',direct.final_period),('Boost-full refined',d.refined*(1+double.astype(int)))]:
        for t in TYPES+['all']:
            mask=d.type==t if t!='all' else d.type.notna()
            rel=abs(q[mask]/d.catalog_period[mask]-1)
            ab.append(dict(method=name,type=t,n=len(rel),correct=(rel<.01).sum(),fine_1e4=(rel<1e-4).sum(),median_relative_error=np.median(rel)))
    pd.DataFrame(ab).to_csv(R/'period_ablation.csv',index=False)
    return pd.concat([read(W/'base.csv'),direct,preserve,gate],ignore_index=True)
if __name__=='__main__': evaluate(extension(read(R/'features.csv.gz')))
