from forest import Forest,eros,model
from extract import *
from calibrate import splits,SEED
import pandas as pd
from upsilon import IsPeriodAlias

def read(name): return pd.read_csv(name,dtype={'star_id':str},float_precision='round_trip')
def features(d,k): return d[[k+'_'+v for v in get_feature_set()]].values
def classify(d,rf):
    x=np.vstack([features(d,k) for k in 'OPD'])
    prob=rf.predict_proba(x)
    assert np.allclose(prob.sum(axis=1),1)
    log('direct / sklearn equal leaf indices',len(prob)*100)
    for k,p in zip('OPD',np.split(prob,3)):
        d[k+'_label']=rf.classes_[np.argmax(p,axis=1)]
        d[k+'_prob']=p.max(axis=1)
        d[k+'_eb']=p[:,np.char.startswith(rf.classes_.astype(str),'EB_')].sum(axis=1)
        d[k+'_dsct']=p[:,rf.classes_=='DSCT'].ravel()
        d[k+'_flag']=((d.period_SNR<20)|d[k+'_period'].map(IsPeriodAlias)).astype(int)
    return d

def variant(d,method,double,keep_original=False):
    key=np.where(double,'D','O' if keep_original else 'P')
    out=d[['star_id','type','catalog_period','n_points','raw_ls_period','period_SNR','fold']].copy()
    out['method']=method
    out['doubled']=np.asarray(double,dtype=int)
    out['final_period']=d.raw_ls_period*(1+out.doubled)
    out['rf_input']=key
    for target,src in zip(['predicted_label','probability','flag'],['label','prob','flag']):
        out[target]=np.where(double,d['D_'+src],d[('O' if keep_original else 'P')+'_'+src])
    return out

def audit(d,p,src):
    ref=read(W/'audit.csv').merge(d,on='star_id',validate='1:1')
    assert len(ref)==201 and (ref.raw_ls_period==ref.numpy_ls).all()
    assert np.allclose(ref.period_SNR,ref.numpy_snr,rtol=1.e-10,atol=1.e-10)
    log('NumPy full FFT matched',len(ref),'max SNR diff',abs(ref.period_SNR-ref.numpy_snr).max())
    ref[['star_id','numpy_ls','raw_ls_period','numpy_snr','period_SNR']].to_csv(R/'fft_check.csv',index=False)
    ref=read(src)
    ref['method']=ref['mode'].replace({'original':'UPSILoN','raw_Pfold':'Folding at P','bic':'BIC only','shipped_tuned':'Linear-fixed'})
    comp=ref.merge(p,on=['star_id','method'],suffixes=('_ref',''),validate='1:1')
    assert len(comp)==804
    for v in ['raw_ls_period','final_period','predicted_label','flag','probability']:
        a,b=comp[v],comp[v+'_ref']
        comp['agree_'+v]=(a==b) if v=='predicted_label' else np.isclose(a,b,rtol=0,atol=1e-10)
    log('CSV agreements',len(comp),comp.filter(regex='^agree').sum().to_dict())
    comp.to_csv(R/'reference_check.csv',index=False)

def run_baseline(d,folder):
    assert d.star_id.is_unique and len(d)==5204
    rf=Forest()
    (R/'eros.json').write_text(json.dumps(eros(rf)))
    classify(d,rf)
    coef=read(R/'coefficients.csv')
    d['fold']=0
    d['cv_score']=np.nan
    roles=read(R/'split_ids.csv')
    for f,tr,va,te in splits(d):
        assert set(d.star_id.iloc[te])==set(roles.query("fold==@f and role=='test'").star_id)
        c=coef.iloc[f-1]
        d.loc[te,'fold']=f
        d.loc[te,'cv_score']=c.intercept+d.loc[te,list(pdbl._TUNED_FEATURES)].values@c[list(pdbl._TUNED_FEATURES)].values
    assert np.isfinite(d.cv_score).all()
    p=pd.concat([variant(d,'UPSILoN',np.zeros(len(d),bool),True),
        variant(d,'Folding at P',np.zeros(len(d),bool)),variant(d,'BIC only',d.delta_bic>0),
        variant(d,'Linear-fixed',d.shipped_score>0),variant(d,'Linear-CV',d.cv_score>0)],ignore_index=True)
    source=Path(folder)/'classification_comparison.csv'
    if source.exists(): audit(d,p,source)
    else: log('No optional comparison CSV, skipped external check')
    d.to_csv(R/'features.csv.gz',index=False)
    p.to_csv(W/'base.csv',index=False)
if __name__=='__main__':
    rows=[json.loads(f.read_text()) for f in sorted(W.glob('[0-9]*.json'),key=lambda f:f.stem)]
    run_baseline(pd.DataFrame(rows),sys.argv[1])
