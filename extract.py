"""Run from the root of the archive. One checkpoint per LS target."""
import os
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[v]='1'
import sys, tarfile, gzip, hashlib, json, time, collections, traceback
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.fft import rfft
from upsilon.test.evaluate_doubling import load_lightcurve
from upsilon.extract_features import period_LS_pyfftw as ls
from upsilon import ExtractFeatures, get_feature_set
from upsilon.extract_features import period_doubling as pdbl
from upsilon.test.compare_classification import _features_for_period
R=Path('results')
W=Path('cache')
T={1:'RRab',2:'RRc',4:'EA',5:'EW',6:'DSCT'}
def log(*args):
    msg=datetime.now().astimezone().isoformat(timespec='seconds')+' '+' '.join(map(str,args))
    print(msg,flush=True)
    with (R/'execution.log').open('a',encoding='utf8') as f: print(msg,file=f)
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(d):
    cat=d/'LINEARattributesFinalApr2013.dat.gz'
    arc=d/'allLINEARfinal_dat.tar.gz'
    catalog={}
    for line in gzip.open(cat,'rt'):
        if line.startswith('#'): continue
        a=line.split()
        assert len(a)==14 and a[13] not in catalog
        catalog[a[13]]=(T[int(a[12])],10.**float(a[6]),int(a[11]))
    assert all(0<p<np.inf for t,p,n in catalog.values())
    data={}
    seen=set()
    with tarfile.open(arc,'r|gz') as tar:
        for m in tar:
            if not m.isfile(): continue
            oid=Path(m.name).stem
            assert oid not in seen
            seen.add(oid)
            if oid not in catalog: continue
            raw=tar.extractfile(m).read()
            lc=load_lightcurve(raw)
            if lc is None or len(lc[0])<17 or not np.isfinite(lc).all():
                log("rejected",oid, None if lc is None else len(lc[0]))
                continue
            data[oid]=lc
    stats=dict(n_catalog=len(catalog),n_files=len(seen),matched=len(data),unmatched_files=len(seen-set(catalog)),
        catalog_counts=collections.Counter(t for t,p,n in catalog.values()),
        missing=collections.Counter(catalog[i][0] for i in set(catalog)-seen),
        matched_counts=collections.Counter(catalog[i][0] for i in data),
        nobs_mismatch=sum(len(lc[0])!=catalog[i][2] for i,lc in data.items()),
        input_sha256={f.name:sha(f) for f in [cat,arc]})
    log(stats)
    (R/'inputs.json').write_text(json.dumps(stats,indent=2))
    (R/'missing.csv').write_text('star_id,type,catalog_period\n'+''.join(f'{i},{catalog[i][0]},{catalog[i][1]}\n' for i in sorted(set(catalog)-seen)))
    return catalog,data

# fasper only uses first nout+1 modes of an inverse transform of real data.
# Replace redundant complex FFT by conjugate rfft (same normalization).
class FourierPrefix:
    # fasper normalizes BOTH FFTs using len(wk1), including after transforming wk1.
    # Keep logical FFT length when multiplying the retained frequency prefix.
    def __init__(self,x):
        self.full_length=len(x)
        self.data=rfft(x,norm='forward')[:len(x)//16+2].conj()
    def __len__(self):
        return self.full_length
    def __mul__(self,scale):
        assert scale==self.full_length
        self.data *= scale
        return self
    def __getitem__(self,key):
        assert key.stop<=len(self.data)
        return self.data[key]
def fast():
    ls.is_pyfftw=False
    ls.zeros=lambda n,dtype: np.zeros(n,float)
    ls.ifft=FourierPrefix
def one(args):
    oid,(kind,truth,n),lc=args
    try:
        path=W/(oid+'.json')
        if path.exists(): return None
        e=ExtractFeatures(*lc,n_threads=1)
        e.run()
        p=float(e.ls_raw_period)
        z=pdbl.decision_features(*lc[:2],p,err=e.err)
        row=dict(star_id=oid,type=kind,catalog_period=truth,raw_ls_period=p,n_points=e.n_points,
            period_SNR=e.period_SNR,shipped_score=e.period_double_score,**{k:z[k] for k in pdbl._TUNED_FEATURES})
        assert (e.period_double_score>0)==e.period_doubled
        for key,a,b in [('O',p,2*p),('P',p,p),('D',2*p,2*p)]:
            f=_features_for_period(e,a,b)
            row.update({key+'_'+k:f[k] for k in get_feature_set()})
            if key==('D' if e.period_doubled else 'P'):
                assert np.allclose([f[k] for k in get_feature_set()],[getattr(e,k) for k in get_feature_set()])
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(row,allow_nan=False))
        tmp.replace(path)
    except Exception: return oid,traceback.format_exc()
if __name__=='__main__':
    from multiprocessing import Pool
    import pickle
    R.mkdir(exist_ok=True)
    W.mkdir(exist_ok=True)
    log(sys.version,sys.argv,sha(__file__))
    catalog,data=load(Path(sys.argv[1]))
    with (W/'lc.pkl').open('wb') as f: pickle.dump(data,f)
    jobs=[(i,catalog[i],data[i]) for i in sorted(data) if not (W/(i+'.json')).exists()]
    log('pending',len(jobs))
    if jobs:
        with Pool(int(sys.argv[2]),initializer=fast) as pool:
            for j,err in enumerate(pool.imap_unordered(one,jobs),1):
                if err: log(err)
                if j%100==0 or j in (1,10,30,len(jobs)): log('processed',j)
    assert all((W/(i+'.json')).exists() for i in data)
    log('all checkpoints complete')


