"""Cross-check accelerated LS against full NumPy and supplied comparisons."""
from extract import *
import pickle, pandas as pd
def standard(arg):
    i,lc=arg
    e=ExtractFeatures(*lc,n_threads=1)
    e.run()
    return (i,e.ls_raw_period,e.period_SNR)
if __name__=='__main__':
    from multiprocessing import Pool
    src=Path(sys.argv[1])/'classification_comparison.csv'
    sample=pd.read_csv(src,dtype={'star_id':str})
    ids=sample.star_id.unique()
    lc=pickle.load(open(W/'lc.pkl','rb'))
    log('reference full FFT sample',len(ids),sha(src))
    with Pool(2) as pool:
        out=pool.map(standard,[(i,lc[i]) for i in ids])
    pd.DataFrame(out,columns=['star_id','numpy_ls','numpy_snr']).to_csv(W/'audit.csv',index=False)
    log('full FFT sample finished')
