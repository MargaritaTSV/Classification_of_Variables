"""Repository decision rule, outer test folds defined on unique star IDs."""
from extract import *
import pickle, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression

SEED=20261215
def splits(d):
    assert d.star_id.is_unique
    for fold,(dev,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(d,d.type),1):
        train,val=train_test_split(dev,test_size=.25,stratify=d.type.iloc[dev],random_state=SEED+fold)
        assert len(set(train)|set(val)|set(test))==len(d)
        yield fold,train,val,test

def simulate(d,lc):
    rows=[]
    for j,r in enumerate(d.itertuples()):
        t,m,e=lc[r.star_id]
        for half in range(1+int(r.type in ('EA','EW'))):
            z=pdbl.decision_features(t,m,r.catalog_period/(1+half),err=e)
            rows.append([j,half]+[z[k] for k in pdbl._TUNED_FEATURES])
    return pd.DataFrame(rows,columns=['idx','half',*pdbl._TUNED_FEATURES])

def fit(d,s):
    records=[]
    roles=[]
    for f,tr,va,te in splits(d):
        x=s[list(pdbl._TUNED_FEATURES)].values
        train=s.idx.isin(tr).values
        valid=s.idx.isin(va).values & ~d.type.iloc[s.idx].isin(['EA','EW']).values
        mu=x[train].mean(axis=0)
        sd=x[train].std(axis=0)
        sd[sd==0]=1
        clf=LogisticRegression(class_weight='balanced',max_iter=5000,C=1.,random_state=SEED+f)
        clf.fit((x[train]-mu)/sd,s.half[train])
        neg=clf.decision_function((x[valid]-mu)/sd)
        cut=np.sort(neg)[::-1][int(.02*len(neg))]
        w=clf.coef_[0]/sd
        b=clf.intercept_[0]-w@mu-cut
        records.append(dict(fold=f,threshold=cut,intercept=b,validation_n=len(neg),
            validation_fp=int((neg>cut).sum()),**dict(zip(pdbl._TUNED_FEATURES,w))))
        log('fold',f,'train val test',len(tr),len(va),len(te),'threshold',cut,'FP',int((neg>cut).sum()),len(neg))
        for part,ii in zip(('train','validation','test'),(tr,va,te)):
            roles.append(d.iloc[ii][['star_id','type']].assign(fold=f,role=part))
    pd.concat(roles).to_csv(R/'split_ids.csv',index=False)
    pd.DataFrame(records).to_csv(R/'coefficients.csv',index=False)

if __name__=='__main__':
    lc=pickle.load(open(W/'lc.pkl','rb'))
    cat={}
    for l in gzip.open(Path(sys.argv[1])/'LINEARattributesFinalApr2013.dat.gz','rt'):
        if not l.startswith('#'):
            a=l.split()
            if a[13] in lc: cat[a[13]]=(T[int(a[12])],10.**float(a[6]))
    d=pd.DataFrame([[i,*cat[i]] for i in sorted(cat)],columns=['star_id','type','catalog_period'])
    assert len(d)==5204
    path=W/'scenarios.csv'
    if not path.exists(): simulate(d,lc).to_csv(path,index=False)
    s=pd.read_csv(path,float_precision='round_trip')
    assert len(s)==7355 and s.idx.nunique()==5204
    fit(d,s)
