"""Evaluate the original 0.24.1 forest on finite features without refitting."""
from extract import *
from extract import _features_for_period
import pickle
from sklearn.tree import _tree
from upsilon.datasets.base import load_EROS_lc
from upsilon.utils.utils import sigma_clipping
from upsilon import predict

model=Path('upsilon/datasets/models/rf.model.sub.github.gz')
class Record:
    def __init__(self,*args): self.args=args
class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name) in [('sklearn.ensemble._forest','RandomForestClassifier'),
          ('sklearn.tree._classes','DecisionTreeClassifier'),('sklearn.tree._tree','Tree')]:
            return Record
        if module+' '+name in {'numpy dtype','numpy ndarray','numpy.core.multiarray scalar',
           'numpy.core.multiarray _reconstruct','_codecs encode'}:
            return super().find_class(module,name)
        raise ValueError((module,name))

class Forest:
    def __init__(self):
        assert sha(model)=='6891ee951719b88c6afaf72a7ee2156679afce7f9b43c61e8a726f6a456259f0'
        with gzip.open(model) as f: rf=Reader(f,encoding='latin1').load()
        self.trees=[e.tree_ for e in rf.estimators_]
        self.classes_=rf.classes_
        assert len(self.trees)==100 and rf.n_features_in_==16
        log('forest',rf._sklearn_version,len(self.trees),self.classes_.tolist())
    def predict_proba(self,x):
        x=np.ascontiguousarray(x,dtype=np.float32)
        assert np.isfinite(x).all()
        votes=np.zeros((len(x),len(self.classes_)))
        for t in self.trees:
            # Traverse archived splits directly. Cross-check every leaf using the Cython tree.
            n=t.nodes
            ix=np.zeros(len(x),dtype=np.intp)
            for _ in range(t.max_depth+1):
                a=np.flatnonzero(n['left_child'][ix]!=-1)
                if not len(a): break
                j=ix[a]
                left=x[a,n['feature'][j]]<=n['threshold'][j]
                ix[a]=np.where(left,n['left_child'][j],n['right_child'][j])
            nodes=np.zeros(len(n),dtype=_tree.NODE_DTYPE)
            for key in n.dtype.names: nodes[key]=n[key]
            modern=_tree.Tree(*t.args)
            modern.__setstate__(dict(nodes=nodes,values=t.values,node_count=t.node_count,max_depth=t.max_depth))
            assert np.array_equal(ix,modern.apply(x))
            counts=t.values[ix,0,:]
            votes+=counts/counts.sum(axis=1,keepdims=True)
        return votes/len(self.trees)

def eros(rf):
    t,m,e=load_EROS_lc()
    ok=m<99.999
    ex=ExtractFeatures(*sigma_clipping(t[ok],m[ok],e[ok]),n_threads=1)
    ex.run()
    p=ex.ls_raw_period
    lab,prob,flag=predict(rf,_features_for_period(ex,p,2*p))
    log('EROS original',p,lab,prob,flag)
    assert lab=='CEPH_1O' and abs(prob-.96)<.025
    return dict(period=p,label=str(lab),probability=prob,flag=flag)
if __name__=='__main__': eros(Forest())
