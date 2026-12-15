from metrics import *
from sklearn.metrics import f1_score
from PIL import Image
import importlib.metadata as meta
def validate():
    p=read(R/'predictions.csv')
    metrics=read(R/'classification_metrics.csv')
    cm=read(R/'confusion_matrices.csv')
    pt=read(R/'period_metrics.csv')
    s=read(R/'split_ids.csv')
    assert s.groupby(['fold','star_id']).size().eq(1).all()
    assert s[s.role=='test'].groupby('star_id').size().eq(1).all()
    assert len(s)==5*5204
    idx=s[s.role=='test'].set_index('star_id').fold.sort_index()
    for m,g in p.groupby('method'):
        assert g.set_index('star_id').fold.sort_index().equals(idx)
        assert np.isfinite(g.final_period).all() and (g.final_period>0).all()
        assert g.probability.between(0,1).all()
        assert g.flag.isin([0,1]).all()
        for lvl,t,b,labs in levels(g):
            a=metrics[(metrics.method==m)&(metrics.level==lvl)].iloc[0]
            assert np.isclose(a.macro_F1,f1_score(t,b,labels=labs,average='macro'))
            assert np.isclose(a.accuracy,(t==b).mean())
        assert cm[cm.method==m].groupby('level')['count'].sum().eq(5204).all()
        t=pt[(pt.method==m)&(pt.type=='all')].iloc[0]
        assert t.correct==sum(abs(g.final_period/g.catalog_period-1)<.01)
    assert len(read(R/'misclassified_stars.csv'))==(p.true_class!=p.pred_class).sum()
    files=list((R/'figures').glob('*.png'))
    assert len(files)>=6
    for f in files:
        with Image.open(f) as im: assert abs(im.info['dpi'][0]-300)<1
        assert f.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    log('validated',len(p),'rows',p.method.nunique(),'methods',len(files),'figures',sha(R/'predictions.csv'))
if __name__=='__main__': validate()

def config():
    import platform
    cfg=dict(archive_commit='621318df316e038a4ee13c4426f4416c6f01588d',
        archive_tree='4f4214268b2b950796cc4209657e87435eb342f5',
        baseline_commit='91772deaeb128ec813666b0dcddca2db6bcca810',
        branch='scientific-experiments',python=platform.python_version(),platform=platform.platform(),
        packages={n:meta.version(n) for n in [line.split('==')[0] for line in Path('requirements-science.txt').read_text().splitlines() if line.strip()]},
        seed=SEED,outer='StratifiedKFold(5,shuffle=True), unique IDs, string sort',inner='stratified 25% of outer development sample, seed + fold (1-5)',
        baseline_rule='standardized LogisticRegression, C=1, balanced, 9 features, catalog P and EB P/2, FP cap 0.02 on validation pulsators at P',
        baseline_coefficients=read(R/'coefficients.csv').to_dict('records'),shipped=pdbl._TUNED_COEF,
        forest_sha256=sha(model),original_sklearn='0.24.1',forest_features=get_feature_set(),
        inputs=json.loads((R/'inputs.json').read_text()),eros=json.loads((R/'eros.json').read_text()),
        LS=dict(oversampling=3,min_period_days=.03,min_hifac=100,MACC=4,backend='scipy rfft conjugate with original normalization'),
        fourier_orders=[3,4,8],relative_tolerance=.01,bootstrap=4000,ci=.95,
        code_sha256={f.name:sha(f) for f in sorted(Path('.').glob('*.py')) if f.name!='setup.py'})
    if (R/'extension.json').exists(): cfg['extension']=json.loads((R/'extension.json').read_text())
    (R/'experiment_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
if __name__=='__main__': config()

