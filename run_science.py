"""python run_science.py INPUT_DIRECTORY [workers]"""
import os,subprocess,sys,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
def run(*args):
    subprocess.run([sys.executable,*args],check=True)
if __name__=='__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1')
    d=Path(sys.argv[1]).resolve()
    for name,target in [('LINEARattributesFinalApr2013.dat.gz','a4f71e2b3f7d3a86f5ecc60852c95e8f783e2e58a57a40b4e9ad6474d4612f47'),
        ('allLINEARfinal_dat.tar.gz','732c7d861c9b24f11b679f744e80f92940c2e654e9307b0a09ba55a7d7823304')]:
        assert hashlib.sha256((d/name).read_bytes()).hexdigest()==target,'Use the same LINEAR input files'
    run('-m','unittest','upsilon.test.test_research_validation')
    run('extract.py',str(d),sys.argv[2] if len(sys.argv)>2 else '4')
    run('calibrate.py',str(d))
    if (d/'classification_comparison.csv').exists(): run('audit.py',str(d))
    run('baseline.py',str(d))
    run('metrics.py')
    run('extension.py')
    run('diagnose.py')
    run('figures.py')
    run('validate.py')
    run('followup.py')
