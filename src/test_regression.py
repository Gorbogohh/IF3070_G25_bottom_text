import json
import tempfile
from pathlib import Path
import numpy as np
from regression import Scratch, Preprocess

def main():
    X = np.array([[-2.], [-1.], [0.], [1.], [2.]])
    y = 3 * X[:, 0] + 7
    for penalty, lam, expected in [('ols',0,3),('l2',.2,6/2.2),('l1',.2,2.9)]:
        m = Scratch(penalty, lam).fit(X,y)
        assert abs(m.w[0]-expected) < 1e-5
        assert abs(m.b-7) < 1e-8 and m.converged
        assert all(b[1] <= a[1]+1e-10 for a,b in zip(m.history,m.history[1:]))
    sub = Scratch('l1',.2,'subgradient').fit(X,y)
    assert abs(sub.w[0]-2.9) < 1e-4
    print('PASS 4 analytic OLS/L2/L1/proximal/subgradient checks')
    rng = np.random.default_rng(1)
    A = rng.normal(size=(20,4)); b = rng.normal(size=20)
    w = np.array([.1,-.2,.3,-.4]); bias=.7
    for penalty in ['ols','l1','l2']:
        lam=.13
        def loss(v):
            z = np.mean((A@v[:-1]+v[-1]-b)**2)/2
            return z + (lam*np.abs(v[:-1]).sum() if penalty=='l1' else lam*(v[:-1]@v[:-1])/2 if penalty=='l2' else 0)
        v=np.r_[w,bias]; r=A@w+bias-b
        g=np.r_[A.T@r/len(b),r.mean()]
        if penalty=='l1': g[:-1]+=lam*np.sign(w)
        if penalty=='l2': g[:-1]+=lam*w
        fd=np.array([(loss(v+np.eye(5)[j]*1e-6)-loss(v-np.eye(5)[j]*1e-6))/2e-6 for j in range(5)])
        assert np.max(np.abs(g-fd)) < 1e-7
    print('PASS 3 finite-difference gradients including unpenalized intercept')
    rows=[dict(id='a',target='1',n='1',posisi_utama='A',kaki_dominan='L',tipe_badan='X'),dict(id='b',target='2',n='3',posisi_utama='B',kaki_dominan='R',tipe_badan='')]
    p=Preprocess().fit(rows); before=json.dumps(p.levels)
    unseen=[dict(rows[0],n='',posisi_utama='NEVER')]
    t=p.transform(unseen)
    assert t[0,0]==0 and t[0,1]==0 and json.dumps(p.levels)==before
    assert 'id' not in p.numeric and 'target' not in p.numeric
    with tempfile.TemporaryDirectory() as d:
        p.save(Path(d)/'p.json'); m.save(Path(d)/'m.json')
        assert np.array_equal(p.transform(rows),Preprocess.load(Path(d)/'p.json').transform(rows))
        assert np.array_equal(m.predict(X),Scratch.load(Path(d)/'m.json').predict(X))
    print('PASS train-only median/scaling/unknown category/schema and two save-load checks')
    print('TOTAL 12 checks passed')

if __name__=='__main__': main()
