"""Portable competition-only pipeline; no network access."""
import argparse
import csv
import hashlib
import json
import pickle
import platform
import time
import warnings
from pathlib import Path
import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from regression import Preprocess, Scratch, read_data

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path, x): Path(path).write_text(json.dumps(x, indent=2, allow_nan=False))
def metrics(y,p):
    r=y-p
    return dict(MAE=float(np.abs(r).mean()), RMSE=float(np.sqrt(np.mean(r*r))), R2=float(1-r@r/np.sum((y-y.mean())**2)))

def plot(path,x,y,title,xlabel,ylabel,line=False,reference=None):
    from html import escape
    x,y=np.asarray(x),np.asarray(y)
    lo,hi=float(x.min()),float(x.max()); low,high=float(y.min()),float(y.max())
    if reference=='identity': lo=low=min(lo,low); hi=high=max(hi,high)
    if reference=='zero': low=min(low,0); high=max(high,0)
    if hi==lo: hi=lo+1
    if high==low: high=low+1
    sx=lambda v: 70+480*(v-lo)/(hi-lo)
    sy=lambda v: 330-270*(v-low)/(high-low)
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="620" height="410" viewBox="0 0 620 410">',f'<title>{escape(title)}</title><desc>All validation rows; no smoothing. See validation_predictions.csv for source data.</desc><rect width="620" height="410" fill="white"/>',f'<g font-family="sans-serif" font-size="12" fill="#111"><text x="70" y="25">{escape(title)}</text><path d="M70 50V330H560" fill="none" stroke="#111"/>']
    for k in range(6):
        a=lo+(hi-lo)*k/5; b=low+(high-low)*k/5
        s += [f'<text x="{sx(a):.2f}" y="350" text-anchor="middle">{a:.4g}</text>',f'<text x="60" y="{sy(b):.2f}" text-anchor="end">{b:.4g}</text>']
    if reference:
        a,b=(lo,hi) if reference=='identity' else (0,0)
        s.append(f'<line x1="{sx(lo)}" x2="{sx(hi)}" y1="{sy(a)}" y2="{sy(b)}" stroke="#333" stroke-dasharray="5 3"/>')
    if line:
        pts=' '.join(f'{sx(a):.2f},{sy(b):.2f}' for a,b in zip(x,y))
        s.append(f'<polyline points="{pts}" fill="none" stroke="#005a87" stroke-width="2"/>')
    else:
        s.extend(f'<circle cx="{sx(a):.2f}" cy="{sy(b):.2f}" r="1.6" fill="#005a87" opacity="0.5"/>' for a,b in zip(x,y))
    s += [f'<text x="310" y="390" text-anchor="middle">{escape(xlabel)}</text><text transform="translate(15 200) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text></g></svg>']
    Path(path).write_text(''.join(s))

def run(data, out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    train=read_data(data,'train.csv'); test=read_data(data,'test.csv'); sample=read_data(data,'sample_submission.csv')
    assert len(train)==12883 and len(test)==len(sample)==5522
    assert [r['id'] for r in test]==[r['id'] for r in sample]
    y=np.array([float(r['target']) for r in train])
    order=np.random.default_rng(3070).permutation(len(train)); nv=int(np.ceil(.2*len(train)))
    va,tr=order[:nv],order[nv:]
    dump(out/'split.json',dict(seed=3070,train=tr.tolist(),validation=va.tolist()))
    prep=Preprocess().fit([train[i] for i in tr]); X=prep.transform([train[i] for i in tr]); V=prep.transform([train[i] for i in va])
    prep.save(out/'validation_preprocessing.json')
    records=[]; fitted={}; predictions={}; grid=[]
    for kind in ['ols','l2','l1']:
        options=[0.] if kind=='ols' else [.001,.01,.1]
        candidates=[]
        for lam in options:
            start=time.perf_counter(); model=Scratch(kind,lam).fit(X,y[tr]); elapsed=time.perf_counter()-start
            pred=model.predict(V); met=metrics(y[va],pred)
            grid.append(dict(model='scratch_'+kind,lam=lam,**met))
            candidates.append((met['RMSE'],lam,model,elapsed,pred,met))
        _,lam,m,elapsed,pred,met=min(candidates,key=lambda x:x[0])
        for label,model in [('scratch',m),('sklearn',None)]:
            name=label+'_'+kind
            caught=[]
            if label=='sklearn':
                model=LinearRegression(n_jobs=1) if kind=='ols' else Ridge(alpha=len(tr)*lam,solver='cholesky') if kind=='l2' else Lasso(alpha=lam,tol=1e-9,max_iter=100000,selection='cyclic')
                start=time.perf_counter()
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter('always'); model.fit(X,y[tr])
                elapsed=time.perf_counter()-start; caught=[str(w.message) for w in ws]
                pred=model.predict(V); met=metrics(y[va],pred)
            path=out/(name+('.json' if label=='scratch' else '.pkl'))
            if label=='scratch': model.save(path); loaded=Scratch.load(path)
            else:
                path.write_bytes(pickle.dumps(model)); loaded=pickle.loads(path.read_bytes())
            assert np.array_equal(pred,loaded.predict(V))
            row=dict(model=name,lam=lam,**met,fit_seconds=elapsed,warnings=caught,save_load_exact=True)
            if label=='scratch':
                row.update(iterations=model.iterations,converged=model.converged,stationarity=model.stationarity,algorithm='batch GD' if kind!='l1' else 'proximal batch GD (not basic subgradient)')
                dump(out/(name+'_history.json'),model.history)
                h=np.array(model.history); plot(out/(name+'_loss.svg'),h[:,0],h[:,1],name+' objective','Batch iteration','Penalized objective',line=True)
            records.append(row); fitted[name]=model; predictions[name]=pred
            plot(out/(name+'_actual.svg'),y[va],pred,name+' validation n='+str(nv),'Actual rating','Predicted rating',reference='identity')
            plot(out/(name+'_residual.svg'),pred,y[va]-pred,name+' residuals','Predicted rating','Actual - predicted',reference='zero')
            print(name, json.dumps(row),flush=True)
    chosen=min(records,key=lambda r:(r['RMSE'],r['model']))
    dump(out/'metrics.json',dict(seed=3070,train_rows=len(tr),validation_rows=nv,features=len(prep.features),grid=grid,comparisons=records,selected=chosen['model'],selected_lambda=chosen['lam'],selection='minimum holdout RMSE across six models; no test labels',penalty_mapping='Ridge alpha=n*lambda; Lasso alpha=lambda',gaps={kind:float(np.max(np.abs(predictions['scratch_'+kind]-predictions['sklearn_'+kind]))) for kind in ['ols','l2','l1']}))
    with (out/'validation_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['train_row','actual']+list(predictions))
        for j,i in enumerate(va): w.writerow([int(i),y[i]]+[predictions[k][j] for k in predictions])
    del fitted, predictions, X,V
    learning=[]
    for fraction in [.25,.5,1.]:
        subset=tr[:max(2,int(len(tr)*fraction))]
        lp=Preprocess().fit([train[i] for i in subset])
        LX=lp.transform([train[i] for i in subset]); LV=lp.transform([train[i] for i in va])
        lm=LinearRegression(n_jobs=1).fit(LX,y[subset])
        learning.append(dict(rows=len(subset),train_RMSE=metrics(y[subset],lm.predict(LX))['RMSE'],validation_RMSE=metrics(y[va],lm.predict(LV))['RMSE']))
        del LX,LV,lm
    dump(out/'learning_curve.json',learning)
    plot(out/'learning_curve.svg',[r['rows'] for r in learning],[r['validation_RMSE'] for r in learning],'OLS learning curve (fixed validation)','Training subset rows','Validation RMSE',line=True)
    finalprep=Preprocess().fit(train); A=finalprep.transform(train); T=finalprep.transform(test)
    label,kind=chosen['model'].split('_'); lam=chosen['lam']
    final=Scratch(kind,lam) if label=='scratch' else LinearRegression(n_jobs=1) if kind=='ols' else Ridge(alpha=len(train)*lam,solver='cholesky') if kind=='l2' else Lasso(alpha=lam,tol=1e-9,max_iter=100000)
    final.fit(A,y); pred=final.predict(T)
    assert np.isfinite(pred).all()
    finalprep.save(out/'preprocessing.json')
    if label=='scratch': final.save(out/'final_model.json'); reloaded=Scratch.load(out/'final_model.json')
    else:
        (out/'final_model.pkl').write_bytes(pickle.dumps(final)); reloaded=pickle.loads((out/'final_model.pkl').read_bytes())
    assert np.array_equal(pred,reloaded.predict(Preprocess.load(out/'preprocessing.json').transform(test)))
    with (out/'submission.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['id','target']); w.writerows((r['id'],format(float(p),'.17g')) for r,p in zip(sample,pred))
    check=list(csv.DictReader((out/'submission.csv').open()))
    assert len(check)==5522 and [r['id'] for r in check]==[r['id'] for r in sample]
    dump(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,threads=1))
    dump(out/'provenance.json',dict(data_sha256=digest(data),submission_sha256=digest(out/'submission.csv'),final_save_load_exact=True,rows=len(check),header=['id','target']))
    print('Selected:',chosen['model'],'submission SHA256',digest(out/'submission.csv'),flush=True)
    return json.loads((out/'metrics.json').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',default='output'); a=p.parse_args(); run(a.data,a.out)
