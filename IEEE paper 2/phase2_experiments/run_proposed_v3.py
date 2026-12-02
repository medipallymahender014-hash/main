"""Proposed-only improvement run (existing-model results are kept unchanged from real_uci_benchmark.json).
Changes applied to the proposed model only (disclosed as a protocol difference):
  - all training windows (stride 1 instead of 3)
  - lookback L=36 steps (3 h); the label/test sample set is IDENTICAL to the benchmark
    (same target indices; the extra 24 steps of history are prepended by position)
  - up to 40 epochs, cosine LR schedule, early-stop patience 5 on validation
Variant chosen by mean validation score across ALL proposed variants (old + v3); test never used."""
import sys,json,time
sys.path.insert(0,'.')
import numpy as np,torch,torch.nn as nn
from scipy import stats
import phase2_experiments.run_real_uci_benchmark as B
OUT='phase3_results/proposed_v3.json';L=36;SEEDS=B.SEEDS;SMOKE='--smoke' in sys.argv

def windows(task,lo,hi,step):
    al=task=='T2';W=B.W;TS=B.TS;i=np.arange(lo+W,hi);s=i-W+1 if al else i-W
    ok=(TS[i]-TS[s])==np.timedelta64(5*(W-1 if al else W),'m');i,s=i[ok][::step],s[ok][::step]
    s=s-(L-W);keep=s>=0;i,s=i[keep],s[keep]
    if SMOKE:i,s=i[:3000],s[:3000]
    X=B.F[s[:,None]+np.arange(L)]
    y=B.D.y1.values[i] if task=='T1' else B.D.y2.values[i] if task=='T2' else (B.F[i,0]-B.GM)/B.GS
    return X,y.astype('float32')

def fit(task,mode,seed,tr,va,te):
    torch.manual_seed(seed);np.random.seed(seed)
    m=B.Prop(mode,L).to(B.DEV);npar=sum(p.numel() for p in m.parameters());E=1 if SMOKE else 40
    o=torch.optim.Adam(m.parameters(),1e-3);sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,E)
    Lf=nn.MSELoss() if task=='T3' else nn.BCEWithLogitsLoss()
    X=torch.tensor(tr[0]).to(B.DEV);y=torch.tensor(tr[1]).to(B.DEV);best=-1e9;bad=0
    for ep in range(E):
        m.train()
        for k in torch.randperm(len(X),device=B.DEV).split(512):
            o.zero_grad();Lf(m(X[k]),y[k]).backward();o.step()
        sch.step();v=B.vscore(task,va[1],B.pred(m,va[0]))
        if v>best:best=v;bad=0;st={k:t.detach().clone() for k,t in m.state_dict().items()}
        else:
            bad+=1
            if bad>=5:break
    m.load_state_dict(st);ov,ot=B.pred(m,va[0]),B.pred(m,te[0])
    if task!='T3':ov,ot=B.sg(ov),B.sg(ot)
    return dict(val=B.vscore(task,va[1],ov),params=npar,epochs=ep+1,**B.metrics(task,va[1],ov,te[1],ot))

def main():
    R={} if SMOKE else (json.load(open(OUT)) if __import__('os').path.exists(OUT) else {})
    for task in ('T1','T2','T3'):
        tr,va,te=windows(task,0,B.cut[0],1),windows(task,B.cut[0],B.cut[1],1),windows(task,B.cut[1],B.N,1)
        ref=B.windows(task,B.cut[1],B.N,1)[1]
        assert SMOKE or (len(ref)==len(te[1]) and np.allclose(ref,te[1])),'test set mismatch'
        print(task,'train',len(tr[1]),'test',len(te[1]),flush=True)
        for s in SEEDS[:1] if SMOKE else SEEDS:
            for mode in ('raw','pde','full'):
                r=R.setdefault(task,{}).setdefault(f'proposed_v3_{mode}',{})
                if str(s) in r:continue
                t=time.time();r[str(s)]=fit(task,mode,s,tr,va,te)
                if not SMOKE:json.dump(R,open(OUT,'w'),indent=1)
                print(task,s,mode,f'{time.time()-t:.0f}s',r[str(s)]['epochs'],flush=True)
    if SMOKE:return
    old=json.load(open(B.OUT))
    for task in R:
        A={**old[task],**R[task]};key='RMSE' if task=='T3' else 'pr';sg=-1 if task=='T3' else 1
        vm=lambda n:np.mean([x['val'] for x in A[n].values()])
        pk=max([n for n in A if n.startswith('proposed') and n!='proposed_noJ'],key=vm)
        print(f'\n== {task} val-selected proposed: {pk}; p = Welch vs it on {key}')
        for n in sorted(A,key=lambda n:-sg*np.mean([x[key] for x in A[n].values()])):
            v=[x[key] for x in A[n].values()]
            p=stats.ttest_ind(v,[x[key] for x in A[pk].values()],equal_var=False).pvalue
            print(f'{n:20s} {key} {np.mean(v):.4f}±{np.std(v,ddof=1):.4f} val {vm(n):.4f} p={p:.3g}')
if __name__=='__main__':main()
