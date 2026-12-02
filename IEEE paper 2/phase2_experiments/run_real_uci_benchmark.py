"""Benchmark on the genuine UCI IHEPC file (data/uci_real).
Protocol fixed before any run: chronological 70/15/15; train-only standardisation for every model;
Adam 1e-3, batch 512, <=15 epochs, early stop on val (patience 3); threshold tuned on val;
5 seeds; proposed variant chosen by mean val score; test never used for selection.
T1 day-relative low-power label one step ahead; T2 nonlinear label with window aligned to label;
T3 next-step power regression. Train windows are strided by 3; val/test are complete."""
import sys,json,os,time
sys.path.insert(0,'.')
import numpy as np,pandas as pd,torch,torch.nn as nn
from scipy import stats
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
import xgboost as xgb
import phase2_experiments.run_problem3_classification_repro as b
import phase2_experiments.run_problem3_dl_baselines_extra as ex
OUT='phase3_results/real_uci_benchmark.json'
DEV='cuda' if torch.cuda.is_available() else 'cpu'
SEEDS=(42,7,123,256,999);W=12;FC=b.FEATURE_COLS
SMOKE='--smoke' in sys.argv

def load():
    d=pd.read_csv('data/uci_real/household_power_consumption.txt',sep=';',na_values=['?'],low_memory=False)
    d.index=pd.to_datetime(d.Date+' '+d.Time,format='%d/%m/%Y %H:%M:%S')
    d=d[FC[:7]].astype(float).resample('5min').mean().dropna()
    h=d.index.hour+d.index.minute/60
    d['sin_h']=np.sin(2*np.pi*h/24);d['cos_h']=np.cos(2*np.pi*h/24)
    d['price']=np.where((h>=7)&(h<9),.25,np.where((h>=17)&(h<21),.35,np.where(h<6,.08,.15)))
    day=d.index.normalize();g=d.Global_active_power
    d['y1']=(g<g.groupby(day).transform(lambda s:s.quantile(.4))).astype('float32')
    acc=g.rolling(3,min_periods=1).mean().diff().diff().fillna(0)
    sm=d[FC[4:7]];p=sm.div(sm.sum(axis=1)+1e-8,axis=0)
    dev=(p-p.groupby(day).transform('mean')).abs().sum(axis=1)
    d['y2']=((acc.groupby(day).rank(pct=True)>.6)&(dev.groupby(day).rank(pct=True)>.6)).astype('float32')
    return d
D=load();N=len(D);F=D[FC].values.astype('float32');TS=D.index.values
cut=(int(.7*N),int(.85*N));MU=F[:cut[0]].mean(0);SD=F[:cut[0]].std(0)+1e-6
GM,GS=F[:cut[0],0].mean(),F[:cut[0],0].std()
def windows(task,lo,hi,step):
    al=task=='T2';i=np.arange(lo+W,hi)
    s=i-W+1 if al else i-W
    i,s=i[(TS[i]-TS[s])==np.timedelta64(5*(W-1 if al else W),'m')],s[(TS[i]-TS[s])==np.timedelta64(5*(W-1 if al else W),'m')]
    i,s=i[::step],s[::step]
    if SMOKE:i,s=i[:3000],s[:3000]
    X=F[s[:,None]+np.arange(W)]
    y=D.y1.values[i] if task=='T1' else D.y2.values[i] if task=='T2' else (F[i,0]-GM)/GS
    return X,y.astype('float32')

class Std(nn.Module):
    def __init__(s,m):
        super().__init__();s.m=m;s.register_buffer('mu',torch.tensor(MU));s.register_buffer('sd',torch.tensor(SD))
    def forward(s,x):return s.m((x-s.mu)/s.sd)
class Prop(nn.Module):
    """RBF field + integral, node power in kW (Wh/min*0.06), GRU. mode: base|k8|raw|noJ"""
    def __init__(s,mode,L=W):
        super().__init__();s.mode=mode;M=b.GRID_T.shape[0]
        s.ut=nn.Parameter(torch.zeros(M));s.w=nn.Parameter(torch.ones(M))
        d2=((b.GRID_T[:,None]-b.NODE_POS_4[None])**2).sum(-1);r=torch.exp(-d2/4.5)
        s.register_buffer('R',r/(r.sum(-1,keepdim=True)+1e-8))
        gx=b.GRID_T
        o=(gx[:,0]>5).long()*4+(gx[:,1]>4).long()*2+(gx[:,2]>1.2).long()
        s.register_buffer('A',nn.functional.one_hot(o,8).float())
        s.register_buffer('mu',torch.tensor(MU));s.register_buffer('sd',torch.tensor(SD))
        s.pde=mode in('pde','full');s.res=mode in('res','full')
        k={'base':1,'k8':8,'raw':5,'noJ':0,'res':5,'pde':5,'full':5}[mode]
        s.bn=nn.BatchNorm1d(k) if k else None
        if s.pde:  # explicit diffusion step u <- u + D*(K u - u), K = row-normalised Gaussian grid kernel
            g2=((b.GRID_T[:,None]-b.GRID_T[None])**2).sum(-1);K=torch.exp(-g2/2.0);K.fill_diagonal_(0)
            s.register_buffer('K',K/(K.sum(-1,keepdim=True)+1e-8));s.lD=nn.Parameter(torch.tensor(-1.0))
        if s.res:s.lin=nn.Linear(L*10,1)  # direct linear path over the standardised window
        s.g=nn.GRU(k+6,64,num_layers=2,batch_first=True);s.h=nn.Linear(64,1)
    def forward(s,x):
        z=(x-s.mu)/s.sd;q=[z[...,1:4],z[...,7:]]
        if s.mode!='noJ':
            sm=x[...,4:7]*.06;nv=torch.cat([sm,x[...,:1]-sm.sum(-1,keepdim=True)],-1)
            u=nv@s.R.T
            if s.pde:D=torch.sigmoid(s.lD);u=u+D*(u@s.K.T-u)
            e=s.w.abs()*(u-s.ut)**2*b.CELL_VOL
            f=e@s.A if s.mode=='k8' else e.sum(-1,keepdim=True)
            if s.mode not in('base','k8'):f=torch.cat([f,nv],-1)
            q.insert(0,s.bn(f.transpose(1,2)).transpose(1,2))
        out=s.h(s.g(torch.cat(q,-1))[0][:,-1]).squeeze(-1)
        if s.res:out=out+s.lin(z.flatten(1)).squeeze(-1)
        return out
PV=('base','k8','raw','res','pde','full')
MK={f'proposed_{m}':(lambda m=m:Prop(m)) for m in (*PV,'noJ')}
MK.update({k:(lambda c=c:Std(c())) for k,c in {'lstm':lambda:b.LSTMClassifier(10),'gru':lambda:b.GRUClassifier(10),
 'gru_attn':lambda:b.GRUAttnClassifier(10),**ex.MODELS}.items()})
TREES=('random_forest','xgboost')
def sg(x):return 1/(1+np.exp(-np.clip(x,-50,50)))
def pred(m,X):
    m.eval()
    with torch.no_grad():return np.concatenate([m(torch.tensor(X[i:i+2048]).to(DEV)).cpu().numpy() for i in range(0,len(X),2048)])
def vscore(task,y,o):return -float(np.sqrt(((o-y)**2).mean())) if task=='T3' else float(average_precision_score(y,o))
def f1(y,p,t):
    q=p>t;return 2*(q&(y==1)).sum()/max(1,q.sum()+(y==1).sum())
def metrics(task,yv,ov,y,o):
    if task=='T3':
        e=(o-y)*GS;a=y*GS+GM
        return dict(MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt((e**2).mean())),R2=float(1-(e**2).sum()/((a-a.mean())**2).sum()))
    ts=np.quantile(ov,np.linspace(.02,.98,97));t=max(ts,key=lambda t:f1(yv,ov,t));q=o>t
    tp=int((q&(y==1)).sum())
    return dict(acc=float((q==y).mean()),prec=tp/max(1,int(q.sum())),rec=tp/int((y==1).sum()),f1=float(f1(y,o,t)),
      roc=float(roc_auc_score(y,o)),pr=float(average_precision_score(y,o)))
def fit(task,name,seed,tr,va,te):
    torch.manual_seed(seed);np.random.seed(seed);np_=None
    if name in TREES:
        c=task!='T3';f=lambda X:X.reshape(len(X),-1)
        if name=='xgboost':m=(xgb.XGBClassifier if c else xgb.XGBRegressor)(n_estimators=200,max_depth=6,learning_rate=.1,subsample=.9,random_state=seed,n_jobs=-1)
        else:m=(RandomForestClassifier if c else RandomForestRegressor)(n_estimators=200,max_depth=10,max_features='sqrt' if c else .33,random_state=seed,n_jobs=-1)
        m.fit(f(tr[0]),tr[1]);P=(lambda X:m.predict_proba(f(X))[:,1]) if c else (lambda X:m.predict(f(X)))
        ov,ot=P(va[0]),P(te[0])
    else:
        m=MK[name]().to(DEV);np_=sum(p.numel() for p in m.parameters())
        o=torch.optim.Adam(m.parameters(),1e-3);L=nn.MSELoss() if task=='T3' else nn.BCEWithLogitsLoss()
        X=torch.tensor(tr[0]).to(DEV);y=torch.tensor(tr[1]).to(DEV);best=-1e9;bad=0
        for ep in range(1 if SMOKE else 15):
            m.train()
            for k in torch.randperm(len(X),device=DEV).split(512):
                o.zero_grad();L(m(X[k]),y[k]).backward();o.step()
            v=vscore(task,va[1],pred(m,va[0]))
            if v>best:best=v;bad=0;st={k:t.detach().clone() for k,t in m.state_dict().items()}
            else:
                bad+=1
                if bad>=3:break
        m.load_state_dict(st);ov,ot=pred(m,va[0]),pred(m,te[0])
        if task!='T3':ov,ot=sg(ov),sg(ot)
    return dict(val=vscore(task,va[1],ov),params=np_,**metrics(task,va[1],ov,te[1],ot))
def main():
    print(DEV,N,D.index.min(),D.index.max(),flush=True)
    R=json.load(open(OUT)) if os.path.exists(OUT) and not SMOKE else {}
    for task in ('T1','T2','T3'):
        tr,va,te=windows(task,0,cut[0],3),windows(task,cut[0],cut[1],1),windows(task,cut[1],N,1)
        print(task,len(tr[1]),len(va[1]),len(te[1]),'pos',te[1].mean(),flush=True)
        for s in SEEDS[:1] if SMOKE else SEEDS:
            for n in [*MK,*TREES]:
                r=R.setdefault(task,{}).setdefault(n,{})
                if str(s) in r:continue
                t=time.time();r[str(s)]=fit(task,n,s,tr,va,te)
                if not SMOKE:json.dump(R,open(OUT,'w'),indent=1)
                print(task,s,n,f'{time.time()-t:.0f}s',flush=True)
        if task!='T3':
            last=te[0][:,-1,0];print(task,'lag-power baseline ROC',roc_auc_score(te[1],-last),flush=True)
        else:print('T3 persistence RMSE',float(np.sqrt(((te[0][:,-1,0]-(te[1]*GS+GM))**2).mean())),flush=True)
    if SMOKE:return
    for task in R:
        key='RMSE' if task=='T3' else 'pr';sign=-1 if task=='T3' else 1
        vm=lambda n:np.mean([x['val'] for x in R[task][n].values()])
        pk=max((f'proposed_{m}' for m in PV),key=vm)
        print(f'\n== {task} validation-selected proposed: {pk}; test mean±std; p = Welch vs it on {key}')
        for n in sorted(R[task],key=lambda n:-sign*np.mean([x[key] for x in R[task][n].values()])):
            v=list(R[task][n].values());ks=[k for k in v[0] if k not in('params',)]
            p=stats.ttest_ind([x[key] for x in v],[x[key] for x in R[task][pk].values()],equal_var=False).pvalue
            print(f'{n:16s}','  '.join(f'{k} {np.mean([x[k] for x in v]):.4f}±{np.std([x[k] for x in v],ddof=1):.4f}' for k in ks),f'params {v[0]["params"]} p={p:.3g}')
if __name__=='__main__':main()
