import docx,json,copy,numpy as np
d=docx.Document('FlowSense_HRL_IEEE_paper_backup_synthetic_20261202.docx');P=list(d.paragraphs)
R=json.load(open('../phase3_results/real_uci_benchmark.json'))
def st(i,t):
    p=P[i];r=p.runs
    if r:
        r[0].text=t
        for x in r[1:]:x._r.getparent().remove(x._r)
    else:p.add_run(t)
def sub(i,a,b):
    assert a in P[i].text,(i,a);st(i,P[i].text.replace(a,b))
NM={'proposed_base':'Field: J only','proposed_k8':'Field: 8-reg.','proposed_raw':'Proposed','proposed_noJ':'No field','lstm':'LSTM','gru':'GRU','gru_attn':'GRU+Att.','tcn':'TCN [22]','transformer':'Transformer [23]','bilstm':'BiLSTM [24]','cnn_lstm':'CNN-LSTM','informer_lite':'Informer* [25]','autoformer_lite':'Autoformer* [26]','dlinear':'DLinear [27]','patchtst_lite':'PatchTST* [28]','random_forest':'Random Forest','xgboost':'XGBoost'}
MX={}
def ms(t,n,k):
    v=[x[k] for x in R[t][n].values()];MX[t]=max(MX.get(t,0),np.std(v,ddof=1));return f'{np.mean(v):.3f}'
def par(n):
    v=R['T1'][n]['42']['params'];return f'{v:,}' if v else '—'
def fill(t,rows):
    n=len(rows[0]);W=[1150]+[(4860-1150)//(n-1)]*(n-1)
    from docx.oxml.ns import qn
    for g,w in zip(t._tbl.tblGrid.findall(qn('w:gridCol')),W):g.set(qn('w:w'),str(w))
    t.autofit=False
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    pr=t._tbl.tblPr
    for x in pr.findall(qn('w:tblCellMar')):pr.remove(x)
    mar=parse_xml('<w:tblCellMar %s><w:left w:w="15" w:type="dxa"/><w:right w:w="15" w:type="dxa"/></w:tblCellMar>'%nsdecls('w'))
    lk=pr.find(qn('w:tblLook'))
    lk.addprevious(mar) if lk is not None else pr.append(mar)
    for x in t._tbl.xpath('.//w:tcMar'):x.getparent().remove(x)
    for p in t._tbl.xpath('.//w:tc/w:p'):
        docx.text.paragraph.Paragraph(p,None).paragraph_format.first_line_indent=0
    for r in t.rows:
        for c,w in zip(r.cells,W):c.width=w*635

    while len(t.rows)<len(rows):t._tbl.append(copy.deepcopy(t.rows[-1]._tr))
    while len(t.rows)>len(rows):t._tbl.remove(t.rows[-1]._tr)
    for r,v in zip(t.rows,rows):
        for c,x in zip(r.cells,v):
            p=c.paragraphs[0]
            if p.runs:
                p.runs[0].text=x
                for q in p.runs[1:]:q.text=''
            else:p.add_run(x)
m=lambda t,n,k:np.mean([x[k] for x in R[t][n].values()])
fill(d.tables[8],[['Model','T1 Acc.','T1 F1','T1 ROC','T1 PR','T2 F1','T2 PR','Params']]+[[NM[n],*[ms('T1',n,k) for k in('acc','f1','roc','pr')],ms('T2',n,'f1'),ms('T2',n,'pr'),par(n)] for n in sorted(NM,key=lambda n:-m('T1',n,'pr'))])
fill(d.tables[9],[['Model','MAE (kW)','RMSE (kW)','R²','Params']]+[[NM[n],*[ms('T3',n,k) for k in('MAE','RMSE','R2')],par(n)] for n in sorted(NM,key=lambda n:m('T3',n,'RMSE'))])
for r in d.tables[3].rows:
    if 'epochs' in r.cells[0].text and 'forecasting' in r.cells[0].text:r.cells[1].paragraphs[0].runs[0].text='≤15, early stopping on validation'
t=P[6].text;a=t.index('and matches or exceeds');z=t.index('The control-task improvement')
st(6,t[:a].rstrip().rstrip(',')+'. On the UCI household data, the field encoder is statistically indistinguishable from the strongest neural baselines on day-relative low-power prediction, on a joint nonlinear demand label and on next-step forecasting, while XGBoost leads on the first and third tasks. '+t[z:].replace(', and forecasting performance is competitive rather than superior',''))
sub(11,'The field encoder reaches 96.93% classification accuracy; the','The field encoder is competitive with neural baselines on household data; the')
st(64,'Dataset: UCI Individual Household Electric Power Consumption (IHEPC) [10], one-minute measurements of a single household from December 2006 to November 2010, averaged to 409,887 five-minute records. The split is chronological (70/15/15). Windows that cross missing records are excluded.')
st(66,'Classification and forecasting use a one-hour window (12 steps), five seeds, standardization fitted on training data, Adam (lr=1e-3) and at most 15 epochs with early stopping on validation. Training windows use a stride of three; validation and test sets are complete. Sub-metering readings are converted from Wh/min to kW before the residual is formed. Decision thresholds and the encoder variant are selected on validation data. Hyperparameters were not tuned per model. Simplified baselines are identified in the tables.')
st(96,'Task T1 predicts, one step ahead, whether power will fall below the 40th percentile of its calendar day. Task T2 labels the last step of the window positive when both power curvature and sub-metering proportion deviation exceed their 60th day-relative percentile (16.6% positive in test). Day percentiles define the labels and use the full day; they are not inputs. Ranking by the last observed power alone gives a T1 ROC-AUC of 0.883. Because classes are imbalanced, PR-AUC is the primary metric.')
st(97,f'TABLE III. CLASSIFICATION ON UCI IHEPC, FIVE-SEED TEST MEAN (STD ≤ {max(MX["T1"],MX["T2"]):.3f}; * SIMPLIFIED; PROPOSED = J + NODE READINGS)')
st(98,'On T1, XGBoost has the highest PR-AUC (0.868) and exceeds the proposed encoder (0.854, Welch p<0.001); the encoder does not differ significantly from Transformer, BiLSTM or GRU (p=0.60, 0.76, 0.92). On T2, the encoder (0.859) does not differ significantly from XGBoost (0.861, p=0.35), BiLSTM (p=0.71) or Transformer (p=0.96), and it exceeds GRU (0.844, p=0.0015) and LSTM (0.839, p<0.001). These p-values are not corrected for multiple comparisons. External accuracies such as that in [3] concern different tasks and are not compared.')
st(101,f'TABLE IV. NEXT-STEP POWER FORECASTING ON UCI IHEPC, FIVE-SEED TEST MEAN (STD ≤ {MX["T3"]:.3f})')
st(102,'XGBoost has the lowest RMSE (0.295 kW) and exceeds the proposed encoder (0.320 kW, p<0.001). Differences between the encoder and Transformer, CNN-LSTM, BiLSTM, GRU and LSTM are not significant (p≥0.09). Persistence gives an RMSE of 0.381 kW.')
st(105,'D. Contribution of the Field Representation')
st(106,'Replacing node readings by the scalar J alone reduces T2 PR-AUC from 0.859 to 0.644, and removing both gives 0.618. The eight-region integral gives 0.824. Most of the performance therefore depends on retaining detail that the global integral discards. The encoder also differs from GRU in its kW residual and input set, so its T2 advantage over GRU cannot be attributed to J alone. The classifiers do not use the PDE step or the learned termination.')
st(108,'The classification and forecasting tasks evaluate the encoder only and do not evaluate option termination, which is the subject of the control experiments. Among neural models the encoder reaches its accuracy with 40,155 parameters, compared with 68,481 for the Transformer and 138,369 for BiLSTM; GRU (39,617) is of comparable size.')
for i in (99,100,103,104,109,110,111):P[i]._p.getparent().remove(P[i]._p)
sub(114,'a validated simulator','a simulator')
t=P[125].text;a=t.index('it reaches 96.93%');z=t.index('Two attempts')
st(125,t[:a]+'the field encoder is competitive with, but not superior to, the strongest neural baselines, XGBoost leads on two of three data tasks, and the control reward is numerically improved but not significantly so, with a small energy increase. '+t[z:])
sub(127,'All reported numbers trace','Reported results trace')
sub(127,', produced directly from the UCI IHEPC dataset downloaded from the public UCI Machine Learning Repository','; Tables III and IV use the IHEPC file from the UCI Machine Learning Repository')
import re as _r
a=P[51].text.index('For classification/forecasting');st(51,P[51].text[:a]+'Parameter counts of the classification and forecasting models are listed in Table III.')
x=_r.sub(r'GRU Autoencoder:.*?(?=TCN)','',P[60].text,flags=_r.S);assert x!=P[60].text;st(60,x)
for r in d.tables[1].rows[-2:]:r.cells[2].paragraphs[0].runs[0].text='40,155'
d.save('FlowSense_HRL_IEEE_paper.docx')
d=docx.Document('FlowSense_HRL_IEEE_paper.docx');import re
for i,p in enumerate(d.paragraphs):
    if re.search(r'96\.9|97\.5|39,377|40\.58|Fig\. ?[56]|MAPE|Autoencoder|IV-D2|Table III|deep-learning|classif',p.text,re.I):print(i,p.text[:420])
for k in (1,):print([[c.text for c in r.cells] for r in d.tables[k].rows])
