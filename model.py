import argparse, random, copy, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GraphConv, GATConv
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEEDS = [42, 43, 44]
HIDDEN_DIM, NUM_EPOCHS, K_NEIGHBORS = 64, 150, 10
# Proposed search settings, not recovered historical settings.
SEARCH = [(0.01, 0.0, 0.0), (0.01, 0.5, 5e-4), (0.001, 0.5, 5e-4)]
TAUS, ALPHAS, LAMBDAS, DEPTHS = [0.3, 0.7], [0.25, 0.5, 0.75], [0.0, 0.01], [1, 2]

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class KGCAGNN(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, depth, alpha, dropout):
        super().__init__()
        self.s = nn.ModuleList(GraphConv(in_dim if i == 0 else hid_dim, hid_dim) for i in range(depth))
        self.f = nn.ModuleList(GraphConv(in_dim if i == 0 else hid_dim, hid_dim) for i in range(depth))
        self.alpha, self.dropout = alpha, dropout
        self.classifier = nn.Linear(hid_dim, out_dim)
    def forward(self, x, edge_s, edge_f):
        s = f = x
        for a,b in zip(self.s,self.f):
            s = F.dropout(F.relu(a(s,edge_s)), self.dropout, self.training)
            f = F.dropout(F.relu(b(f,edge_f)), self.dropout, self.training)
        return self.classifier(self.alpha*s+(1-self.alpha)*f), s, f

class KHGT_Model(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.gat = GATConv(
            in_dim,
            hid_dim,
            heads=2
        )

        self.classifier = nn.Linear(
            hid_dim * 2,
            out_dim
        )

    def forward(self, x, edge_s, edge_f):

        h = F.relu(
            self.gat(x, edge_f)
        )

        return self.classifier(h)

# ------------------------------------------------------------
# HGCL
# ------------------------------------------------------------

class HGCL_Model(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.fc = nn.Linear(in_dim, hid_dim)

        self.conv = GraphConv(hid_dim, hid_dim)

        self.classifier = nn.Linear(hid_dim, out_dim)

    def forward(self, x, edge_s, edge_f):

        h = F.relu(self.fc(x))

        h1 = self.conv(h, edge_s)

        h2 = self.conv(h, edge_f)

        h = F.relu(h1 + h2)

        return self.classifier(h)

# ------------------------------------------------------------
# CorGCN
# ------------------------------------------------------------

class CorGCN(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.fc = nn.Linear(in_dim, hid_dim)

        self.gcn = GraphConv(hid_dim, hid_dim)

        self.classifier = nn.Linear(hid_dim, out_dim)

    def forward(self, x, edge_s, edge_f):

        h = F.relu(self.fc(x))

        h = F.relu(
            self.gcn(h, edge_f)
        )

        return self.classifier(h)

# ------------------------------------------------------------
# R-HGNN
# ------------------------------------------------------------

class R_HGNN(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.conv_s = GraphConv(in_dim, hid_dim)

        self.conv_f = GraphConv(in_dim, hid_dim)

        self.classifier = nn.Linear(hid_dim, out_dim)

    def forward(self, x, edge_s, edge_f):

        h_s = F.relu(
            self.conv_s(x, edge_s)
        )

        h_f = F.relu(
            self.conv_f(x, edge_f)
        )

        h = h_s + h_f

        return self.classifier(h)

# ------------------------------------------------------------
# ST-RDGCN
# ------------------------------------------------------------

class ST_RDGCN(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.gcn = GraphConv(in_dim, hid_dim)

        self.gru = nn.GRUCell(hid_dim, hid_dim)

        self.classifier = nn.Linear(hid_dim, out_dim)

    def forward(self, x, edge_s, edge_f):

        h = F.relu(
            self.gcn(x, edge_f)
        )

        h = self.gru(
            h,
            torch.zeros_like(h)
        )

        return self.classifier(h)

# ------------------------------------------------------------
# HMGNN
# ------------------------------------------------------------

class HMGNN(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.conv_s = GraphConv(in_dim, hid_dim)

        self.conv_f = GraphConv(in_dim, hid_dim)

        self.classifier = nn.Linear(hid_dim, out_dim)

    def forward(self, x, edge_s, edge_f):

        h = F.relu(
            self.conv_s(x, edge_s) +
            self.conv_f(x, edge_f)
        )

        return self.classifier(h)

# ------------------------------------------------------------
# DGCF
# ------------------------------------------------------------

class DGCF_Model(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.fc1 = nn.Linear(in_dim, hid_dim)

        self.fc2 = nn.Linear(hid_dim, out_dim)

    def forward(self, x, edge_s, edge_f):

        h = F.relu(self.fc1(x))

        return self.fc2(h)

# ------------------------------------------------------------
# HHGT
# ------------------------------------------------------------

class HHGT_Model(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.fc = nn.Linear(in_dim, hid_dim)

        self.trans = nn.TransformerEncoderLayer(
            d_model=hid_dim,
            nhead=2,
            batch_first=True
        )

        self.classifier = nn.Linear(hid_dim, out_dim)

    def forward(self, x, edge_s, edge_f):

        h = F.relu(self.fc(x))

        h = self.trans(
            h.unsqueeze(0)
        ).squeeze(0)

        return self.classifier(h)

# ------------------------------------------------------------
# CKD
# ------------------------------------------------------------

class CKD_Model(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.fc = nn.Linear(in_dim, hid_dim)

        self.gcn = GraphConv(in_dim, hid_dim)

        self.classifier = nn.Linear(hid_dim, out_dim)

    def forward(self, x, edge_s, edge_f):

        h1 = F.relu(self.fc(x))

        h2 = F.relu(
            self.gcn(x, edge_f)
        )

        return self.classifier(h1 + h2)

# ------------------------------------------------------------
# KG-GNN-Fault
# ------------------------------------------------------------

class KG_GNN_Fault(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()

        self.gat = GATConv(
            in_dim,
            hid_dim // 2,
            heads=2
        )

        self.classifier = nn.Linear(
            hid_dim,
            out_dim
        )

    def forward(self, x, edge_s, edge_f):

        h = F.relu(
            self.gat(x, edge_f)
        )

        return self.classifier(h)


MODELS = {'KGCAGNN (Ours)': KGCAGNN, 'KHGT': KHGT_Model, 'HGCL': HGCL_Model,
          'CorGCN': CorGCN, 'R-HGNN': R_HGNN, 'ST-RDGCN': ST_RDGCN,
          'HMGNN': HMGNN, 'DGCF': DGCF_Model, 'HHGT': HHGT_Model,
          'CKD': CKD_Model, 'KG-GNN-Fault': KG_GNN_Fault}

def split(y, groups, seed):
    ids = np.arange(len(y))
    if groups is None:
        tr, rest = train_test_split(ids, test_size=.4, stratify=y, random_state=seed)
        va, te = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=seed)
    else:
        tr, rest = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=seed).split(ids,y,groups))
        a,b = next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=seed).split(rest,y[rest],groups[rest]))
        va,te = rest[a],rest[b]
        assert not (set(groups[tr]) & set(groups[va]) or set(groups[tr]) & set(groups[te]) or set(groups[va]) & set(groups[te]))
    if len(np.unique(y[tr])) != len(np.unique(y)):
        raise ValueError('Training partition lacks classes; inspect event groups and split feasibility.')
    return tr,va,te

def graph(x, entities, triples, tau):
    # Nodes are telemetry rows. Structural edges lift KG entity dependencies to rows.
    n=len(x); s=set(); f=set()
    if triples is not None:
        lookup={}
        for i,e in enumerate(entities): lookup.setdefault(e,[]).append(i)
        for a,b in triples[['source','target']].itertuples(index=False,name=None):
            for i in lookup.get(a,[]):
                for j in lookup.get(b,[]):
                    if i!=j: s.update([(i,j),(j,i)])
    # Pearson similarity between feature profiles, not temporal co-occurrence.
    z=x-x.mean(axis=1,keepdims=True)
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    for start in range(0,n,256):
        sim=z[start:start+256]@z.T
        for r,row in enumerate(sim):
            i=start+r; row[i]=-np.inf
            candidates=np.flatnonzero(row>=tau)
            for j in candidates[np.argsort(-row[candidates])[:K_NEIGHBORS]]:
                f.update([(i,int(j)),(int(j),i)])
    def tensor(edges):
        return torch.tensor(sorted(edges),dtype=torch.long,device=DEVICE).reshape(-1,2).T.contiguous()
    def stats(edges):
        density=len(edges)/(n*(n-1)) if n>1 else 0.
        return {'nodes':n,'directed_edges_no_loops':len(edges),'density':density,'sparsity':1-density}
    return tensor(s),tensor(f),{'structural':stats(s),'failure':stats(f)}

def main(args):
    df=pd.read_csv(args.csv); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    enc=LabelEncoder(); y=enc.fit_transform(df[args.label]); classes=np.arange(len(enc.classes_))
    groups=df[args.event].astype(str).to_numpy() if args.event else None
    entities=df[args.entity].astype(str).to_numpy() if args.entity else None
    triples=pd.read_csv(args.kg,dtype=str) if args.kg else None
    if triples is not None and entities is None: raise ValueError('--entity required with --kg')
    if triples is None: print('WARNING: no KG supplied; structural view has no edges (GraphConv root transform only).')
    if groups is None: print('WARNING: row-level split; event leakage cannot be ruled out.')
    if args.event and df[args.event].isna().any(): raise ValueError('Missing event identifiers')
    excluded=[args.label,args.event,args.entity,'time','source_name']+args.exclude
    x=df.drop(columns=[c for c in excluded if c is not None],errors='ignore').apply(pd.to_numeric,errors='raise').to_numpy(dtype=float)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite features; clean or impute using training data only.')
    print('Dataset:',args.csv,'nodes/telemetry rows:',len(y),'features:',x.shape[1],'events:',len(set(groups)) if groups is not None else 'unknown')
    if triples is not None: print('KG entities:',len(set(triples.source)|set(triples.target)),'triplets:',len(triples.drop_duplicates()),'mapped rows:',int(np.isin(entities,list(set(triples.source)|set(triples.target))).sum()))
    support=[]; runs=[]; graph_reports=[]; tuning=[]
    from itertools import product
    for seed in SEEDS:
        parts=split(y,groups,seed); scaler=MinMaxScaler().fit(x[parts[0]])
        for name,idx in zip(['train','validation','test'],parts):
            for c in classes:
                count=int((y[idx]==c).sum()); support.append(dict(seed=seed,partition=name,label=enc.classes_[c],count=count,percent=100*count/len(idx)))
        data=[(scaler.transform(x[idx]),torch.tensor(y[idx],device=DEVICE,dtype=torch.long),entities[idx] if entities is not None else None) for idx in parts]
        cache={}
        def get(tau,j):
            key=(tau,j)
            if key not in cache:
                xx,yy,ee=data[j]; s,f,stats=graph(xx,ee,triples,tau)
                cache[key]=(torch.tensor(xx,dtype=torch.float32,device=DEVICE),yy,s,f)
                graph_reports.append(dict(seed=seed,tau=tau,partition=j,**stats))
            return cache[key]
        for name,cls in MODELS.items():
            ours=cls is KGCAGNN
            # Equal number of optimizer candidates for baseline proxies; proposed model has extra search axes.
            configs=product(SEARCH,TAUS,ALPHAS,LAMBDAS,DEPTHS) if ours else product(SEARCH,TAUS,[None],[0.],[None])
            best=None
            for (lr,drop,wd),tau,alpha,lam,depth in configs:
                set_seed(seed)
                model=(cls(x.shape[1],HIDDEN_DIM,len(classes),depth,alpha,drop) if ours else cls(x.shape[1],HIDDEN_DIM,len(classes))).to(DEVICE)
                opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
                def forward(batch,training=False):
                    xx,yy,s,f=batch
                    if ours: logits,hs,hf=model(xx,s,f); reg=F.mse_loss(hs,hf)
                    else: logits=model(F.dropout(xx,drop,training),s,f); reg=0.
                    return logits,yy,reg
                local=-1.
                for epoch in range(1,NUM_EPOCHS+1):
                    model.train(); opt.zero_grad(); logits,yy,reg=forward(get(tau,0),True)
                    (F.cross_entropy(logits,yy)+lam*reg).backward(); opt.step()
                    model.eval()
                    with torch.no_grad():
                        logits,yy,_=forward(get(tau,1)); score=f1_score(yy.cpu(),logits.argmax(1).cpu(),labels=classes,average='macro',zero_division=0)
                    if score>local: local=score
                    if best is None or score>best[0]:
                        best=(score,copy.deepcopy(model.state_dict()),(lr,drop,wd,tau,alpha,lam,depth,epoch))
                tuning.append(dict(seed=seed,model=name,lr=lr,dropout=drop,weight_decay=wd,tau=tau,alpha=alpha,lambda_=lam,depth=depth,val_f1=local))
            score,state,cfg=best; lr,drop,wd,tau,alpha,lam,depth,epoch=cfg
            model=(cls(x.shape[1],HIDDEN_DIM,len(classes),depth,alpha,drop) if ours else cls(x.shape[1],HIDDEN_DIM,len(classes))).to(DEVICE)
            model.load_state_dict(state); model.eval()
            with torch.no_grad(): logits,yy,_=forward(get(tau,2)); prob=logits.softmax(1).cpu().numpy(); true=yy.cpu().numpy(); pred=prob.argmax(1)
            aucs=[roc_auc_score(true==c,prob[:,c]) for c in classes if 0<(true==c).sum()<len(true)]
            row=dict(seed=seed,model=name,ACC=accuracy_score(true,pred),AUC=np.mean(aucs) if len(aucs)==len(classes) else np.nan,Macro_F1=f1_score(true,pred,labels=classes,average='macro',zero_division=0),val_f1=score,lr=lr,dropout=drop,weight_decay=wd,tau=tau,alpha=alpha,lambda_=lam,depth=depth,epoch=epoch)
            runs.append(row); print(row,flush=True)
            pd.DataFrame(runs).to_csv(out/'runs.csv',index=False)
        pd.DataFrame(support).to_csv(out/'partition_support.csv',index=False)
        pd.DataFrame(tuning).to_csv(out/'validation_search.csv',index=False)
        (out/'graph_statistics.json').write_text(json.dumps(graph_reports,indent=2))
    pd.DataFrame({'class':enc.classes_,'count':np.bincount(y),'percent':100*np.bincount(y)/len(y)}).to_csv(out/'class_distribution.csv',index=False)
    summary=pd.DataFrame(runs).groupby('model')[['ACC','AUC','Macro_F1']].agg(['mean','std','count']); summary.to_csv(out/'summary.csv'); print(summary)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('csv', nargs='?', default=None)
    p.add_argument('--label', default='y_true(fc)')
    p.add_argument('--event')
    p.add_argument('--entity')
    p.add_argument('--kg')
    p.add_argument('--exclude', nargs='*', default=[])
    p.add_argument('--output', default='kgcagnn_results')
    args = p.parse_args()
    if args.csv is None:
        from tkinter import Tk, filedialog, simpledialog, messagebox
        root = Tk()
        root.withdraw()
        try:
            args.csv = filedialog.askopenfilename(
                title='Select 5G Telemetry CSV',
                filetypes=[('CSV files', '*.csv'), ('All files', '*.*')])
            if args.csv:
                columns = list(pd.read_csv(args.csv, nrows=0).columns)
                for field, prompt in [('event', 'Failure event ID column'),
                                      ('entity', 'KG entity ID column')]:
                    if getattr(args, field) is None:
                        value = simpledialog.askstring('Optional metadata',
                            prompt + ' (leave blank if unavailable):', parent=root)
                        value = (value or '').strip()
                        if value and value not in columns:
                            raise ValueError(f'Column not found: {value}')
                        setattr(args, field, value or None)
                if args.entity and not args.kg and messagebox.askyesno(
                    'Knowledge graph', 'Select a KG triplet CSV?', parent=root):
                    args.kg = filedialog.askopenfilename(title='Select KG CSV',
                        filetypes=[('CSV files', '*.csv')]) or None
        finally:
            root.destroy()
    if args.csv:
        main(args)
    else:
        print('No dataset selected. Experiment cancelled.')
