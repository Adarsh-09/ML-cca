import json, warnings, platform, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
import sklearn
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import *
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family":"serif","font.size":10,"figure.dpi":150})
import os; os.makedirs("figs",exist_ok=True)
R = {}
cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
from pathlib import Path
DATA_PATH = Path(__file__).resolve().parent / "diabetes-prototype" / "data" / "pima-indians-diabetes.csv"
df = pd.read_csv(DATA_PATH, header=None, names=cols)
feats = cols[:-1]
R["shape"]=df.shape; R["dups"]=int(df.duplicated().sum()); R["nulls"]=int(df.isnull().sum().sum())
R["class_counts"]=df.Outcome.value_counts().to_dict()
R["describe"]=df.describe().round(2).to_dict()
zero_cols=["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
R["zeros"]={c:int((df[c]==0).sum()) for c in zero_cols+["Pregnancies"]}
R["head"]=df.head(5).values.tolist()
R["skew"]=df[feats].skew().round(2).to_dict()
# outlier count IQR (after zero->NaN)
d2=df.copy(); d2[zero_cols]=d2[zero_cols].replace(0,np.nan)
out={}
for c in feats:
    q1,q3=d2[c].quantile([.25,.75]); i=q3-q1
    out[c]=int(((d2[c]<q1-1.5*i)|(d2[c]>q3+1.5*i)).sum())
R["outliers_iqr"]=out
R["missing_after"]= {c:int(d2[c].isna().sum()) for c in zero_cols}
R["median_by_class"]=d2.groupby("Outcome")[feats].median().round(2).to_dict()
R["corr_outcome"]=d2.corr(numeric_only=True)["Outcome"].drop("Outcome").round(3).to_dict()

# ---- figures EDA
fig,ax=plt.subplots(figsize=(4.5,3.4))
vc=df.Outcome.value_counts().sort_index(); b=ax.bar(["Non-diabetic (0)","Diabetic (1)"],vc.values,color=["#4C78A8","#E45756"])
for r in b: ax.text(r.get_x()+r.get_width()/2,r.get_height()+5,f"{int(r.get_height())} ({r.get_height()/len(df)*100:.1f}%)",ha="center")
ax.set_ylabel("Number of records"); ax.set_ylim(0,600); plt.tight_layout(); plt.savefig("figs/class_dist.png"); plt.close()

fig,ax=plt.subplots(figsize=(5,3.4))
z=pd.Series(R["zeros"]); ax.barh(z.index,z.values,color="#F58518")
for i,v in enumerate(z.values): ax.text(v+4,i,str(v),va="center")
ax.set_xlabel("Records with value = 0"); plt.tight_layout(); plt.savefig("figs/zero_counts.png"); plt.close()

fig,axs=plt.subplots(2,4,figsize=(10,5))
for a,c in zip(axs.ravel(),feats):
    sns.histplot(data=df,x=c,hue="Outcome",bins=25,ax=a,palette=["#4C78A8","#E45756"],legend=False,element="step")
    a.set_title(c,fontsize=9); a.set_ylabel("")
fig.legend(["Diabetic","Non-diabetic"],loc="lower center",ncol=2); plt.tight_layout(rect=(0,.05,1,1)); plt.savefig("figs/hists.png"); plt.close()

fig,axs=plt.subplots(2,4,figsize=(10,5))
for a,c in zip(axs.ravel(),feats):
    sns.boxplot(data=d2,x="Outcome",y=c,ax=a,palette=["#4C78A8","#E45756"]); a.set_title(c,fontsize=9); a.set_xlabel(""); a.set_ylabel("")
plt.tight_layout(); plt.savefig("figs/boxplots.png"); plt.close()

fig,ax=plt.subplots(figsize=(6.2,5))
sns.heatmap(d2.corr(numeric_only=True),annot=True,fmt=".2f",cmap="coolwarm",center=0,ax=ax,annot_kws={"size":8},cbar_kws={"shrink":.8})
plt.tight_layout(); plt.savefig("figs/corr.png"); plt.close()

# ---- split
X=df[feats].copy(); X[zero_cols]=X[zero_cols].replace(0,np.nan); y=df.Outcome
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
R["split"]={"train":len(Xtr),"test":len(Xte),"train_pos":int(ytr.sum()),"test_pos":int(yte.sum())}
R["train_missing"]={c:int(Xtr[c].isna().sum()) for c in zero_cols}
cv=StratifiedKFold(5,shuffle=True,random_state=42)

def pipe(est,scale=True):
    s=[("imp",SimpleImputer(strategy="median"))]
    if scale: s.append(("sc",StandardScaler()))
    s.append(("clf",est)); return Pipeline(s)
models={
 "Logistic Regression":(pipe(LogisticRegression(max_iter=1000,random_state=42)),{"clf__C":[0.01,0.1,1,10,100],"clf__penalty":["l2"]}),
 "KNN":(pipe(KNeighborsClassifier()),{"clf__n_neighbors":[3,5,7,9,11,15,21],"clf__weights":["uniform","distance"],"clf__p":[1,2]}),
 "Naive Bayes":(pipe(GaussianNB()),{"clf__var_smoothing":[1e-9,1e-8,1e-7,1e-6,1e-5,1e-4]}),
 "Decision Tree":(pipe(DecisionTreeClassifier(random_state=42),scale=False),{"clf__max_depth":[2,3,4,5,6,8,None],"clf__min_samples_leaf":[1,5,10,20],"clf__criterion":["gini","entropy"]}),
 "Random Forest":(pipe(RandomForestClassifier(random_state=42,n_jobs=-1),scale=False),{"clf__n_estimators":[100,200,300],"clf__max_depth":[4,6,8,None],"clf__min_samples_leaf":[1,3,5]}),
}
# baseline (default) CV
base={}
for n,(p,g) in models.items():
    base[n]={"cv_acc":float(cross_val_score(p,Xtr,ytr,cv=cv,scoring="accuracy").mean()),
             "cv_auc":float(cross_val_score(p,Xtr,ytr,cv=cv,scoring="roc_auc").mean())}
R["baseline_cv"]=base
# naive zero-handling comparison: keep zeros as values (no NaN) with RF & LR, LR
Xz=df[feats]; Xztr,Xzte,yztr,yzte=train_test_split(Xz,df.Outcome,test_size=0.2,stratify=df.Outcome,random_state=42)
zc={}
for n,(p,g) in models.items():
    p_z=Pipeline([(k,v) for k,v in p.steps if k!="imp"])
    p_z.fit(Xztr,yztr); zc[n]=float(accuracy_score(yzte,p_z.predict(Xzte)))
    p.fit(Xtr,ytr)
R["zero_kept_test_acc"]=zc

res={};best={};preds={};probs={}
for n,(p,g) in models.items():
    gs=GridSearchCV(p,g,cv=cv,scoring="roc_auc",n_jobs=-1,refit=True).fit(Xtr,ytr)
    m=gs.best_estimator_; yp=m.predict(Xte); pr=m.predict_proba(Xte)[:,1]
    best[n]={"params":{k.replace("clf__",""):(v if v is not None else "None") for k,v in gs.best_params_.items()},"cv_auc":float(gs.best_score_),"grid_size":int(np.prod([len(v) for v in g.values()]))}
    tn,fp,fn,tp=confusion_matrix(yte,yp).ravel()
    res[n]={"accuracy":accuracy_score(yte,yp),"precision":precision_score(yte,yp),"recall":recall_score(yte,yp),"f1":f1_score(yte,yp),"roc_auc":roc_auc_score(yte,pr),"specificity":tn/(tn+fp),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
            "cv_acc":float(cross_val_score(m,Xtr,ytr,cv=cv,scoring="accuracy").mean())}
    preds[n]=yp;probs[n]=pr;models[n]=(m,g)
R["best"]=best;R["results"]=res
names=list(models)

# confusion matrices
fig,axs=plt.subplots(1,5,figsize=(14,2.9))
for a,n in zip(axs,names):
    sns.heatmap(confusion_matrix(yte,preds[n]),annot=True,fmt="d",cmap="Blues",cbar=False,ax=a,xticklabels=["Pred 0","Pred 1"],yticklabels=["Act 0","Act 1"])
    a.set_title(n,fontsize=9)
plt.tight_layout(); plt.savefig("figs/confusion.png"); plt.close()
# ROC
fig,ax=plt.subplots(figsize=(5.2,4.4))
for n in names:
    f,t,_=roc_curve(yte,probs[n]); ax.plot(f,t,label=f"{n} (AUC={res[n]['roc_auc']:.3f})")
ax.plot([0,1],[0,1],"k--",lw=.8); ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate"); ax.legend(fontsize=7,loc="lower right"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figs/roc.png"); plt.close()
# comparison bars
mt=["accuracy","precision","recall","f1","roc_auc"]
fig,ax=plt.subplots(figsize=(8,3.8)); w=.16
for i,m in enumerate(mt): ax.bar(np.arange(5)+i*w,[res[n][m] for n in names],w,label=m.upper() if m=="roc_auc" else m.capitalize())
ax.set_xticks(np.arange(5)+2*w); ax.set_xticklabels(names,fontsize=8); ax.set_ylim(0.3,1); ax.legend(ncol=5,fontsize=7,loc="upper center"); ax.grid(axis="y",alpha=.3)
plt.tight_layout(); plt.savefig("figs/compare.png"); plt.close()

# feature importance
rf=models["Random Forest"][0]; dt=models["Decision Tree"][0]; lr=models["Logistic Regression"][0]
imp_rf=pd.Series(rf.named_steps["clf"].feature_importances_,index=feats)
imp_dt=pd.Series(dt.named_steps["clf"].feature_importances_,index=feats)
coef=pd.Series(lr.named_steps["clf"].coef_[0],index=feats)
pi=permutation_importance(rf,Xte,yte,n_repeats=30,random_state=42,scoring="roc_auc")
imp_pi=pd.Series(pi.importances_mean,index=feats); imp_pi_sd=pd.Series(pi.importances_std,index=feats)
R["imp_rf"]=imp_rf.round(3).to_dict();R["imp_dt"]=imp_dt.round(3).to_dict();R["coef_lr"]=coef.round(3).to_dict();R["perm_rf"]=imp_pi.round(3).to_dict()
fig,axs=plt.subplots(1,3,figsize=(11,3.6))
imp_rf.sort_values().plot.barh(ax=axs[0],color="#54A24B"); axs[0].set_title("Random Forest (Gini importance)",fontsize=9)
imp_pi.sort_values().plot.barh(ax=axs[1],xerr=imp_pi_sd[imp_pi.sort_values().index],color="#4C78A8"); axs[1].set_title("RF permutation importance (ΔAUC)",fontsize=9)
coef.sort_values().plot.barh(ax=axs[2],color=["#E45756" if v<0 else "#72B7B2" for v in coef.sort_values()]); axs[2].set_title("Logistic Regression coefficients (std.)",fontsize=9)
plt.tight_layout(); plt.savefig("figs/importance.png"); plt.close()
# decision tree plot (shallow)
fig,ax=plt.subplots(figsize=(9,4.5)); plot_tree(dt.named_steps["clf"],feature_names=feats,class_names=["No","Yes"],filled=True,ax=ax,fontsize=6,max_depth=3,impurity=False)
plt.tight_layout(); plt.savefig("figs/tree.png"); plt.close()

# sample predictions (RF)
rows=[]
sel=list(yte.index[:0])
yp=preds["Random Forest"]; pr=probs["Random Forest"]
idx=pd.Series(range(len(yte)),index=yte.index)
picks=[]
tpi=[i for i in range(len(yte)) if yte.iloc[i]==1 and yp[i]==1][:2]
tni=[i for i in range(len(yte)) if yte.iloc[i]==0 and yp[i]==0][:2]
fni=[i for i in range(len(yte)) if yte.iloc[i]==1 and yp[i]==0][:1]
fpi=[i for i in range(len(yte)) if yte.iloc[i]==0 and yp[i]==1][:1]
for i in tpi+tni+fni+fpi:
    r=Xte.iloc[i]; rows.append({"idx":int(Xte.index[i]),"Preg":int(r.Pregnancies),"Glu":None if np.isnan(r.Glucose) else int(r.Glucose),"BP":None if np.isnan(r.BloodPressure) else int(r.BloodPressure),"BMI":None if np.isnan(r.BMI) else round(float(r.BMI),1),"Age":int(r.Age),"actual":int(yte.iloc[i]),"pred":int(yp[i]),"prob":round(float(pr[i]),2)})
R["samples"]=rows
# threshold analysis for recall (RF & LR)
th={}
for n in ["Logistic Regression","Random Forest"]:
    th[n]={}
    for t in [0.5,0.4,0.3]:
        p=(probs[n]>=t).astype(int); th[n][t]={"recall":recall_score(yte,p),"precision":precision_score(yte,p),"f1":f1_score(yte,p),"acc":accuracy_score(yte,p)}
R["threshold"]=th
R["env"]={"python":platform.python_version(),"sklearn":sklearn.__version__,"pandas":pd.__version__,"numpy":np.__version__,"matplotlib":matplotlib.__version__,"seaborn":sns.__version__}
json.dump(R,open("results.json","w"),indent=1,default=lambda o: o.item() if hasattr(o,"item") else str(o))
print(json.dumps(R,indent=1,default=lambda o: o.item() if hasattr(o,"item") else str(o)))
