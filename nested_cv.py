import json,sys,warnings,time
import numpy as np,pandas as pd
from sklearn.model_selection import GridSearchCV,StratifiedKFold,RepeatedStratifiedKFold,cross_validate,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
warnings.filterwarnings("ignore")
cols=["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
from pathlib import Path
DATA_PATH=Path(__file__).resolve().parent/"diabetes-prototype"/"data"/"pima-indians-diabetes.csv"
df=pd.read_csv(DATA_PATH,header=None,names=cols); zc=["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
X=df.drop(columns="Outcome"); y=df.Outcome; Xn=X.copy(); Xn[zc]=Xn[zc].replace(0,np.nan)
def pipe(est,scale=True,imp=True):
    s=[]
    if imp: s.append(("imp",SimpleImputer(strategy="median")))
    if scale: s.append(("sc",StandardScaler()))
    s.append(("clf",est)); return Pipeline(s)
spec={"Logistic Regression":(lambda imp:pipe(LogisticRegression(max_iter=1000,random_state=42),True,imp),{"clf__C":[0.01,0.1,1,10,100]}),
"KNN":(lambda imp:pipe(KNeighborsClassifier(),True,imp),{"clf__n_neighbors":[3,5,7,9,11,15,21],"clf__weights":["uniform","distance"],"clf__p":[1,2]}),
"Naive Bayes":(lambda imp:pipe(GaussianNB(),True,imp),{"clf__var_smoothing":[1e-9,1e-8,1e-7,1e-6,1e-5,1e-4]}),
"Decision Tree":(lambda imp:pipe(DecisionTreeClassifier(random_state=42),False,imp),{"clf__max_depth":[2,3,4,5,6,8,None],"clf__min_samples_leaf":[1,5,10,20],"clf__criterion":["gini","entropy"]}),
"Random Forest":(lambda imp:pipe(RandomForestClassifier(random_state=42,n_jobs=1),False,imp),{"clf__n_estimators":[100,200],"clf__max_depth":[4,6,None],"clf__min_samples_leaf":[1,5]})}
outer=RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=7)
out={}
sc={"acc":"accuracy","prec":"precision","rec":"recall","f1":"f1","auc":"roc_auc"}
for n,(mk,g) in spec.items():
    t=time.time()
    gs=GridSearchCV(mk(True),g,cv=StratifiedKFold(5,shuffle=True,random_state=1),scoring="roc_auc",n_jobs=1)
    r=cross_validate(gs,Xn,y,cv=outer,scoring=sc,n_jobs=1)
    d={k:(float(r["test_"+k].mean()),float(r["test_"+k].std())) for k in sc}
    # default-param ablation: zeros kept vs median imputed, same repeated CV
    cvr=RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=7)
    a_imp=cross_val_score(mk(True),Xn,y,cv=cvr,scoring="accuracy",n_jobs=1)
    a_zero=cross_val_score(mk(False),X,y,cv=cvr,scoring="accuracy",n_jobs=1)
    d["abl_imputed"]=float(a_imp.mean()); d["abl_zero_kept"]=float(a_zero.mean())
    out[n]=d; print(n,round(time.time()-t),d,flush=True)
json.dump(out,open("nested.json","w"),indent=1)
