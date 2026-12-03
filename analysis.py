# ChatGPT-assisted starter code: verify and acknowledge in your report.
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
cols=['age','sex','on thyroxine','query on thyroxine','on antithyroid medication','sick','pregnant','thyroid surgery','I131 treatment','query hypothyroid','query hyperthyroid','lithium','goitre','tumor','hypopituitary','psych','TSH measured','TSH','T3 measured','T3','TT4 measured','TT4','T4U measured','T4U','FTI measured','FTI','TBG measured','TBG','referral source','label']
num=['age','TSH','T3','TT4','T4U','FTI']
def load(name):
    d=pd.read_csv(ROOT/'data'/name,header=None,names=cols,na_values='?')
    d[['diagnosis','id']]=d.pop('label').str.split('|',regex=False,expand=True)
    d['diagnosis']=d.diagnosis.str.rstrip('.')
    d['target']=(d.diagnosis!='negative').astype(int)
    d.loc[~d.age.between(0,120),'age']=float('nan')
    return d

def main():
    train,test=load('allhypo.data'),load('allhypo.test')
    print(train.diagnosis.value_counts(),test.diagnosis.value_counts(),sep='\n')
    print('ID overlap',len(set(train.id)&set(test.id)))
    assert not set(train.id)&set(test.id)
    train.isna().sum().to_csv(OUT/'missing.csv')
    train[num].describe().to_csv(OUT/'summary.csv')
    train.diagnosis.value_counts().plot.bar(); plt.ylabel('Training records'); plt.title('Diagnosis distribution'); plt.tight_layout(); plt.savefig(OUT/'classes.png'); plt.close()
    train[num].hist(figsize=(10,6),bins=30); plt.tight_layout(); plt.savefig(OUT/'histograms.png'); plt.close()
    drop=['diagnosis','id','target','TBG','TBG measured']
    X=train.drop(columns=drop); Z=test.drop(columns=drop); y=train.target; w=test.target
    print('Exact feature overlap',len(pd.merge(X.drop_duplicates(),Z.drop_duplicates())))
    # Exclude matching feature patterns from the held-out evaluation.
    overlap=Z.merge(X.drop_duplicates().assign(_match=True),how='left',on=list(X))['_match'].notna().to_numpy()
    print('Excluded test rows',overlap.sum())
    Z=Z.loc[~overlap]; w=w.loc[~overlap]
    cat=[c for c in X if c not in num]
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    models={'Dummy':(DummyClassifier(strategy='most_frequent'),{}),'Logistic':(LogisticRegression(max_iter=2000),{'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}),'Forest':(RandomForestClassifier(n_estimators=60,random_state=42,n_jobs=1),{'model__max_depth':[5,12,None],'model__class_weight':[None,'balanced']}),'SVM':(SVC(),{'model__C':[1,10],'model__class_weight':[None,'balanced']})}
    rows=[]; fitted={}
    for name,(model,grid) in models.items():
        p=Pipeline([('pre',pre),('model',model)])
        for stage,params in [('default',{}),('tuned',grid)] if grid else [('default',{})]:
            search=GridSearchCV(p,params,cv=cv,scoring='f1',n_jobs=2); search.fit(X,y)
            fitted[name,stage]=search.best_estimator_
            print(name,stage,search.best_params_,search.best_score_,flush=True)
            for split,a,b in [('train',X,y),('test',Z,w)]:
                pred=search.predict(a)
                rows.append(dict(model=name,stage=stage,split=split,cv_f1=search.best_score_,accuracy=accuracy_score(b,pred),precision=precision_score(b,pred,zero_division=0),recall=recall_score(b,pred,zero_division=0),f1=f1_score(b,pred,zero_division=0),parameters=str(search.best_params_)))
                if split=='test':
                    ConfusionMatrixDisplay.from_predictions(b,pred,display_labels=['Negative','Hypothyroid']); plt.title(name+' '+stage); plt.tight_layout(); plt.savefig(OUT/f'{name}_{stage}_cm.png'); plt.close()
    r=pd.DataFrame(rows); r.to_csv(OUT/'metrics.csv',index=False)
    best=r[r.split=='train'].sort_values('cv_f1',ascending=False).iloc[0]; print('CV selected',best.model,best.stage)
    r[r.split=='test'].set_index(['model','stage'])[['precision','recall','f1']].plot.bar(figsize=(10,5)); plt.ylim(0,1); plt.ylabel('Score'); plt.tight_layout(); plt.savefig(OUT/'comparison.png'); plt.close()
    imp=permutation_importance(fitted[best.model,best.stage],Z,w,scoring='f1',n_repeats=3,random_state=42); pd.Series(imp.importances_mean,index=X.columns).sort_values(ascending=False).to_csv(OUT/'importance.csv')
    print(r.to_string(index=False))
if __name__=='__main__': main()
