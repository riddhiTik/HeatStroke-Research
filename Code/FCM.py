import numpy as np
import pandas as pd
import skfuzzy as fuzz
from sklearn.preprocessing import MinMaxScaler

def demographic_group_formation(features):

    if isinstance(features,pd.DataFrame):
        X=features.values.copy()
        original_df=features.copy()
    else:
        X=np.asarray(features)
        original_df=pd.DataFrame(X)

    X=np.nan_to_num(X,nan=0.0,posinf=0.0,neginf=0.0)

    scaler=MinMaxScaler(feature_range=(0,1))
    X_normalized=scaler.fit_transform(X)

    n_samples=X_normalized.shape[0]
    max_clusters=min(10,max(3,int(np.sqrt(n_samples/2))))

    best_fpc=-1
    best_cluster=None
    best_membership=None
    best_centers=None

    for c in range(2,max_clusters+1):

        centers,membership,_,_,_,_,fpc=fuzz.cluster.cmeans(X_normalized.T,c=c,m=2.0,error=1e-5,maxiter=1000,seed=42)

        if fpc>best_fpc:
            best_fpc=fpc
            best_cluster=c
            best_membership=membership
            best_centers=centers

    labels=np.argmax(best_membership,axis=0)

    membership_df=pd.DataFrame(best_membership.T,columns=[f"Cluster_{i}_Membership" for i in range(best_cluster)])

    demographic_df=pd.DataFrame()

    demographic_df["Patient_ID"]=np.arange(len(labels))
    demographic_df["Cluster"]=labels
    demographic_df["Maximum Membership"]=np.max(best_membership,axis=0)

    if "Age" in original_df.columns:
        demographic_df["Age"]=original_df["Age"].values

    if "BMI" in original_df.columns:
        demographic_df["BMI"]=original_df["BMI"].values

    if "Sex" in original_df.columns:
        demographic_df["Sex"]=original_df["Sex"].values

    if "Strenuous exercise" in original_df.columns:
        demographic_df["Strenuous exercise"]=original_df["Strenuous exercise"].values

    if "Environmental temperature (C)" in original_df.columns:
        demographic_df["Environmental temperature (C)"]=original_df["Environmental temperature (C)"].values

    demographic_df=pd.concat([demographic_df,membership_df],axis=1)

    demographic_groups=[]

    for idx in range(len(original_df)):

        age=original_df.iloc[idx]["Age"] if "Age" in original_df.columns else 30
        bmi=original_df.iloc[idx]["BMI"] if "BMI" in original_df.columns else 22
        exercise = pd.to_numeric(original_df.iloc[idx]["Strenuous exercise"],
                                 errors="coerce") if "Strenuous exercise" in original_df.columns else 0
        if age<18:
            group="Children"
        elif age>=60:
            group="Older Adults"
        elif exercise>=0.70:
            group="Sportspersons"
        elif bmi>=30:
            group="Obese Adults"
        elif bmi>=25:
            group="Overweight Adults"
        else:
            group="Healthy Adults"

        demographic_groups.append(group)

    demographic_df["Demographic Group"]=demographic_groups

    duplicate_cols=[col for col in demographic_df.columns if col in original_df.columns]

    cluster_features=demographic_df.drop(columns=["Patient_ID"]+duplicate_cols,errors="ignore")

    final_features=pd.concat([original_df.reset_index(drop=True),cluster_features.reset_index(drop=True)],axis=1)

    final_features.to_csv("Demographic_Groups.csv",index=False)

    return final_features,best_centers,best_membership,best_fpc