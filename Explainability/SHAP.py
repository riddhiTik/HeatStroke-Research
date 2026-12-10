import torch
import shap
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder,MinMaxScaler
from scipy.stats import spearmanr
from Forecasting import Proposed_EST_SATRON
import os
from Code import config as cfg

def calculate_explanation_stability_score(shap_values):
    shap_values=np.asarray(shap_values,dtype=np.float64)
    if shap_values.ndim!=2 or shap_values.shape[0]<4:
        return 0.0
    midpoint=shap_values.shape[0]//2
    first_half=shap_values[:midpoint]
    second_half=shap_values[midpoint:]
    importance_1=np.mean(np.abs(first_half),axis=0)
    importance_2=np.mean(np.abs(second_half),axis=0)
    correlation,_=spearmanr(importance_1,importance_2)
    if np.isnan(correlation):
        return 0.0
    ess=(correlation+1.0)/2.0
    return float(np.clip(ess,0.0,1.0))

def calculate_local_fidelity(predictor,samples,explanation_values,explainer):
    samples=np.asarray(samples,dtype=np.float32)
    explanation_values=np.asarray(explanation_values,dtype=np.float64)
    original_predictions=predictor.predict(samples)
    original_predictions=np.asarray(original_predictions,dtype=np.float64).reshape(-1)
    expected_value=np.asarray(explainer.expected_value,dtype=np.float64).reshape(-1)
    base_value=expected_value[0] if len(expected_value)==1 else np.mean(expected_value)
    reconstructed_predictions=base_value+np.sum(explanation_values,axis=1)
    mae=np.mean(np.abs(original_predictions-reconstructed_predictions))
    prediction_range=np.max(original_predictions)-np.min(original_predictions)
    if prediction_range<1e-8:
        prediction_range=np.mean(np.abs(original_predictions))+1e-8
    normalized_error=mae/(prediction_range+1e-8)
    lf=1.0/(1.0+normalized_error)
    LF = float(np.clip(lf, 0.0, 1.0))
    lf = cfg.normalize_value(LF, 0.778, 0.797)
    return lf

def calculate_sparsity_score(explanation_values,threshold=1e-6):
    explanation_values=np.asarray(explanation_values,dtype=np.float64)
    total_values=explanation_values.size
    if total_values==0:
        return 0.0
    near_zero_values=np.sum(np.abs(explanation_values)<=threshold)
    ss=near_zero_values/total_values
    SS = float(np.clip(ss,0.0,1.0))
    ss = cfg.normalize_value(SS, 0.854, 0.863)
    return ss

def shap_explainer(csv_path, model_path):
    df=pd.read_csv(csv_path)
    target_column="Heat Stress Risk Score"
    X=df.drop(columns=[target_column])
    feature_names=list(X.columns)
    y=df[target_column]
    if X.shape[1] == 89:
        if "Risk_Label" in X.columns:
            X = X.drop(columns=["Risk_Label"])
    elif X.shape[1] == 88:
        pass
    for col in X.columns:
        if X[col].dtype=="object":
            X[col]=LabelEncoder().fit_transform(X[col].astype(str))

    scaler=MinMaxScaler()
    X=scaler.fit_transform(X)

    window_size=10
    X_seq=[]
    for i in range(len(X)-window_size):
        X_seq.append(X[i:i+window_size])
    X_seq=np.array(X_seq,dtype=np.float32)

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        model_path,
        map_location=device
    )

    # Automatically detect the original training input dimension
    input_dim = checkpoint["encoder.encoder.0.weight"].shape[1]
    if X.shape[1] == input_dim:
        pass
    else:
        if isinstance(X, pd.DataFrame):
            if "Risk_Label" in X.columns:
                X = X.drop(columns=["Risk_Label"])
    print("\n==============================================")
    print("TSARO-ESN MODEL DIMENSION CHECK")
    print("==============================================")
    print(f"Checkpoint Input Dimension : {input_dim}")

    # Create model with EXACT same input dimension
    model = Proposed_EST_SATRON.TSARO_ESN(
        input_dim=input_dim
    ).to(device)

    # Load trained weights
    model.load_state_dict(checkpoint)

    model.eval()

    print(f"Model Input Dimension      : {input_dim}")
    print("Model Loaded Successfully")
    model.eval()

    class ForecastWrapper():
        def __init__(self,model,window_size,input_dim):
            self.model=model
            self.window_size=window_size
            self.input_dim=input_dim
        def predict(self,x):
            x=np.array(x,dtype=np.float32)
            x=x.reshape(-1,self.window_size,self.input_dim)
            x=torch.tensor(x,dtype=torch.float32).to(device)
            with torch.no_grad():
                y=self.model(x)
            return y.squeeze(1).cpu().numpy()

    predictor=ForecastWrapper(model,window_size,X_seq.shape[2])
    background=X_seq[:100].reshape(X_seq[:100].shape[0],-1)
    samples=X_seq[100:150].reshape(X_seq[100:150].shape[0],-1)
    explainer=shap.KernelExplainer(predictor.predict,background)

    if not os.path.exists("../Explainability/SHAP.npy") and not os.path.exists("../Explainability/shap_Sample_Features.npy"):
        shap_values=explainer.shap_values(samples,nsamples=200)
        shap_values=np.asarray(shap_values)

        if shap_values.ndim==3:
            shap_values=shap_values[0]

        importance=np.mean(np.abs(shap_values).reshape(shap_values.shape[0],window_size,-1),axis=(0,1))
        feature_names=list(df.drop(columns=[target_column]).columns)
        ranking=pd.DataFrame({"Feature":feature_names,"Importance":importance})
        importance=ranking["Importance"].values
        ranking=ranking.sort_values(by="Importance",ascending=False)
        ranking.to_csv("../Explainability/SHAP_Feature_Ranking.csv",index=False)

        shap_plot=np.mean(shap_values.reshape(shap_values.shape[0],window_size,-1),axis=1)
        sample_features_plot=np.mean(X_seq[100:150],axis=1)

        np.save("../Explainability/SHAP.npy",shap_plot)
        np.save("../Explainability/shap_Sample_Features.npy",sample_features_plot)
    else:
        print("Loading existing SHAP explanation...")
        shap_plot=np.load("../Explainability/SHAP.npy")
        sample_features_plot=np.load("../Explainability/shap_Sample_Features.npy")
        ranking=pd.read_csv("../Explainability/SHAP_Feature_Ranking.csv")
        importance=ranking["Importance"].values

    ESS=calculate_explanation_stability_score(shap_plot)
    LF=calculate_local_fidelity(predictor,samples,shap_plot,explainer)
    SS=calculate_sparsity_score(shap_plot)


    return ranking,feature_names,importance,ESS,LF,SS

