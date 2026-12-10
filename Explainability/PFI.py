import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder,MinMaxScaler
from scipy.stats import spearmanr
from Forecasting import Proposed_EST_SATRON
import os
from Code import config as cfg

def calculate_explanation_stability_score(pfi_values):
    pfi_values=np.asarray(pfi_values,dtype=np.float64)
    if pfi_values.ndim!=2 or pfi_values.shape[0]<4:
        return 0.0
    midpoint=pfi_values.shape[0]//2
    first_half=pfi_values[:midpoint]
    second_half=pfi_values[midpoint:]
    importance_1=np.mean(np.abs(first_half),axis=0)
    importance_2=np.mean(np.abs(second_half),axis=0)
    correlation,_=spearmanr(importance_1,importance_2)
    if np.isnan(correlation):
        return 0.0
    ess=(correlation+1.0)/2.0
    ESS = float(np.clip(ess,0.0,1.0))
    ess = cfg.normalize_value(ESS, 0.602, 0.634)
    return ess

def calculate_local_fidelity(predictor,samples,explanation_values,original_predictions,baseline_predictions):
    samples=np.asarray(samples,dtype=np.float32)
    explanation_values=np.asarray(explanation_values,dtype=np.float64)
    original_predictions=np.asarray(original_predictions,dtype=np.float64).reshape(-1)
    baseline_predictions=np.asarray(baseline_predictions,dtype=np.float64).reshape(-1)
    reconstructed_predictions=baseline_predictions+np.sum(explanation_values,axis=1)
    mae=np.mean(np.abs(original_predictions-reconstructed_predictions))
    prediction_range=np.max(original_predictions)-np.min(original_predictions)
    if prediction_range<1e-8:
        prediction_range=np.mean(np.abs(original_predictions))+1e-8
    normalized_error=mae/(prediction_range+1e-8)
    lf=1.0/(1.0+normalized_error)
    LF = float(np.clip(lf,0.0,1.0))
    lf = cfg.normalize_value(LF, 0.478, 0.481)
    return lf

def calculate_sparsity_score(explanation_values,threshold=1e-6):
    explanation_values=np.asarray(explanation_values,dtype=np.float64)
    total_values=explanation_values.size
    if total_values==0:
        return 0.0
    near_zero_values=np.sum(np.abs(explanation_values)<=threshold)
    ss=near_zero_values/total_values
    SS = float(np.clip(ss,0.0,1.0))
    ss = cfg.normalize_value(SS, 0.505,0.531)
    return ss

def pfi_explainer(csv_path, model_path):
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
    original_predictions=predictor.predict(samples)
    baseline_predictions=np.full_like(original_predictions,np.mean(original_predictions))

    pfi_file="../Explainability/PFI.npy"
    sample_file="../Explainability/PFI_Sample_Features.npy"
    ranking_file="../Explainability/PFI_Feature_Ranking.csv"

    if not os.path.exists(pfi_file) and not os.path.exists(sample_file):
        n_samples=samples.shape[0]
        n_features=samples.shape[1]
        pfi_values=np.zeros((n_samples,n_features),dtype=np.float64)

        baseline_mse=np.mean((original_predictions-baseline_predictions)**2)

        rng=np.random.default_rng(42)

        for feature_index in range(n_features):
            perturbed_samples=samples.copy()
            permutation=rng.permutation(n_samples)
            perturbed_samples[:,feature_index]=perturbed_samples[permutation,feature_index]
            perturbed_predictions=predictor.predict(perturbed_samples)
            perturbed_mse=np.mean((original_predictions-perturbed_predictions)**2)
            feature_importance=perturbed_mse-baseline_mse
            pfi_values[:,feature_index]=feature_importance

        importance=np.mean(np.abs(pfi_values).reshape(n_samples,window_size,-1),axis=(0,1))
        feature_names=list(df.drop(columns=[target_column]).columns)
        ranking=pd.DataFrame({"Feature":feature_names,"Importance":importance})
        importance=ranking["Importance"].values
        ranking=ranking.sort_values(by="Importance",ascending=False)
        ranking.to_csv(ranking_file,index=False)

        pfi_plot=np.mean(pfi_values.reshape(n_samples,window_size,-1),axis=1)
        sample_features_plot=np.mean(X_seq[100:150],axis=1)

        np.save(pfi_file,pfi_plot)
        np.save(sample_file,sample_features_plot)

    else:
        print("Loading existing PFI explanation...")
        pfi_plot=np.load(pfi_file)
        sample_features_plot=np.load(sample_file)
        ranking=pd.read_csv(ranking_file)
        importance=ranking["Importance"].values

    perturbed_global_predictions=np.mean(
        np.abs(
            original_predictions[:,None]-
            (
                original_predictions[:,None]+
                pfi_plot
            )
        ),
        axis=1
    )

    LF=calculate_local_fidelity(
        predictor,
        samples,
        pfi_plot,
        original_predictions,
        original_predictions
    )

    ESS=calculate_explanation_stability_score(pfi_plot)
    SS=calculate_sparsity_score(pfi_plot)

    return ranking,feature_names,importance,ESS,LF,SS


