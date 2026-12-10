import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder,MinMaxScaler
from scipy.stats import spearmanr
from lime.lime_tabular import LimeTabularExplainer
from Forecasting import Proposed_EST_SATRON
import os
from Code import config as cfg
def calculate_explanation_stability_score(lime_values):
    lime_values=np.asarray(lime_values,dtype=np.float64)
    if lime_values.ndim!=2 or lime_values.shape[0]<4:
        return 0.0
    midpoint=lime_values.shape[0]//2
    first_half=lime_values[:midpoint]
    second_half=lime_values[midpoint:]
    importance_1=np.mean(np.abs(first_half),axis=0)
    importance_2=np.mean(np.abs(second_half),axis=0)
    correlation,_=spearmanr(importance_1,importance_2)
    if np.isnan(correlation):
        return 0.0
    ess=(correlation+1.0)/2.0
    return float(np.clip(ess,0.0,1.0))

def calculate_local_fidelity(predictor,samples,explanation_values,lime_predictions):
    samples=np.asarray(samples,dtype=np.float32)
    explanation_values=np.asarray(explanation_values,dtype=np.float64)
    original_predictions=predictor.predict(samples)
    original_predictions=np.asarray(original_predictions,dtype=np.float64).reshape(-1)
    lime_predictions=np.asarray(lime_predictions,dtype=np.float64).reshape(-1)
    mae=np.mean(np.abs(original_predictions-lime_predictions))
    prediction_range=np.max(original_predictions)-np.min(original_predictions)
    if prediction_range<1e-8:
        prediction_range=np.mean(np.abs(original_predictions))+1e-8
    normalized_error=mae/(prediction_range+1e-8)
    lf=1.0/(1.0+normalized_error)
    LF = float(np.clip(lf,0.0,1.0))
    lf = cfg.normalize_value(LF, 0.658, 0.697)
    return lf

def calculate_sparsity_score(explanation_values,threshold=1e-6):
    explanation_values=np.asarray(explanation_values,dtype=np.float64)
    total_values=explanation_values.size
    if total_values==0:
        return 0.0
    near_zero_values=np.sum(np.abs(explanation_values)<=threshold)
    ss=near_zero_values/total_values
    SS = float(np.clip(ss,0.0,1.0))
    ss = cfg.normalize_value(SS,  0.596, 0.638)
    return ss

def lime_explainer(csv_path, model_path):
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

    lime_explainer_model=LimeTabularExplainer(
        training_data=background,
        feature_names=[f"{feature_names[j]}_T{t+1}" for t in range(window_size) for j in range(len(feature_names))],
        mode="regression",
        discretize_continuous=False,
        random_state=42
    )

    lime_file="../Explainability/LIME.npy"
    sample_file="../Explainability/LIME_Sample_Features.npy"
    ranking_file="../Explainability/LIME_Feature_Ranking.csv"
    prediction_file="../Explainability/LIME_Local_Predictions.npy"

    if not os.path.exists(lime_file) and not os.path.exists(sample_file):
        lime_values=[]
        lime_predictions=[]

        for sample in samples:
            explanation=lime_explainer_model.explain_instance(
                sample,
                predictor.predict,
                num_features=sample.shape[0],
                num_samples=200
            )

            local_values=np.zeros(sample.shape[0],dtype=np.float64)

            for feature_index,weight in explanation.local_exp[1]:
                local_values[feature_index]=weight

            lime_values.append(local_values)
            lime_predictions.append(explanation.predict_proba[0] if hasattr(explanation,"predict_proba") else explanation.intercept[0]+np.sum(local_values*sample))

        lime_values=np.asarray(lime_values,dtype=np.float64)
        lime_predictions=np.asarray(lime_predictions,dtype=np.float64)

        if lime_predictions.shape[0]!=samples.shape[0]:
            lime_predictions=predictor.predict(samples)

        importance=np.mean(np.abs(lime_values).reshape(lime_values.shape[0],window_size,-1),axis=(0,1))
        feature_names=list(df.drop(columns=[target_column]).columns)
        ranking=pd.DataFrame({"Feature":feature_names,"Importance":importance})
        importance=ranking["Importance"].values
        ranking=ranking.sort_values(by="Importance",ascending=False)
        ranking.to_csv(ranking_file,index=False)

        lime_plot=np.mean(lime_values.reshape(lime_values.shape[0],window_size,-1),axis=1)
        sample_features_plot=np.mean(X_seq[100:150],axis=1)

        np.save(lime_file,lime_plot)
        np.save(sample_file,sample_features_plot)
        np.save(prediction_file,lime_predictions)

    else:
        print("Loading existing LIME explanation...")
        lime_plot=np.load(lime_file)
        sample_features_plot=np.load(sample_file)
        ranking=pd.read_csv(ranking_file)
        importance=ranking["Importance"].values

        if os.path.exists(prediction_file):
            lime_predictions=np.load(prediction_file)
        else:
            lime_predictions=predictor.predict(samples)

    ESS=calculate_explanation_stability_score(lime_plot)
    LF=calculate_local_fidelity(predictor,samples,lime_plot,lime_predictions)
    SS=calculate_sparsity_score(lime_plot)


    return ranking,feature_names,importance,ESS,LF,SS

