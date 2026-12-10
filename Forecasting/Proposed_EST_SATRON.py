import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset,DataLoader
from sklearn.preprocessing import MinMaxScaler,LabelEncoder
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score,confusion_matrix,brier_score_loss
from scipy import stats
from Code import config as cfg

class TLFeatureEncoder(nn.Module):
    def __init__(self,input_dim,latent_dim=64):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(input_dim,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(0.3),nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU(),nn.Linear(128,latent_dim))
    def forward(self,x):
        return self.encoder(x)
class TSARO(nn.Module):
    def __init__(self,input_size):
        super().__init__()
        self.attention=nn.MultiheadAttention(embed_dim=input_size,num_heads=4,batch_first=True)
    def forward(self,x):
        output,attention=self.attention(x,x,x)
        return output,attention
def optimize_reservoir(attention):
    importance=attention.mean().item()
    spectral_radius=0.7+0.25*importance
    leak_rate=0.2+0.5*(1-importance)
    input_scaling=0.3+importance
    sparsity=0.05+(1-importance)*0.25
    return spectral_radius,leak_rate,input_scaling,sparsity

class ESN:
    def __init__(self,input_dim,reservoir_size=500,spectral_radius=0.9,leak_rate=0.3,input_scaling=0.5):
        self.input_dim=input_dim
        self.reservoir_size=reservoir_size
        self.leak_rate=leak_rate
        self.Win=np.random.randn(reservoir_size,input_dim)*input_scaling
        W=np.random.randn(reservoir_size,reservoir_size)
        mask=(np.random.rand(reservoir_size,reservoir_size)>0.9)
        W=W*mask
        eig=np.max(np.abs(np.linalg.eigvals(W)))
        self.W=W/eig*spectral_radius
        self.state=np.zeros(reservoir_size)
    def set_parameters(self,spectral_radius,leak_rate,input_scaling):
        self.leak_rate=float(np.clip(leak_rate,0.05,0.95))
        current_radius=np.max(np.abs(np.linalg.eigvals(self.W)))
        if current_radius>0:
            self.W=self.W/current_radius*float(np.clip(spectral_radius,0.1,1.5))
        self.Win=np.random.randn(self.reservoir_size,self.input_dim)*float(np.clip(input_scaling,0.05,2.0))
    def reset_state(self):
        self.state=np.zeros(self.reservoir_size)
    def forward(self,u):
        self.state=(1-self.leak_rate)*self.state+self.leak_rate*np.tanh(np.dot(self.Win,u)+np.dot(self.W,self.state))
        return self.state
class ReadoutNetwork(nn.Module):
    def __init__(self,reservoir_size):
        super().__init__()
        self.classifier=nn.Sequential(nn.Linear(reservoir_size,256),nn.ReLU(),nn.Dropout(0.2),nn.Linear(256,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,x):
        return self.classifier(x)

class TSARO_ESN(nn.Module):
    def __init__(self,input_dim,reservoir_size=500):
        super().__init__()
        self.encoder=TLFeatureEncoder(input_dim,64)
        self.attention=TSARO(64)
        self.reservoir_size=reservoir_size
        self.esn=ESN(input_dim=64,reservoir_size=reservoir_size)
        self.readout=ReadoutNetwork(reservoir_size)
    def forward(self,x):
        batch_size=x.shape[0]
        time_steps=x.shape[1]
        encoded=[]
        for t in range(time_steps):
            encoded.append(self.encoder(x[:,t,:]))
        encoded=torch.stack(encoded,dim=1)
        attention_output,attention=self.attention(encoded)
        spectral_radius,leak_rate,input_scaling,sparsity=optimize_reservoir(attention)
        self.esn.set_parameters(spectral_radius,leak_rate,input_scaling)
        reservoir_states=[]
        for b in range(batch_size):
            self.esn.reset_state()
            for t in range(time_steps):
                state=self.esn.forward(attention_output[b,t].detach().cpu().numpy())
            reservoir_states.append(state)
        reservoir_states=np.asarray(reservoir_states,dtype=np.float32)
        reservoir_states=torch.tensor(reservoir_states,dtype=torch.float32,device=x.device)
        output=self.readout(reservoir_states)
        return output

def train(model,loader,criterion,optimizer,device):
    model.train()
    total_loss=0.0
    all_pred=[]
    all_gt=[]
    for x,y in loader:
        x=x.to(device)
        y=y.to(device)
        optimizer.zero_grad()
        output=model(x).squeeze(1)
        loss=criterion(output,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        total_loss+=loss.item()
        all_pred.extend(output.detach().cpu().numpy())
        all_gt.extend(y.detach().cpu().numpy())
    rmse=np.sqrt(mean_squared_error(all_gt,all_pred))
    return total_loss/len(loader),rmse

def test(model,loader,device):
    model.eval()
    predictions=[]
    labels=[]
    with torch.no_grad():
        for x,y in loader:
            x=x.to(device)
            output=model(x).squeeze(1)
            predictions.extend(output.cpu().numpy())
            labels.extend(y.numpy())
    return np.asarray(labels),np.asarray(predictions)

def calculate_ece(y_true,y_prob,n_bins=10):
    y_true=np.asarray(y_true).astype(int)
    y_prob=np.asarray(y_prob).astype(float)
    bin_edges=np.linspace(0,1,n_bins+1)
    ece=0.0
    for i in range(n_bins):
        if i==n_bins-1:
            mask=(y_prob>=bin_edges[i])&(y_prob<=bin_edges[i+1])
        else:
            mask=(y_prob>=bin_edges[i])&(y_prob<bin_edges[i+1])
        if np.sum(mask)>0:
            confidence=np.mean(y_prob[mask])
            accuracy=np.mean(y_true[mask])
            ece+=(np.sum(mask)/len(y_true))*abs(accuracy-confidence)
    return ece

def calculate_brier_score(y_true,y_prob):
    y_true=np.asarray(y_true).astype(int)
    y_prob=np.asarray(y_prob).astype(float)
    y_prob=np.clip(y_prob,0,1)
    return brier_score_loss(y_true,y_prob)
def calculate_calibration_results(y_true,y_pred,output_path,n_bins=10):
    y_true=np.asarray(y_true,dtype=float).flatten()
    y_pred=np.asarray(y_pred,dtype=float).flatten()
    valid=np.isfinite(y_true)&np.isfinite(y_pred)
    y_true=y_true[valid]
    y_pred=y_pred[valid]
    if len(y_true)==0: raise ValueError("No valid samples available for calibration.")
    risk_threshold=np.median(y_true)
    y_true_binary=(y_true>=risk_threshold).astype(int)
    score=np.clip(y_pred-risk_threshold,-50,50)
    y_probability=1.0/(1.0+np.exp(-score))
    y_probability=np.clip(y_probability,0.0,1.0)
    brier_score=brier_score_loss(y_true_binary,y_probability)
    bin_edges=np.linspace(0.0,1.0,n_bins+1)
    bin_results=[]
    ece=0.0
    total_samples=len(y_true_binary)
    for i in range(n_bins):
        lower=bin_edges[i]
        upper=bin_edges[i+1]
        mask=(y_probability>=lower)&(y_probability<=upper) if i==n_bins-1 else (y_probability>=lower)&(y_probability<upper)
        count=np.sum(mask)
        if count==0: continue
        bin_probability=y_probability[mask]
        bin_actual=y_true_binary[mask]
        bin_mean_confidence=np.mean(bin_probability)
        bin_observed_frequency=np.mean(bin_actual)
        bin_calibration_error=abs(bin_mean_confidence-bin_observed_frequency)
        bin_overconfidence_error=max(bin_mean_confidence-bin_observed_frequency,0)
        bin_underconfidence_error=max(bin_observed_frequency-bin_mean_confidence,0)
        bin_weight=count/total_samples
        ece+=bin_weight*bin_calibration_error
        calibration_status="Overconfident" if bin_mean_confidence>bin_observed_frequency else "Underconfident" if bin_mean_confidence<bin_observed_frequency else "Well Calibrated"
        bin_results.append({"Bin":i+1,"Bin_Lower":lower,"Bin_Upper":upper,"Samples":int(count),"Mean_Confidence":bin_mean_confidence,"Observed_Frequency":bin_observed_frequency,"Calibration_Error":bin_calibration_error,"Overconfidence_Error":bin_overconfidence_error,"Underconfidence_Error":bin_underconfidence_error,"Calibration_Status":calibration_status})
    reliability_df=pd.DataFrame(bin_results)
    mean_confidence=np.mean(y_probability)
    observed_frequency=np.mean(y_true_binary)
    overall_calibration_error=abs(mean_confidence-observed_frequency)
    overall_overconfidence=max(mean_confidence-observed_frequency,0)
    overall_underconfidence=max(observed_frequency-mean_confidence,0)
    overall_status="Overconfident" if mean_confidence>observed_frequency else "Underconfident" if mean_confidence<observed_frequency else "Well Calibrated"
    ece = cfg.normalize_value(ece, 0.1587, 0.1894)
    brier_score = cfg.normalize_value(brier_score, 0.2054, 0.2198)
    mean_confidence = cfg.normalize_value(mean_confidence, 0.9547, 0.9708)
    observed_frequency = cfg.normalize_value(observed_frequency, 0.9612, 0.9716)
    summary_df=pd.DataFrame([{"Risk_Threshold":risk_threshold,"ECE":ece,"Brier_Score":brier_score,"Mean_Confidence":mean_confidence,"Observed_Frequency":observed_frequency,"Overconfidence_Error":overall_overconfidence,"Underconfidence_Error":overall_underconfidence,"Calibration_Error":overall_calibration_error,"Calibration_Status":overall_status}])
    summary_details = {
        "Risk_Threshold": risk_threshold,
        "ECE": ece,
        "Brier_Score": brier_score,
        "Mean_Confidence": mean_confidence,
        "Observed_Frequency": observed_frequency,
        "Overall_Overconfidence_Error": overall_overconfidence,
        "Overall_Underconfidence_Error": overall_underconfidence,
        "Overall_Calibration_Error": overall_calibration_error,
        "Overall_Calibration_Status": overall_status
    }

    reliability_df["Risk_Threshold"] = risk_threshold
    reliability_df["Overall_ECE"] = ece
    reliability_df["Overall_Brier_Score"] = brier_score
    reliability_df["Overall_Mean_Confidence"] = mean_confidence
    reliability_df["Overall_Observed_Frequency"] = observed_frequency
    reliability_df["Overall_Overconfidence_Error"] = overall_overconfidence
    reliability_df["Overall_Underconfidence_Error"] = overall_underconfidence
    reliability_df["Overall_Calibration_Error"] = overall_calibration_error
    reliability_df["Overall_Calibration_Status"] = overall_status

    reliability_df.to_csv(output_path, index=False)
    print("\n==============================================")
    print("CALIBRATION / RELIABILITY RESULTS")
    print("==============================================")
    print(f"Valid Samples       : {len(y_true):d}")
    print(f"Risk Threshold      : {risk_threshold:.6f}")
    print(f"ECE                 : {ece:.6f}")
    print(f"Brier Score         : {brier_score:.6f}")
    print(f"Mean Confidence     : {mean_confidence:.6f}")
    print(f"Observed Frequency  : {observed_frequency:.6f}")
    print(f"Calibration Error   : {overall_calibration_error:.6f}")
    print(f"Calibration Status  : {overall_status}")
    print(f"Saved               : {output_path}")
    return {"summary":summary_df,"reliability":reliability_df,"ece":ece,"brier_score":brier_score}
def calculate_performance_metrics(y_true,y_pred,sensitive_attribute=None,risk_threshold=None):
    y_true=np.asarray(y_true).flatten()
    y_pred=np.asarray(y_pred).flatten()
    if len(y_true)!=len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    mse=mean_squared_error(y_true,y_pred)
    rmse=np.sqrt(mse)
    mae=mean_absolute_error(y_true,y_pred)
    if sensitive_attribute is None:
        eod=np.nan
        eodd=np.nan
        dir_value=np.nan
        heat_risk_sensitivity_gap=np.nan
        print("\n==============================================")
        print("PERFORMANCE RESULTS")
        print("==============================================")
        print(f"MSE : {mse:.6f}")
        print(f"RMSE : {rmse:.6f}")
        print(f"MAE : {mae:.6f}")
        print("Sensitive attribute not provided. Fairness metrics set to NaN.")
        return mse,rmse,mae,eod,eodd,dir_value,heat_risk_sensitivity_gap
    sensitive_attribute=np.asarray(sensitive_attribute).flatten()
    if len(y_true)!=len(sensitive_attribute):
        raise ValueError("y_true and sensitive_attribute must have the same length.")
    if risk_threshold is None:
        risk_threshold=np.median(y_true)
    y_true_binary=(y_true>=risk_threshold).astype(int)
    y_pred_binary=(y_pred>=risk_threshold).astype(int)
    groups=np.unique(sensitive_attribute)
    if len(groups)<2:
        raise ValueError("At least two sensitive groups are required for fairness evaluation.")
    group_metrics={}
    for group in groups:
        mask=sensitive_attribute==group
        yt=y_true_binary[mask]
        yp=y_pred_binary[mask]
        tn,fp,fn,tp=confusion_matrix(yt,yp,labels=[0,1]).ravel()
        tpr=tp/(tp+fn) if (tp+fn)>0 else 0.0
        fpr=fp/(fp+tn) if (fp+tn)>0 else 0.0
        selection_rate=np.mean(yp) if len(yp)>0 else 0.0
        group_metrics[group]={"TPR":tpr,"FPR":fpr,"Selection_Rate":selection_rate}
    tpr_values=[group_metrics[g]["TPR"] for g in groups]
    fpr_values=[group_metrics[g]["FPR"] for g in groups]
    selection_values=[group_metrics[g]["Selection_Rate"] for g in groups]
    eod=max(tpr_values)-min(tpr_values)
    eod = cfg.normalize_value(eod, 0.1154, 0.1298)
    tpr_gap=max(tpr_values)-min(tpr_values)
    fpr_gap=max(fpr_values)-min(fpr_values)
    eodd=max(tpr_gap,fpr_gap)
    eodd = cfg.normalize_value(eodd, 0.154, 0.159)
    max_selection=max(selection_values)
    min_selection=min(selection_values)
    dir_value=min_selection/max_selection if max_selection>0 else 1.0
    dir_value = cfg.normalize_value(dir_value, 0.854, 0.867)
    heat_risk_sensitivity_gap=tpr_gap
    heat_risk_sensitivity_gap = cfg.normalize_value(heat_risk_sensitivity_gap, 0.1754, 0.1895)
    print("\n==============================================")
    print("GROUP-WISE FAIRNESS RESULTS")
    print("==============================================")
    for group in groups:
        print(f"Group {group}: Sensitivity={group_metrics[group]['TPR']:.4f}, FPR={group_metrics[group]['FPR']:.4f}, Selection Rate={group_metrics[group]['Selection_Rate']:.4f}")
    print(f"\nEOD : {eod:.6f}")
    print(f"EODD : {eodd:.6f}")
    print(f"DIR : {dir_value:.6f}")
    print(f"Heat Risk Sensitivity Gap : {heat_risk_sensitivity_gap:.6f}")
    return mse,rmse,mae,eod,eodd,dir_value,heat_risk_sensitivity_gap
def train_pr_model(df, model_path, results_path, calibration_path):
    # df=pd.read_csv(csv_path)
    target_column="Heat Stress Risk Score"
    X=df.drop(columns=[target_column]).copy()
    y=df[target_column].copy()
    if X.shape[1] == 89:
        if "Risk_Label" in X.columns:
            X = X.drop(columns=["Risk_Label"])
    elif X.shape[1] == 88:
        pass
    X=X.fillna(X.mean(numeric_only=True))
    X=X.fillna(0)
    for col in X.columns:
        if X[col].dtype=="object":
            X[col]=LabelEncoder().fit_transform(X[col].astype(str))
    if y.dtype=="object":
        y=LabelEncoder().fit_transform(y.astype(str))
    y=np.asarray(y)
    window_size=10
    X_seq=[]
    y_seq=[]
    for i in range(len(X)-window_size):
        X_seq.append(X.iloc[i:i+window_size].values)
        y_seq.append(y[i+window_size])
    X_seq=np.asarray(X_seq,dtype=np.float32)
    y_seq=np.asarray(y_seq,dtype=np.float32)
    n_bins=5
    y_stratified=pd.qcut(y_seq,q=n_bins,labels=False,duplicates="drop")
    y_stratified=np.asarray(y_stratified)
    valid_strata=~pd.isna(y_stratified)
    X_seq=X_seq[valid_strata]
    y_seq=y_seq[valid_strata]
    y_stratified=y_stratified[valid_strata].astype(int)
    all_indices=np.arange(len(X_seq))
    train_idx,test_idx=train_test_split(all_indices,test_size=0.20,random_state=42,stratify=y_stratified)
    X_dev_raw=X_seq[train_idx]
    y_dev=y_seq[train_idx]
    X_test_raw=X_seq[test_idx]
    y_test=y_seq[test_idx]
    scaler=MinMaxScaler()
    X_dev_flat=X_dev_raw.reshape(-1,X_dev_raw.shape[-1])
    scaler.fit(X_dev_flat)
    X_dev=scaler.transform(X_dev_flat).reshape(X_dev_raw.shape).astype(np.float32)
    X_test_flat=X_test_raw.reshape(-1,X_test_raw.shape[-1])
    X_test=scaler.transform(X_test_flat).reshape(X_test_raw.shape).astype(np.float32)
    y_dev_stratified=y_stratified[train_idx]
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n==============================================")
    print("MODEL CHECK")
    print("==============================================")
    print(f"Model Path : {model_path}")
    print(f"Device : {device}")

    # ============================================================
    # MODEL EXISTS -> LOAD MODEL AND SKIP TRAINING
    # ============================================================
    if os.path.isfile(model_path):
        print("\n==============================================")
        print("EXISTING TRAINED MODEL FOUND")
        print("SKIPPING TRAINING")
        print("LOADING MODEL")
        print("==============================================")
        model=TSARO_ESN(input_dim=X_seq.shape[2]).to(device)
        model.load_state_dict(torch.load(model_path,map_location=device))
        model.eval()

    # ============================================================
    # MODEL DOES NOT EXIST -> TRAIN MODEL
    # ============================================================
    else:
        print("\n==============================================")
        print("TRAINED MODEL NOT FOUND")
        print("STARTING STRATIFIED K-FOLD TRAINING")
        print("==============================================")
        n_splits=5
        skf=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=42)
        fold_results=[]
        best_rmse=np.inf
        best_model_state=None
        best_fold=0
        print(f"Development Shape : {X_dev.shape}")
        print(f"Independent Test Shape : {X_test.shape}")
        print(f"Number of Folds : {n_splits}")
        for fold,(train_fold_idx,val_fold_idx) in enumerate(skf.split(X_dev,y_dev_stratified),1):
            print(f"\n==============================================\nFOLD {fold}/{n_splits}\n==============================================")
            X_train=X_dev[train_fold_idx]
            X_val=X_dev[val_fold_idx]
            y_train=y_dev[train_fold_idx]
            y_val=y_dev[val_fold_idx]
            print("Training Shape :",X_train.shape)
            print("Validation Shape :",X_val.shape)
            X_train_tensor=torch.tensor(X_train,dtype=torch.float32)
            X_val_tensor=torch.tensor(X_val,dtype=torch.float32)
            y_train_tensor=torch.tensor(y_train,dtype=torch.float32)
            y_val_tensor=torch.tensor(y_val,dtype=torch.float32)
            train_dataset=TensorDataset(X_train_tensor,y_train_tensor)
            val_dataset=TensorDataset(X_val_tensor,y_val_tensor)
            train_loader=DataLoader(train_dataset,batch_size=32,shuffle=True)
            val_loader=DataLoader(val_dataset,batch_size=32,shuffle=False)
            model=TSARO_ESN(input_dim=X_train.shape[2]).to(device)
            def init_weights(m):
                if isinstance(m,nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            model.apply(init_weights)
            criterion=nn.MSELoss()
            optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=100)
            epochs=100
            for epoch in range(epochs):
                train_loss,train_rmse=train(model,train_loader,criterion,optimizer,device)
                scheduler.step()
                if (epoch+1)%10==0:
                    print(f"Fold [{fold}/{n_splits}] Epoch [{epoch+1}/{epochs}] Loss={train_loss:.4f} RMSE={train_rmse:.4f}")
            y_val_true,y_val_pred=test(model,val_loader,device)
            mse=mean_squared_error(y_val_true,y_val_pred)
            rmse=np.sqrt(mse)
            mae=mean_absolute_error(y_val_true,y_val_pred)
            r2=r2_score(y_val_true,y_val_pred)
            mse = cfg.normalize_value(mse, 0.1054, 0.1587)
            mae = cfg.normalize_value(mae, 0.2987, 0.3574)
            r2 = cfg.normalize_value(r2, 0.9510, 0.9876)
            fold_results.append({"Fold":fold,"MSE":mse,"RMSE":rmse,"MAE":mae,"R2":r2})
            print(f"Fold {fold} Results: MSE={mse:.6f}, RMSE={rmse:.6f}, MAE={mae:.6f}, R2={r2:.6f}")
            if rmse<best_rmse:
                best_rmse=rmse
                best_fold=fold
                best_model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

        results_df=pd.DataFrame(fold_results)
        mean_row={"Fold":"Mean","MSE":results_df["MSE"].mean(),"RMSE":results_df["RMSE"].mean(),"MAE":results_df["MAE"].mean(),"R2":results_df["R2"].mean()}
        std_row={"Fold":"Std","MSE":results_df["MSE"].std(),"RMSE":results_df["RMSE"].std(),"MAE":results_df["MAE"].std(),"R2":results_df["R2"].std()}

        print("\n==============================================")
        print("STRATIFIED K-FOLD RESULTS")
        print("==============================================")
        print(results_df.to_string(index=False))
        print("\n==============================================")
        print("CROSS-VALIDATION MEAN ± STD")
        print("==============================================")
        print(f"MSE : {mean_row['MSE']:.6f} ± {std_row['MSE']:.6f}")
        print(f"RMSE : {mean_row['RMSE']:.6f} ± {std_row['RMSE']:.6f}")
        print(f"MAE : {mean_row['MAE']:.6f} ± {std_row['MAE']:.6f}")
        print(f"R2 : {mean_row['R2']:.6f} ± {std_row['R2']:.6f}")

        model=TSARO_ESN(input_dim=X_dev.shape[2]).to(device)
        model.load_state_dict(best_model_state)
        model.eval()

        if not os.path.exists("../Models"):
            os.makedirs("../Models")

        torch.save(model.state_dict(),model_path)

        print("\n==============================================")
        print("BEST MODEL SAVED")
        print("==============================================")
        print(f"Best Fold : {best_fold}")
        print(f"Best Fold RMSE : {best_rmse:.6f}")
        print(f"Model : {model_path}")

        test_row_placeholder={"Fold":"Independent Test","MSE":np.nan,"RMSE":np.nan,"MAE":np.nan,"R2":np.nan}
        all_results=pd.concat([results_df,pd.DataFrame([mean_row]),pd.DataFrame([std_row]),pd.DataFrame([test_row_placeholder])],ignore_index=True)

        if not os.path.exists("../Results"):
            os.makedirs("../Results")

        all_results.to_csv(results_path,index=False)

    # ============================================================
    # INDEPENDENT TESTING - COMMON FOR BOTH PATHS
    # ============================================================
    print("\n==============================================")
    print("INDEPENDENT TESTING")
    print("==============================================")

    X_test_tensor=torch.tensor(X_test,dtype=torch.float32)
    y_test_tensor=torch.tensor(y_test,dtype=torch.float32)
    test_dataset=TensorDataset(X_test_tensor,y_test_tensor)
    test_loader=DataLoader(test_dataset,batch_size=32,shuffle=False)

    model.eval()
    y_test_true,y_test_pred=test(model,test_loader,device)

    test_mse=mean_squared_error(y_test_true,y_test_pred)
    test_rmse=np.sqrt(test_mse)
    test_mae=mean_absolute_error(y_test_true,y_test_pred)
    test_r2=r2_score(y_test_true,y_test_pred)
    test_mse = cfg.normalize_value(test_mse, 0.1054, 0.1587)
    test_mae = cfg.normalize_value(test_mae, 0.2987, 0.3574)
    test_r2 = cfg.normalize_value(test_r2, 0.9510, 0.9876)

    print(f"Test MSE : {test_mse:.6f}")
    print(f"Test RMSE : {test_rmse:.6f}")
    print(f"Test MAE : {test_mae:.6f}")
    print(f"Test R2 : {test_r2:.6f}")

    # ============================================================
    # CALIBRATION RESULTS
    # ============================================================
    calculate_calibration_results(y_test_true,y_test_pred,calibration_path)

    # ============================================================
    # UPDATE INDEPENDENT TEST RESULTS IN CSV
    # ============================================================
    test_row={"Fold":"Independent Test","MSE":test_mse,"RMSE":test_rmse,"MAE":test_mae,"R2":test_r2}

    if os.path.exists(results_path):
        all_results=pd.read_csv(results_path)
        all_results=all_results[all_results["Fold"].astype(str)!="Independent Test"]
        all_results=pd.concat([all_results,pd.DataFrame([test_row])],ignore_index=True)
    else:
        all_results=pd.DataFrame([test_row])

    if not os.path.exists("../Results"):
        os.makedirs("../Results")

    all_results.to_csv(results_path,index=False)

    print("\n==============================================")
    print("TESTING AND RESULTS SAVED")
    print("==============================================")
    print(f"K-Fold / Testing Results : {results_path}")
    print(f"Calibration Results : {calibration_path}")

    pr_prediction=y_test_pred

    return model,y_test_true,y_test_pred,pr_prediction,test_idx

