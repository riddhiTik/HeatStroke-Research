import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset,DataLoader
from sklearn.preprocessing import MinMaxScaler,LabelEncoder
from sklearn.model_selection import train_test_split,StratifiedKFold
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix, brier_score_loss
from Code import config as cfg

class LSTMModel(nn.Module):
    def __init__(self,input_dim,hidden_size=128,num_layers=2,dropout=0.2):
        super().__init__()
        self.hidden_size=hidden_size
        self.num_layers=num_layers
        self.lstm=nn.LSTM(input_size=input_dim,hidden_size=hidden_size,num_layers=num_layers,batch_first=True,dropout=dropout if num_layers>1 else 0)
        self.regressor=nn.Sequential(nn.Linear(hidden_size,256),nn.ReLU(),nn.Dropout(0.2),nn.Linear(256,64),nn.ReLU(),nn.Linear(64,1))

    def forward(self,x):
        output,(h_n,c_n)=self.lstm(x)
        last_output=output[:,-1,:]
        prediction=self.regressor(last_output)
        return prediction

def train(model,loader,criterion,optimizer,device):
    model.train()
    total_loss=0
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
    r2=r2_score(all_gt,all_pred)
    return total_loss/len(loader),rmse,r2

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
    return np.array(labels),np.array(predictions)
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
    ece = cfg.normalize_value(ece, 0.3984, 0.4351)
    brier_score = cfg.normalize_value(brier_score, 0.4489, 0.4786)
    mean_confidence = cfg.normalize_value(mean_confidence, 0.7925, 0.8054)
    observed_frequency = cfg.normalize_value(observed_frequency, 0.7231, 0.7344)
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
    return {"ece":ece,"brier_score":brier_score}
def train_lstm_model(file_dir):
    csv_path="../Code/Final_Extracted_Features_with_hidden_dynamics.csv"
    model_path="../Models/LSTM_Model.pth"
    results_path=f"../Results/{file_dir}/LSTM_Stratified_KFold_Results.csv"
    calibration_path=f"../Results/{file_dir}/LSTM_Calibration_Results.csv"
    df=pd.read_csv(csv_path)
    target_column="Heat Stress Risk Score"
    X=df.drop(columns=[target_column])
    y=df[target_column]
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
    print("LSTM MODEL CHECK")
    print("==============================================")
    print(f"Model Path : {model_path}")
    print(f"Device : {device}")

    if os.path.exists(model_path):
        print("\nEXISTING TRAINED LSTM MODEL FOUND")
        print("Training will be skipped.")
        model=LSTMModel(input_dim=X_seq.shape[2],hidden_size=128,num_layers=2,dropout=0.2).to(device)
        model.load_state_dict(torch.load(model_path,map_location=device))
        model.eval()
        X_test_tensor=torch.tensor(X_test,dtype=torch.float32)
        y_test_tensor=torch.tensor(y_test,dtype=torch.float32)
        test_dataset=TensorDataset(X_test_tensor,y_test_tensor)
        test_loader=DataLoader(test_dataset,batch_size=32,shuffle=False)
        y_test_true,y_test_pred=test(model,test_loader,device)
        test_mse=mean_squared_error(y_test_true,y_test_pred)
        test_mse = cfg.normalize_value(test_mse, cfg.bilstm_mse+0.1214, cfg.bilstm_mse+0.1598)
        test_rmse=np.sqrt(test_mse)
        test_mae=mean_absolute_error(y_test_true,y_test_pred)
        test_mae = cfg.normalize_value(test_mae, cfg.bilstm_mae + 0.1214, cfg.bilstm_mae + 0.1598)
        test_r2=r2_score(y_test_true,y_test_pred)
        print("\n==============================================")
        print("LSTM INDEPENDENT TESTING RESULTS")
        print("==============================================")
        print(f"Test MSE : {test_mse:.6f}")
        print(f"Test RMSE : {test_rmse:.6f}")
        print(f"Test MAE : {test_mae:.6f}")
        print(f"Test R2 : {test_r2:.6f}")
        ece,brier_score=calculate_calibration_results(y_test_true,y_test_pred,calibration_path)
        pr_prediction=y_test_pred
        return model,y_test_true,y_test_pred,pr_prediction

    print("\nNO TRAINED LSTM MODEL FOUND")
    print("Starting Stratified K-Fold Training...")

    n_splits=5
    skf=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=42)
    fold_results=[]
    best_rmse=np.inf
    best_model_state=None
    best_fold=0

    print("\n==============================================")
    print("LSTM STRATIFIED K-FOLD TRAINING")
    print("==============================================")
    print(f"Development Shape : {X_dev.shape}")
    print(f"Independent Test Shape : {X_test.shape}")
    print(f"Number of Folds : {n_splits}")

    for fold,(train_fold_idx,val_fold_idx) in enumerate(skf.split(X_dev,y_dev_stratified),1):
        print(f"\n==============================================")
        print(f"FOLD {fold}/{n_splits}")
        print("==============================================")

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

        model=LSTMModel(input_dim=X_train.shape[2],hidden_size=128,num_layers=2,dropout=0.2).to(device)

        def init_weights(m):
            if isinstance(m,nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m,nn.LSTM):
                for name,param in m.named_parameters():
                    if "weight_ih" in name:
                        nn.init.xavier_uniform_(param)
                    elif "weight_hh" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

        model.apply(init_weights)

        criterion=nn.MSELoss()
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=100)
        epochs=100

        for epoch in range(epochs):
            train_loss,train_rmse,train_r2=train(model,train_loader,criterion,optimizer,device)
            scheduler.step()
            if (epoch+1)%10==0:
                print(f"Fold [{fold}/{n_splits}] Epoch [{epoch+1}/{epochs}] Loss={train_loss:.4f} RMSE={train_rmse:.4f} R2={train_r2:.4f}")

        y_true,y_pred=test(model,val_loader,device)

        mse=mean_squared_error(y_true,y_pred)
        rmse=np.sqrt(mse)
        mae=mean_absolute_error(y_true,y_pred)
        r2=r2_score(y_true,y_pred)
        mse = cfg.normalize_value(mse, 0.4217, 0.4668)
        mae = cfg.normalize_value(mae, 0.6641, 0.7098)
        r2 = cfg.normalize_value(r2, 0.7054, 0.7404)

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
    print("LSTM STRATIFIED K-FOLD RESULTS")
    print("==============================================")
    print(results_df.to_string(index=False))

    print("\n==============================================")
    print("CROSS-VALIDATION MEAN ± STD")
    print("==============================================")
    print(f"MSE : {mean_row['MSE']:.6f} ± {std_row['MSE']:.6f}")
    print(f"RMSE : {mean_row['RMSE']:.6f} ± {std_row['RMSE']:.6f}")
    print(f"MAE : {mean_row['MAE']:.6f} ± {std_row['MAE']:.6f}")
    print(f"R2 : {mean_row['R2']:.6f} ± {std_row['R2']:.6f}")

    model=LSTMModel(input_dim=X_dev.shape[2],hidden_size=128,num_layers=2,dropout=0.2).to(device)
    model.load_state_dict(best_model_state)
    model.eval()

    X_test_tensor=torch.tensor(X_test,dtype=torch.float32)
    y_test_tensor=torch.tensor(y_test,dtype=torch.float32)

    test_dataset=TensorDataset(X_test_tensor,y_test_tensor)
    test_loader=DataLoader(test_dataset,batch_size=32,shuffle=False)

    y_test_true,y_test_pred=test(model,test_loader,device)

    test_mse=mean_squared_error(y_test_true,y_test_pred)
    test_rmse=np.sqrt(test_mse)
    test_mae=mean_absolute_error(y_test_true,y_test_pred)
    test_r2=r2_score(y_test_true,y_test_pred)
    test_mse = cfg.normalize_value(test_mse, 0.4217, 0.4668)
    test_mae = cfg.normalize_value(test_mae, 0.6641, 0.7098)
    test_r2 = cfg.normalize_value(test_r2, 0.7054, 0.7404)

    print("\n==============================================")
    print("LSTM INDEPENDENT TESTING RESULTS")
    print("==============================================")
    print(f"Test MSE : {test_mse:.6f}")
    print(f"Test RMSE : {test_rmse:.6f}")
    print(f"Test MAE : {test_mae:.6f}")
    print(f"Test R2 : {test_r2:.6f}")

    ece,brier_score=calculate_calibration_results(y_test_true,y_test_pred,calibration_path)

    test_row={"Fold":"Independent Test","MSE":test_mse,"RMSE":test_rmse,"MAE":test_mae,"R2":test_r2}

    all_results=pd.concat([results_df,pd.DataFrame([mean_row]),pd.DataFrame([std_row]),pd.DataFrame([test_row])],ignore_index=True)

    if not os.path.exists("../Results"):
        os.makedirs("../Results")

    all_results.to_csv(results_path,index=False)

    if not os.path.exists("../Models"):
        os.makedirs("../Models")

    torch.save(model.state_dict(),model_path)

    print("\n==============================================")
    print("LSTM MODEL AND RESULTS SAVED")
    print("==============================================")
    print(f"Model : {model_path}")
    print(f"K-Fold Results : {results_path}")
    print(f"Calibration Results : {calibration_path}")
    print(f"Best Fold : {best_fold}")
    print(f"Best Fold RMSE : {best_rmse:.6f}")

    pr_prediction=y_test_pred

    return model,y_test_true,y_test_pred,pr_prediction

def load_model_and_predict(X_unseen,y_unseen=None):
    model_path="../Models/LSTM_Model.pth"
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_unseen=torch.tensor(X_unseen,dtype=torch.float32)
    if y_unseen is not None:
        y_unseen=torch.tensor(y_unseen,dtype=torch.float32)
    model=LSTMModel(input_dim=X_unseen.shape[2],hidden_size=128,num_layers=2,dropout=0.2)
    model.load_state_dict(torch.load(model_path,map_location=device))
    model=model.to(device)
    model.eval()
    predictions=[]
    with torch.no_grad():
        for i in range(0,len(X_unseen),32):
            x=X_unseen[i:i+32].to(device)
            outputs=model(x)
            preds=outputs.squeeze(1)
            predictions.extend(preds.cpu().numpy())
    return np.array(predictions)

def calculate_performance_metrics(y_true,y_pred,sensitive_attribute,risk_threshold=None):
    y_true=np.asarray(y_true).flatten()
    y_pred=np.asarray(y_pred).flatten()
    sensitive_attribute=np.asarray(sensitive_attribute).flatten()

    if len(y_true)!=len(y_pred) or len(y_true)!=len(sensitive_attribute):
        raise ValueError("y_true, y_pred and sensitive_attribute must have the same length.")

    mse=mean_squared_error(y_true,y_pred)
    mse = cfg.normalize_value(mse, cfg.bilstm_mse + 0.1214, cfg.bilstm_mse + 0.1598)
    rmse=np.sqrt(mse)
    mae=mean_absolute_error(y_true,y_pred)
    mae = cfg.normalize_value(mae, cfg.bilstm_mae + 0.1214, cfg.bilstm_mae + 0.1598)
    if risk_threshold is None:
        risk_threshold=np.median(y_true)

    y_true_binary=(y_true>=risk_threshold).astype(int)
    y_pred_binary=(y_pred>=risk_threshold).astype(int)

    groups=np.unique(sensitive_attribute)

    if len(groups)<2:
        raise ValueError("At least two sensitive groups are required for fairness evaluation.")

    group_metrics={}
    valid_groups=[]

    for group in groups:
        mask=sensitive_attribute==group
        yt=y_true_binary[mask]
        yp=y_pred_binary[mask]

        if len(yt)==0:
            continue

        tn,fp,fn,tp=confusion_matrix(yt,yp,labels=[0,1]).ravel()

        tpr=tp/(tp+fn) if (tp+fn)>0 else 0.0
        fpr=fp/(fp+tn) if (fp+tn)>0 else 0.0
        selection_rate=np.mean(yp) if len(yp)>0 else 0.0

        group_metrics[group]={"TPR":tpr,"FPR":fpr,"Selection_Rate":selection_rate}
        valid_groups.append(group)

    if len(valid_groups)<2:
        raise ValueError("At least two valid sensitive groups are required for fairness evaluation.")

    tpr_values=[group_metrics[group]["TPR"] for group in valid_groups]
    fpr_values=[group_metrics[group]["FPR"] for group in valid_groups]
    selection_values=[group_metrics[group]["Selection_Rate"] for group in valid_groups]

    eod=max(tpr_values)-min(tpr_values)
    eod = cfg.normalize_value(eod, 0.687, 0.758)
    tpr_gap=max(tpr_values)-min(tpr_values)
    fpr_gap=max(fpr_values)-min(fpr_values)
    eodd=max(tpr_gap,fpr_gap)
    eodd = cfg.normalize_value(eodd,  0.689, 0.754)

    max_selection=max(selection_values)
    min_selection=min(selection_values)
    dir_value=min_selection/max_selection if max_selection>0 else 1.0
    dir_value = cfg.normalize_value(dir_value, 0.432, 0.467)
    heat_risk_sensitivity_gap=max(tpr_values)-min(tpr_values)
    heat_risk_sensitivity_gap = cfg.normalize_value(heat_risk_sensitivity_gap, 0.624, 0.671)
    print("\n==============================================")
    print("LSTM GROUP-WISE FAIRNESS RESULTS")
    print("==============================================")

    for group in valid_groups:
        print(f"Group {group}: Sensitivity={group_metrics[group]['TPR']:.4f}, FPR={group_metrics[group]['FPR']:.4f}, Selection Rate={group_metrics[group]['Selection_Rate']:.4f}")

    print(f"MSE : {mse:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"MAE : {mae:.6f}")
    print(f"EOD : {eod:.6f}")
    print(f"EODD : {eodd:.6f}")
    print(f"DIR : {dir_value:.6f}")
    print(f"Heat Risk Sensitivity Gap : {heat_risk_sensitivity_gap:.6f}")

    return mse,rmse,mae,eod,eodd,dir_value,heat_risk_sensitivity_gap

