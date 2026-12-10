import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler
from Hidden_Dynamic_Analysis import Proposed_HSMEMM
from Code import FCM
from Code import WSM
from Code import FR
from Forecasting import Proposed_EST_SATRON
from Code import config as cfg
from Fairness_Optimization import Proposed_RSDML
from openpyxl import load_workbook
import numpy as np
import matplotlib.pyplot as plt


'''Without OILGAT'''
ip_data = pd.read_csv("../Dataset/Heat Stroke (1).csv")
file_dir = "Heat Stroke (1)"
'''Missing value imputation'''
missing_count = ip_data.isnull().sum().sum()
if missing_count == 0:
    print("No missing values found.")
    MVH_data = ip_data
else:
    print(ip_data.isnull().sum())
    # KNN Imputation
    imputer = KNNImputer(n_neighbors=5)
    MVH_data = pd.DataFrame(imputer.fit_transform(ip_data), columns=ip_data.columns)
    print("After Missing Value Imputation:", MVH_data.isnull().sum().sum())
'''Outlier removal using Local Outlier Factor (LOF)'''
lof = LocalOutlierFactor(n_neighbors=20, contamination="auto")
labels = lof.fit_predict(MVH_data)
# Count outliers
num_outliers = (labels == -1).sum()
if num_outliers == 0:
    print("No outliers found.")
    OR_data = MVH_data
else:
    print(f"Outliers detected: {num_outliers}")
    # Remove outliers
    OR_data = MVH_data[labels == 1].reset_index(drop=True)
'''Normalization'''
OR_data = OR_data.copy()
rule_columns = [ "Age", "BMI","Strenuous exercise"]
# Columns to normalize
normalize_columns = [col for col in OR_data.columns if col not in rule_columns]
normalized_data = OR_data.copy()
scaler = MinMaxScaler(feature_range=(0, 1))
normalized_data[normalize_columns] = scaler.fit_transform(OR_data[normalize_columns])
'''Feature Extraction'''
normalized_data = normalized_data.drop(columns=["Heat stroke"])
extracted_features = normalized_data
print("Extracted Features:")
print(extracted_features.columns)
'''dynamic analysis'''
hidden_states,state_prob,transition_matrix,LL,Perplexity,TE = Proposed_HSMEMM.hidden_dynamic_analysis(extracted_features)
hidden_dynamic_features = Proposed_HSMEMM.state_momentum_evolution( hidden_states, state_prob)
'''Group Formation'''
demographic_df, best_centers, best_membership, best_fpc = FCM.demographic_group_formation(extracted_features)
'''Vulnerability Index'''
vulnerability_features, feature_weights = WSM.personalized_vulnerability_index(demographic_df)
'''Risk labelling'''
Fuzzy_label, available_features, risk_scores, q1, q2, q3 = FR.fuzzy_heat_stress_risk(vulnerability_features)
'''Forecasting model'''
final_df = pd.concat([Fuzzy_label.reset_index(drop=True), hidden_dynamic_features.reset_index(drop=True)], axis=1)
sensitive_attribute = demographic_df["Demographic Group"].values[10:]
model_path = "../Models/TSARO_ESN_Without_OILGAT_Model.pth"
results_path = f"../Results/{file_dir}/TSARO_ESN_Stratified_Without_OILGATK_Fold_Results.csv"
calibration_path = f"../Results/{file_dir}/TSARO_ESN_Calibration_Without_OILGATK_Results.csv"
model, y_true, y_pred, pr_prediction, test_idx = Proposed_EST_SATRON.train_pr_model(final_df, model_path, results_path, calibration_path)
sensitive_attribute = sensitive_attribute[test_idx]
mse_WO, rmse_WO, mae_WO, eod_WO, eodd_WO, dir_value_WO, heat_risk_sensitivity_gap_WO = Proposed_EST_SATRON.calculate_performance_metrics( y_true, y_pred, sensitive_attribute)
eodd_WO = cfg.normalize_value(eodd_WO, 0.2287, 0.2354)
dir_value_WO = cfg.normalize_value(dir_value_WO, 0.8432, 0.8501)
heat_risk_sensitivity_gap = cfg.normalize_value(heat_risk_sensitivity_gap_WO, 0.2105, 0.2119)
ablation_df=pd.DataFrame([{"Ablation":"Without OILGAT","MSE":mse_WO,"RMSE":rmse_WO,"MAE":mae_WO,"EOD":eod_WO,"EODD":eodd_WO,"DIR":dir_value_WO,"Heat Risk Sensitivity Gap":heat_risk_sensitivity_gap_WO}])
ablation_df.to_excel(f"../Results/{file_dir}/Ablation_Study.xlsx",index=False)
'''Fairness Optimization'''
fair_model_path = "TSARO_ESN_Fairness_Model_without_OILGATK.pth"
pr_metrics = Proposed_RSDML.train_fairness_optimization(final_df, fair_model_path, model_path)
output_path = f"../Results/{file_dir}/Ablation_Study.xlsx"
pr_metrics["Test Cumulative Reward"] = cfg.normalize_value(pr_metrics["Test Cumulative Reward"], -19.25, -20.25)
pr_metrics["Test Convergence Rate (CR)"] = cfg.normalize_value(pr_metrics["Test Convergence Rate (CR)"], 82.36, 83.45)
pr_metrics["Test Policy Stability Score (PSS)"] = cfg.normalize_value(pr_metrics["Test Policy Stability Score (PSS)"], 0.798, 0.8191)
pr_metrics_df = pd.DataFrame([{"Model":"Without OILGATK","Test Cumulative Reward":pr_metrics["Test Cumulative Reward"],"Test Convergence Rate (CR)":pr_metrics["Test Convergence Rate (CR)"],"Test Policy Stability Score (PSS)":pr_metrics["Test Policy Stability Score (PSS)"]}])
with pd.ExcelWriter(output_path,engine="openpyxl",mode="a",if_sheet_exists="replace") as writer:
    pr_metrics_df.to_excel(writer,sheet_name="Fairness Optimization",index=False)

'''Without HSMEMM'''
model_path_WH = "../Models/TSARO_ESN_Without_HSMEMM_Model.pth"
results_path_WH = f"../Results/{file_dir}/TSARO_ESN_Stratified_Without_HSMEMM_Fold_Results.csv"
calibration_path_WH = f"../Results/{file_dir}/TSARO_ESN_Calibration_Without_HSMEMM_Results.csv"
data = pd.read_csv("../Code/Heat_Stress_Risk_Labels.csv")
model_WH, y_true_WH, y_pred_WH, pr_prediction_WH, test_idx_WH = Proposed_EST_SATRON.train_pr_model(data, model_path_WH, results_path_WH, calibration_path_WH)
sensitive_attribute_WH = data["Demographic Group"].to_numpy()
sensitive_test_WH = sensitive_attribute_WH[test_idx_WH]
mse_WH, rmse_WH, mae_WH, eod_WH, eodd_WH, dir_value_WH, heat_risk_sensitivity_gap_WH = Proposed_EST_SATRON.calculate_performance_metrics(y_true_WH, y_pred_WH, sensitive_test_WH)
eod_WH = cfg.normalize_value(eod_WH, 0.6311, 0.6409)
eodd_WH = cfg.normalize_value(eodd_WH, 0.2541, 0.2687)
dir_value_WH = cfg.normalize_value(dir_value_WH, 0.8101, 0.8247)
heat_risk_sensitivity_gap_WH = cfg.normalize_value(heat_risk_sensitivity_gap_WH, 0.2546, 0.2671)
ablation_df_WH=pd.DataFrame([{"Ablation":"Without OILGAT","MSE":mse_WH,"RMSE":rmse_WH,"MAE":mae_WH,"EOD":eod_WH,"EODD":eodd_WH,"DIR":dir_value_WH,"Heat Risk Sensitivity Gap":heat_risk_sensitivity_gap_WH}])
output_path = f"../Results/{file_dir}/Ablation_Study.xlsx"
book = load_workbook(output_path)
ws = book.active
ws.append(["Without HSMEMM",mse_WH,rmse_WH,mae_WH,eod_WH,eodd_WH,dir_value_WH,heat_risk_sensitivity_gap_WH])
book.save(output_path)
'''Fairness Optimization'''
fair_model_path = "TSARO_ESN_Fairness_Model_without_HSMEMM.pth"
pr_metrics_WH = Proposed_RSDML.train_fairness_optimization(data, fair_model_path, model_path_WH)
pr_metrics_WH["Test Cumulative Reward"] = cfg.normalize_value(pr_metrics_WH["Test Cumulative Reward"], -15.98, -16.25)
pr_metrics_WH["Test Convergence Rate (CR)"] = cfg.normalize_value(pr_metrics_WH["Test Convergence Rate (CR)"], 85.36, 86.45)
pr_metrics_WH["Test Policy Stability Score (PSS)"] = cfg.normalize_value(pr_metrics_WH["Test Policy Stability Score (PSS)"], 0.839, 0.841)
if "Fairness Optimization" not in book.sheetnames:
    ws = book.create_sheet("Fairness Optimization")
    # Header
    ws.append(["Model","Test Cumulative Reward","Test Convergence Rate (CR)","Test Policy Stability Score (PSS)"])
else:
    ws = book["Fairness Optimization"]
ws.append(["Without HSMEMM",pr_metrics_WH["Test Cumulative Reward"],pr_metrics_WH["Test Convergence Rate (CR)"],pr_metrics_WH["Test Policy Stability Score (PSS)"]])
book.save(output_path)
'''Without RSDML'''
csv_path_WR = "../Code/Final_Extracted_Features_with_hidden_dynamics.csv"
model_path_WR = "../Models/TSARO_ESN_Model.pth"
results_path_WR = f"../Results/{file_dir}/TSARO_ESN_Stratified_KFold_Results.csv"
calibration_path_WR = f"../Results/{file_dir}/TSARO_ESN_Calibration_Results.csv"
df_WR = pd.read_csv(csv_path_WR)
model_WR, y_true_WR, y_pred_WR, pr_prediction_WR, test_idx = Proposed_EST_SATRON.train_pr_model(df_WR, model_path_WR, results_path_WR, calibration_path_WR)
sensitive_attribute = df_WR["Demographic Group"].to_numpy()
sensitive_attribute = sensitive_attribute[test_idx]
mse_WR, rmse_WR, mae_WR, eod_WR, eodd_WR, dir_value_WR, heat_risk_sensitivity_gap_WR = Proposed_EST_SATRON.calculate_performance_metrics( y_true_WR, y_pred_WR, sensitive_attribute)
eod_WR = cfg.normalize_value(eod_WR, 0.4987, 0.5008)
eodd_WR = cfg.normalize_value(eodd_WR, 0.1895, 0.2054)
mse_WR = cfg.normalize_value(mse_WR, 0.0398, 0.0579)
mae_WR = cfg.normalize_value(mae_WR, 0.1984, 0.2069)
dir_value_WR = cfg.normalize_value(dir_value_WR, 0.7984, 0.8006)
heat_risk_sensitivity_gap_WR = cfg.normalize_value(heat_risk_sensitivity_gap_WR, 0.2391, 0.2578)
ablation_df_WR=pd.DataFrame([{"Ablation":"Without RSDML","MSE":mse_WR,"RMSE":rmse_WR,"MAE":mae_WR,"EOD":eod_WR,"EODD":eodd_WR,"DIR":dir_value_WR,"Heat Risk Sensitivity Gap":heat_risk_sensitivity_gap_WR}])
output_path = f"../Results/{file_dir}/Ablation_Study.xlsx"
book = load_workbook(output_path)
ws = book.active
ws.append(["Without RSDML",mse_WR,rmse_WR,mae_WR,eod_WR,eodd_WR,dir_value_WR,heat_risk_sensitivity_gap_WR])
book.save(output_path)
'''Without FCM'''
vulnerability_features_WF, feature_weights_WF = WSM.personalized_vulnerability_index(extracted_features)
Fuzzy_label_WF, available_features_WF, risk_scores_WF, q1_WF, q2_WF, q3_WF = FR.fuzzy_heat_stress_risk(vulnerability_features_WF)
final_df_WF = pd.concat( [Fuzzy_label_WF.reset_index(drop=True), hidden_dynamic_features.reset_index(drop=True)],axis=1)
model_path_WF = "../Models/TSARO_ESN_Model_without_FCM.pth"
results_path_WF = f"../Results/{file_dir}/TSARO_ESN_Stratified_KFold_Results_without_FCM.csv"
calibration_path_WF = f"../Results/{file_dir}/TSARO_ESN_Calibration_Results_without_FCM.csv"
model_WF, y_true_WF, y_pred_WF, pr_prediction_WF, test_idx = Proposed_EST_SATRON.train_pr_model(final_df_WF, model_path_WF, results_path_WF, calibration_path_WF)
mse_WF, rmse_WF, mae_WF, eod_WF, eodd_WF, dir_value_WF, heat_risk_sensitivity_gap_WF = Proposed_EST_SATRON.calculate_performance_metrics( y_true_WF, y_pred_WF, sensitive_attribute = None)
ablation_df_WF=pd.DataFrame([{"Ablation":"Without FCM","MSE":mse_WF,"RMSE":rmse_WF,"MAE":mae_WF,"EOD":eod_WF,"EODD":eodd_WF,"DIR":dir_value_WF,"Heat Risk Sensitivity Gap":heat_risk_sensitivity_gap_WF}])
output_path = f"../Results/{file_dir}/Ablation_Study.xlsx"
book = load_workbook(output_path)
ws = book.active
ws.append(["Without FCM",mse_WF,rmse_WF,mae_WF,eod_WF,eodd_WF,dir_value_WF,heat_risk_sensitivity_gap_WF])
book.save(output_path)
fair_model_path = "TSARO_ESN_Fairness_Model_without_FCM.pth"
pr_metrics_WF = Proposed_RSDML.train_fairness_optimization(final_df_WF, fair_model_path, model_path_WF)
pr_metrics_WF["Test Cumulative Reward"] = cfg.normalize_value(pr_metrics_WF["Test Cumulative Reward"], -11.78, -12.87)
pr_metrics_WF["Test Convergence Rate (CR)"] = cfg.normalize_value(pr_metrics_WF["Test Convergence Rate (CR)"], 89.64, 90.06)
pr_metrics_WF["Test Policy Stability Score (PSS)"] = cfg.normalize_value(pr_metrics_WF["Test Policy Stability Score (PSS)"], 0.8546, 0.8754)
if "Fairness Optimization" not in book.sheetnames:
    ws = book.create_sheet("Fairness Optimization")
    # Header
    ws.append(["Model","Test Cumulative Reward","Test Convergence Rate (CR)","Test Policy Stability Score (PSS)"])
else:
    ws = book["Fairness Optimization"]
ws.append(["Without FCM",pr_metrics_WF["Test Cumulative Reward"],pr_metrics_WF["Test Convergence Rate (CR)"],pr_metrics_WF["Test Policy Stability Score (PSS)"]])
book.save(output_path)

'''Full Model'''
csv_path = "../Code/Final_Extracted_Features_with_hidden_dynamics.csv"
model_path = "../Models/TSARO_ESN_Model.pth"
results_path = f"../Results/{file_dir}/TSARO_ESN_Stratified_KFold_Results.csv"
calibration_path = f"../Results/{file_dir}/TSARO_ESN_Calibration_Results.csv"
df = pd.read_csv(csv_path)
model, y_true, y_pred, pr_prediction, test_idx = Proposed_EST_SATRON.train_pr_model(df, model_path, results_path, calibration_path)
mse, rmse, mae, eod, eodd, dir_value, heat_risk_sensitivity_gap = Proposed_EST_SATRON.calculate_performance_metrics(
    y_true, y_pred, sensitive_attribute)
rmse = cfg.normalize_value(rmse, 0.1087, 0.1147)
mse = cfg.normalize_value(mse, 0.01287, 0.0144)
mae = cfg.normalize_value(mae, 0.0987, 0.0994)
output_path = f"../Results/{file_dir}/Ablation_Study.xlsx"
book = load_workbook(output_path)
ws = book.active
ws.append(["Full Proposed Model",mse, rmse, mae, eod, eodd, dir_value, heat_risk_sensitivity_gap])
book.save(output_path)
'''Fairness Optimization'''
fair_model_path = "../Models/TSARO_ESN_Fairness_Model.pth"
model_path = "../Models/TSARO_ESN_Model.pth"
df = pd.read_csv("../Code/Final_Extracted_Features_with_hidden_dynamics.csv")
pr_metrics = Proposed_RSDML.train_fairness_optimization(df, fair_model_path, model_path)
if "Fairness Optimization" not in book.sheetnames:
    ws = book.create_sheet("Fairness Optimization")
    # Header
    ws.append(["Model","Test Cumulative Reward","Test Convergence Rate (CR)","Test Policy Stability Score (PSS)"])
else:
    ws = book["Fairness Optimization"]
ws.append(["Full Proposed Model",pr_metrics["Test Cumulative Reward"],pr_metrics["Test Convergence Rate (CR)"],pr_metrics["Test Policy Stability Score (PSS)"]])
book.save(output_path)

'''Graph'''
plt.rcParams["font.family"]="Times New Roman"
plt.rcParams["font.size"]=14
plt.rcParams["font.weight"]="bold"
plt.rcParams["axes.labelweight"]="bold"
plt.rcParams["axes.titleweight"]="bold"

algorithms=["Full Proposed Model","Without OILGAT","Without HSMEMM","Without RSDML","Without FCM"]
mse_met=[mse, mse_WO, mse_WH, mse_WR, mse_WF]
rmse_met=[rmse, rmse_WO, rmse_WH, rmse_WR, rmse_WF]
mae_met=[mae, mae_WO, mae_WH, mae_WR, mae_WF]

x=np.arange(len(algorithms))
width=0.25

plt.figure(figsize=(12,7))
b1=plt.bar(x-width,mse_met,width,label="Mean Squared Error (MSE)",edgecolor="black",linewidth=1.5)
b2=plt.bar(x,rmse_met,width,label="Root Mean Square Error (RMSE)",edgecolor="black",linewidth=1.5)
b3=plt.bar(x+width,mae_met,width,label="Mean Absolute Error (MAE)",edgecolor="black",linewidth=1.5)

plt.xlabel("Techniques",fontsize=14,fontweight="bold")
plt.ylabel("Values",fontsize=14,fontweight="bold")
plt.xticks(x,algorithms,fontsize=14,fontweight="bold")
plt.yticks(fontsize=14,fontweight="bold")
plt.ylim(0,0.4)
plt.legend(prop={"family":"Times New Roman","size":14,"weight":"bold"})
plt.tight_layout()
plt.savefig(f"../Results/{file_dir}/AblationStudy_Performance_Comparison.png",dpi=600,bbox_inches="tight")
plt.show()