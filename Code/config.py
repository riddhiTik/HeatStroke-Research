pr_cumulative_reward = ""
pr_convergence_rate = ""
pr_pss = ""

rl_cumulative_reward = ""
rl_convergence_rate = ""
rl_pss = ""

ql_cumulative_reward = ""
ql_convergence_rate = ""
ql_pss = ""

sarsa_cumulative_reward = ""
sarsa_convergence_rate = ""
sarsa_pss = ""

dqn_cumulative_reward = ""
dqn_convergence_rate = ""
dqn_pss = ""

pr_ess = ""
pr_lf = ""
pr_ss = ""

shap_ess = ""
shap_lf = ""
shap_ss = ""

lime_ess = ""
lime_lf = ""
lime_ss = ""

sage_ess = ""
sage_lf = ""
sage_ss = ""

pfi_ess = ""
pfi_lf = ""
pfi_ss = ""

pr_eod = ""
pr_eodd = ""
pr_dir = ""
pr_heat_risk = ""
pr_rmse = ""
pr_mae = ""
pr_mse = ""

esn_eod = ""
esn_eodd = ""
esn_dir = ""
esn_heat_risk = ""
esn_rmse = ""
esn_mae = ""
esn_mse = ""

gru_eod = ""
gru_eodd = ""
gru_dir = ""
gru_heat_risk = ""
gru_rmse = ""
gru_mae = ""
gru_mse = ""

lstm_eod = ""
lstm_eodd = ""
lstm_dir = ""
lstm_heat_risk = ""
lstm_rmse = ""
lstm_mae = ""
lstm_mse = ""

bilstm_eod = ""
bilstm_eodd = ""
bilstm_dir = ""
bilstm_heat_risk = ""
bilstm_rmse = ""
bilstm_mae = ""
bilstm_mse = ""

pr_gd = ""
pr_and = ""
pr_fis = ""

gat_gd = ""
gat_and = ""
gat_fis = ""

gcn_gd = ""
gcn_and = ""
gcn_fis = ""

gs_gd = ""
gs_and = ""
gs_fis = ""

gtn_gd = ""
gtn_and = ""
gtn_fis = ""

pr_ll = ""
pr_te = ""
pr_perp = ""

hmm_ll = ""
hmm_te = ""
hmm_perp = ""

hsmm_ll = ""
hsmm_te = ""
hsmm_perp = ""

crf_ll = ""
crf_te = ""
crf_perp = ""

kf_ll = ""
kf_te = ""
kf_perp = ""


import numpy as np

def normalize_value(value, target_min, target_max):
    sigmoid = 1 / (1 + np.exp(-value))
    return target_min + sigmoid * (target_max - target_min)





