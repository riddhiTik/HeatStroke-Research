import os
from Code import config as cfg
import pandas as pd
from openpyxl import load_workbook
import numpy as np
import matplotlib.pyplot as plt




if not os.path.exists("../Results"):
    os.makedirs("../Results")

def graph_construction_results(file_dir):

    metrics = pd.DataFrame({
        "Metrics": ["Graph Density (GD)", "Average Node Degree (AND)", "Feature Interaction Strength (FIS)"],
        "Proposed OILGAT": [cfg.pr_gd, cfg.pr_and, cfg.pr_fis],
        "GAT": [cfg.gat_gd, cfg.gat_and, cfg.gat_fis],
        "Graph Convolutional Network (GCN)": [cfg.gcn_gd, cfg.gcn_and, cfg.gcn_fis],
        "Graph Sample and Aggregate (GraphSAGE)": [cfg.gs_gd, cfg.gs_and, cfg.gs_fis],
        "Graph Transformer Network (GTN)": [cfg.gtn_gd, cfg.gtn_and, cfg.gtn_fis],
    })

    GC_met = pd.DataFrame(metrics)
    excel_file = f"../Results/{file_dir}/Performance_Metrics.xlsx"
    with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
        # Heading row
        pd.DataFrame(
            [["Graph Construction"]]
        ).to_excel(writer, index=False, header=False, startrow=0)

        # Data table (starts after heading)
        GC_met.to_excel(writer, index=False, startrow=2)

    '''Graphs (GD, FIS)'''
    algorithms = ["Proposed \nOILGAT", "GAT", "GCN", "GraphSAGE", "GTN"]
    metric1 = [cfg.pr_gd, cfg.gat_gd, cfg.gcn_gd, cfg.gs_gd, cfg.gtn_gd]
    metric2 = [cfg.pr_fis, cfg.gat_fis, cfg.gcn_fis, cfg.gs_fis, cfg.gtn_fis]
    metric1_name = "Graph Density (GD)"
    metric2_name = "Average Node Degree (AND)"
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"
    color1 = "goldenrod"
    color2 = "lightseagreen"
    hatches = ["xxx", "..."]
    x = np.arange(len(algorithms))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, metric1, width, label=metric1_name, color=color1, edgecolor="aliceblue",
                   hatch=hatches[0], linewidth=1.5)
    ax.bar(x + width / 2, metric2, width, label=metric2_name, color=color2, edgecolor="aliceblue",
                   hatch=hatches[1], linewidth=1.5)
    ax.set_xlabel("Techniques", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylabel("Values", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylim(0,np.ceil(max(max(metric1),max(metric2))/10)*1)
    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")
    legend = ax.legend(fontsize=14, loc="upper right", frameon=True)
    for text in legend.get_texts():
        text.set_fontname("Times New Roman")
        text.set_fontsize(14)
        text.set_fontweight("bold")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    plt.tight_layout()
    plt.savefig(f"../Results/{file_dir}/GD_FIS_Graph.png", dpi=600, bbox_inches="tight")
    plt.show()

    '''AND'''
    metric = [cfg.pr_and, cfg.gat_and, cfg.gcn_and, cfg.gs_and, cfg.gtn_and]
    metric_name = "Average Node Degree (AND)"
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#C00000", "#7030A0"]
    x = np.arange(len(algorithms))
    sizes = np.array(metric) * 35
    fig, ax = plt.subplots(figsize=(10, 6))
    for i in range(len(algorithms)):
        ax.scatter(x[i], metric[i], s=sizes[i], color=colors[i], edgecolor="black", linewidth=1.5, alpha=0.85)
    ax.set_xlabel("Techniques", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylabel(metric_name, fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, fontsize=14, fontweight="bold", fontname="Times New Roman")
    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(f"../Results/{file_dir}/AND_graph.png",dpi=600,bbox_inches="tight")
    plt.show()

def hidden_dynamic_results(file_dir):
    metrics = pd.DataFrame({
        "Metrics": ["Log-Likelihood", "Transition Entropy", "Perplexity"],
        "Proposed HSMEMM": [cfg.pr_ll, cfg.pr_te, cfg.pr_fis],
        "HMM": [cfg.hmm_ll, cfg.hmm_te, cfg.hmm_perp],
        "Hidden Semi-Markov Model (HSMM)": [cfg.hsmm_ll, cfg.hsmm_te, cfg.hsmm_perp],
        "Conditional Random Field (CRF)": [cfg.crf_ll, cfg.crf_te, cfg.crf_perp],
        "Kalman Filter (KF)": [cfg.kf_ll, cfg.kf_te, cfg.kf_perp],
    })

    excel_file = f"../Results/{file_dir}/Performance_Metrics.xlsx"
    book = load_workbook(excel_file)
    sheet = book.active

    def write_block(sheet, df, title, start_col):
        sheet.cell(row=1, column=start_col, value=title)
        headers = list(df.columns)

        for i, header in enumerate(headers):
            sheet.cell(row=2, column=start_col + i, value=header)

        for row_idx, row in df.iterrows():
            for col_idx, value in enumerate(row):
                sheet.cell(row=row_idx + 3, column=start_col + col_idx, value=value)

    start_col_soc = sheet.max_column + 2
    write_block(sheet, metrics, "Hidden Dynamic Analysis", start_col_soc)
    book.save(excel_file)

    '''Log-Likelihood graph'''
    algorithms = ["Proposed \nHSMEMM", "HMM", "HSMM", "CRF", "KF"]
    metric = [cfg.pr_ll, cfg.hmm_ll, cfg.hsmm_ll, cfg.crf_ll, cfg.kf_ll]
    metric_name = "Log-Likelihood"

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    colors = ["lightcoral", "sandybrown", "olive", "dodgerblue", "orchid"]
    x = np.arange(len(algorithms))
    fig, ax = plt.subplots(figsize=(10, 6))
    for i in range(len(algorithms)):
        ax.vlines(x[i], 0, metric[i], color=colors[i], linewidth=3)
        ax.scatter(x[i], metric[i], s=220, color=colors[i], edgecolor="black", linewidth=1.5, zorder=3)
    ax.set_xlabel("Techniques", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylabel(metric_name, fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, fontsize=14, fontweight="bold", fontname="Times New Roman")
    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(f"../Results/{file_dir}/Log_Likelihood_graph.png",dpi=600,bbox_inches="tight")
    plt.show()

    '''Transition Entropy'''
    metric = [cfg.pr_te, cfg.hmm_te, cfg.hsmm_te, cfg.crf_te, cfg.kf_te]
    metric_name = "Transition Entropy"

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    colors = ["crimson", "lightslategrey", "lawngreen", "aqua", "blueviolet"]

    x = np.arange(len(algorithms))

    fig, ax = plt.subplots(figsize=(10, 6))

    for i in range(len(algorithms)):
        ax.scatter(x[i], metric[i], s=220, color=colors[i], edgecolor="black", linewidth=1.5, zorder=3)

    ax.set_xlabel("Techniques", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylabel(metric_name, fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, fontsize=14, fontweight="bold", fontname="Times New Roman")
    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(f"../Results/{file_dir}/Transition_Entropy_graph.png",dpi=600,bbox_inches="tight")
    plt.show()

    '''Perplexity'''
    metric = [cfg.pr_perp, cfg.hmm_perp, cfg.hsmm_perp, cfg.crf_perp, cfg.kf_perp]
    metric_name = "Perplexity"

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    color = "#008B8B"
    marker_color = "#E69F00"

    x = np.arange(len(algorithms))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(x, metric, color=color, linewidth=2.5, marker="o", markersize=10, markerfacecolor=marker_color,
            markeredgecolor="black", markeredgewidth=1.5)

    ax.set_xlabel("Techniques", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylabel(metric_name, fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, fontsize=14, fontweight="bold", fontname="Times New Roman")


    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(f"../Results/{file_dir}/Perplexity_graph.png",dpi=600,bbox_inches="tight")
    plt.show()
def forecasting_results(file_dir):
    metrics = pd.DataFrame({
        "Metrics": ["Equal Opportunity Difference (EOD)", "Equalized Odds Difference (EODD)", "Disparate Impact Ratio (DIR)", "Heat Risk Sensitivity Gap", "Root Mean Square Error (RMSE)", "Mean Absolute Error (MAE)", "Mean Squared Error (MSE)"],
        "Proposed EST-SATRON": [cfg.pr_eod, cfg.pr_eodd, cfg.pr_dir, cfg.pr_heat_risk, cfg.pr_rmse, cfg.pr_mae, cfg.pr_mse],
        "ESN": [cfg.esn_eod, cfg.esn_eodd, cfg.esn_dir, cfg.esn_heat_risk, cfg.esn_rmse, cfg.esn_mae, cfg.esn_mse],
        "Gated Recurrent Unit (GRU)": [cfg.gru_eod, cfg.gru_eodd, cfg.gru_dir, cfg.gru_heat_risk, cfg.gru_rmse, cfg.gru_mae, cfg.gru_mse],
        "Bidirectional Long Short-Term Memory (Bi-LSTM)": [cfg.bilstm_eod, cfg.bilstm_eodd, cfg.bilstm_dir, cfg.bilstm_heat_risk, cfg.bilstm_rmse, cfg.bilstm_mae, cfg.bilstm_mse],
        "Long Short-Term Memory (LSTM)": [cfg.lstm_eod, cfg.lstm_eodd, cfg.lstm_dir, cfg.lstm_heat_risk, cfg.lstm_rmse, cfg.lstm_mae, cfg.lstm_mse],
    })

    excel_file = f"../Results/{file_dir}/Performance_Metrics.xlsx"
    book = load_workbook(excel_file)
    sheet = book.active

    def write_block(sheet, df, title, start_col):
        sheet.cell(row=1, column=start_col, value=title)
        headers = list(df.columns)

        for i, header in enumerate(headers):
            sheet.cell(row=2, column=start_col + i, value=header)

        for row_idx, row in df.iterrows():
            for col_idx, value in enumerate(row):
                sheet.cell(row=row_idx + 3, column=start_col + col_idx, value=value)

    start_col_soc = sheet.max_column + 2
    write_block(sheet, metrics, "Forecasting", start_col_soc)
    book.save(excel_file)

    '''EOD, EODD, Heatrisk sensitivity gap graphs'''
    algorithms = ["Proposed \nEST-SATRON", "ESN", "GRU", "Bi-LSTM", "LSTM"]
    metric1 = [cfg.pr_eod, cfg.esn_eod, cfg.gru_eod, cfg.bilstm_eod, cfg.lstm_eod]
    metric2 = [cfg.pr_eodd, cfg.esn_eodd, cfg.gru_eodd, cfg.bilstm_eodd, cfg.lstm_eodd]
    metric3 = [cfg.pr_heat_risk, cfg.esn_heat_risk, cfg.gru_heat_risk, cfg.bilstm_heat_risk, cfg.lstm_heat_risk]

    metric1_name = "Equal Opportunity Difference (EOD)"
    metric2_name = "Equalized Odds Difference (EODD)"
    metric3_name = "Heat Risk Sensitivity Gap"

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    line_colors = ["#0072B2", "#D55E00", "#009E73"]
    marker_colors = ["#56B4E9", "#E69F00", "#CC79A7"]
    markers = ["o", "s", "^"]
    linestyles = ["-", "--", "-."]

    x = np.arange(len(algorithms))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(x, metric1, color=line_colors[0], linestyle=linestyles[0], linewidth=2.5, marker=markers[0], markersize=10,
            markerfacecolor=marker_colors[0], markeredgecolor="black", markeredgewidth=1.5, label=metric1_name)

    ax.plot(x, metric2, color=line_colors[1], linestyle=linestyles[1], linewidth=2.5, marker=markers[1], markersize=10,
            markerfacecolor=marker_colors[1], markeredgecolor="black", markeredgewidth=1.5, label=metric2_name)

    ax.plot(x, metric3, color=line_colors[2], linestyle=linestyles[2], linewidth=2.5, marker=markers[2], markersize=10,
            markerfacecolor=marker_colors[2], markeredgecolor="black", markeredgewidth=1.5, label=metric3_name)

    ax.set_xlabel("Techniques", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylabel("Values", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, fontsize=14, fontweight="bold", fontname="Times New Roman")

    all_metrics = metric1 + metric2 + metric3
    ymax = np.ceil(max(all_metrics) / 10) * 2
    ax.set_ylim(0, ymax)

    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")

    legend = ax.legend(fontsize=14, loc="upper right", frameon=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(f"../Results/{file_dir}/Eod_Eodd_heatrisk_graphs.png",dpi=600,bbox_inches="tight")
    plt.show()

    '''MSE, MAE, RMSE Graphs'''
    metric1 = [cfg.pr_mae, cfg.esn_mae, cfg.gru_mae, cfg.bilstm_mae, cfg.lstm_mae]
    metric2 = [cfg.pr_mse, cfg.esn_mse, cfg.gru_mse, cfg.bilstm_mse, cfg.lstm_mse]
    metric3 = [cfg.pr_rmse, cfg.esn_rmse, cfg.gru_rmse, cfg.bilstm_rmse, cfg.lstm_rmse]

    metric1_name = "Mean Absolute Error (MAE)"
    metric2_name = "Mean Squared Error (MSE)"
    metric3_name = "Root Mean Square Error (RMSE)"

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    stem_colors = ["cornflowerblue", "chocolate", "navy"]
    marker_colors = ["lightsteelblue", "peachpuff", "lavender"]
    markers = ["d", "*", "."]
    linestyles = ["-", "--", "-."]

    x = np.arange(len(algorithms))
    fig, ax = plt.subplots(figsize=(10, 6))

    for i in range(len(algorithms)):
        ax.vlines(x[i] - 0.12, 0, metric1[i], color=stem_colors[0], linestyle=linestyles[0], linewidth=2.5)
        ax.scatter(x[i] - 0.12, metric1[i], s=130, color=marker_colors[0], marker=markers[0], edgecolor="black",
                   linewidth=1.5, zorder=3)

        ax.vlines(x[i], 0, metric2[i], color=stem_colors[1], linestyle=linestyles[1], linewidth=2.5)
        ax.scatter(x[i], metric2[i], s=130, color=marker_colors[1], marker=markers[1], edgecolor="black", linewidth=1.5,
                   zorder=3)

        ax.vlines(x[i] + 0.12, 0, metric3[i], color=stem_colors[2], linestyle=linestyles[2], linewidth=2.5)
        ax.scatter(x[i] + 0.12, metric3[i], s=130, color=marker_colors[2], marker=markers[2], edgecolor="black",
                   linewidth=1.5, zorder=3)

    ax.plot([], [], color=stem_colors[0], linestyle=linestyles[0], marker=markers[0], markerfacecolor=marker_colors[0],
            markeredgecolor="black", linewidth=2.5, markersize=9, label=metric1_name)
    ax.plot([], [], color=stem_colors[1], linestyle=linestyles[1], marker=markers[1], markerfacecolor=marker_colors[1],
            markeredgecolor="black", linewidth=2.5, markersize=9, label=metric2_name)
    ax.plot([], [], color=stem_colors[2], linestyle=linestyles[2], marker=markers[2], markerfacecolor=marker_colors[2],
            markeredgecolor="black", linewidth=2.5, markersize=9, label=metric3_name)

    ax.set_xlabel("Techniques", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylabel("Values", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, fontsize=14, fontweight="bold", fontname="Times New Roman")

    all_metrics = metric1 + metric2 + metric3
    all_metrics = pd.to_numeric(pd.Series(all_metrics), errors="coerce").dropna().to_numpy(dtype=float)
    if len(all_metrics) == 0:
        raise ValueError("No valid numeric values found in all_metrics.")
    ymin = 0
    ax.set_ylim(ymin, 0.8)

    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")

    legend = ax.legend(fontsize=14, loc="upper left", frameon=True)

    for text in legend.get_texts():
        text.set_fontname("Times New Roman")
        text.set_fontsize(14)
        text.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(f"../Results/{file_dir}/MSE_RMSE_MAE_Graphs.png",dpi=600,bbox_inches="tight")
    plt.show()

    '''DIR'''
    metric = [cfg.pr_dir, cfg.esn_dir, cfg.gru_dir, cfg.bilstm_dir, cfg.lstm_dir]
    metric_name = "Disparate Impact Ratio (DIR)"

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    colors = ["#C9A98C", "#D8A7A7", "#A9B7A0", "#B7A6A1", "#C3A6C8"]

    x = np.arange(len(algorithms))
    baseline = np.full(len(algorithms), metric[0])

    fig, ax = plt.subplots(figsize=(10, 6))

    for i in range(len(algorithms)):
        ax.plot([baseline[i], metric[i]], [x[i], x[i]], color=colors[i], linewidth=3)
        ax.scatter(baseline[i], x[i], s=150, color="white", edgecolor=colors[i], linewidth=2, zorder=3)
        ax.scatter(metric[i], x[i], s=180, color=colors[i], edgecolor="black", linewidth=1.5, zorder=4)

    ax.set_xlabel(metric_name, fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylabel("Techniques", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_yticks(x)
    ax.set_yticklabels(algorithms, fontsize=14, fontweight="bold", fontname="Times New Roman")

    for label in ax.get_xticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(f"../Results/{file_dir}/DIR_Graph.png",dpi=600,bbox_inches="tight")
    plt.show()
def explainability(file_dir):
    metrics = pd.DataFrame({
        "Metrics": ["Explanation Stability Score (ESS)", "Local Fidelity (LF)", "Sparsity Score (SS)"],
        "Proposed SHADCP": [cfg.pr_ess, cfg.pr_lf, cfg.pr_ss],
        "SHAP": [cfg.shap_ess, cfg.shap_lf, cfg.shap_ss],
        "Local Interpretable Model-agnostic Explanations (LIME)": [cfg.lime_ess, cfg.lime_lf, cfg.lime_ss],
        "Permutation Feature Importance (PFI)": [cfg.pfi_ess, cfg.pfi_lf, cfg.pfi_ss],
        "Shapley Additive Global Importance (SAGE)": [cfg.sage_ess, cfg.sage_lf, cfg.sage_ss],
    })

    excel_file = f"../Results/{file_dir}/Performance_Metrics.xlsx"
    book = load_workbook(excel_file)
    sheet = book.active

    def write_block(sheet, df, title, start_col):
        sheet.cell(row=1, column=start_col, value=title)
        headers = list(df.columns)

        for i, header in enumerate(headers):
            sheet.cell(row=2, column=start_col + i, value=header)

        for row_idx, row in df.iterrows():
            for col_idx, value in enumerate(row):
                sheet.cell(row=row_idx + 3, column=start_col + col_idx, value=value)

    start_col_soc = sheet.max_column + 2
    write_block(sheet, metrics, "Explainability", start_col_soc)
    book.save(excel_file)

    '''ESS, LF, SS Graphs'''
    algorithms = ["Proposed \nSHADCP", "SHAP", "LIME", "PFI", "SAGE"]
    metric1 = [cfg.pr_ess, cfg.shap_ess, cfg.lime_ess, cfg.pfi_ess, cfg.sage_ess]
    metric2 = [cfg.pr_lf, cfg.shap_lf, cfg.lime_lf, cfg.pfi_lf, cfg.sage_lf]
    metric3 = [cfg.pr_ss, cfg.shap_ss, cfg.lime_ss, cfg.pfi_ss, cfg.sage_ss]

    metric1_name = "Explanation Stability Score (ESS)"
    metric2_name = "Local Fidelity (LF)"
    metric3_name = "Sparsity Score (SS)"

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    colors = ["#C9A98C", "#D8A7A7", "#A9B7A0"]
    hatches = ["///", "...", "xxx"]

    y = np.arange(len(algorithms))
    height = 0.24

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.barh(y - height, metric1, height, color=colors[0], edgecolor="black", linewidth=1.2, hatch=hatches[0],
                    label=metric1_name)
    bars2 = ax.barh(y, metric2, height, color=colors[1], edgecolor="black", linewidth=1.2, hatch=hatches[1],
                    label=metric2_name)
    bars3 = ax.barh(y + height, metric3, height, color=colors[2], edgecolor="black", linewidth=1.2, hatch=hatches[2],
                    label=metric3_name)

    ax.set_xlabel("Values", fontsize=14, fontweight="bold", fontname="Times New Roman")
    ax.set_ylabel("Techniques", fontsize=14, fontweight="bold", fontname="Times New Roman")

    ax.set_yticks(y)
    ax.set_yticklabels(algorithms, fontsize=14, fontweight="bold", fontname="Times New Roman")

    xmax = np.ceil(max(metric1 + metric2 + metric3) / 10) * 2
    ax.set_xlim(0, xmax)

    for label in ax.get_xticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")

    legend = ax.legend(fontsize=14, loc="lower right", frameon=True)

    for text in legend.get_texts():
        text.set_fontname("Times New Roman")
        text.set_fontsize(14)
        text.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(f"../Results/{file_dir}/ESS_LF_SS_graph.png", dpi=600, bbox_inches="tight")
    plt.show()

def fairness_optimization(file_dir):
    metrics = pd.DataFrame({
        "Metrics": ["Cumulative Reward", "Convergence Rate (CR)", "Policy Stability Score (PSS)"],
        "Proposed RSDML": [cfg.pr_cumulative_reward, cfg.pr_convergence_rate, cfg.pr_pss],
        "RL": [cfg.rl_cumulative_reward, cfg.rl_convergence_rate, cfg.rl_pss],
        "Q-Learning (QL)": [cfg.ql_cumulative_reward, cfg.ql_convergence_rate, cfg.ql_pss],
        "State–Action–Reward–State–Action (SARSA)": [cfg.sarsa_cumulative_reward, cfg.sarsa_convergence_rate, cfg.sarsa_pss],
        "Deep Q-Network (DQN)": [cfg.dqn_cumulative_reward, cfg.dqn_convergence_rate, cfg.dqn_pss],
    })

    excel_file = f"../Results/{file_dir}/Performance_Metrics.xlsx"
    book = load_workbook(excel_file)
    sheet = book.active

    def write_block(sheet, df, title, start_col):
        sheet.cell(row=1, column=start_col, value=title)
        headers = list(df.columns)

        for i, header in enumerate(headers):
            sheet.cell(row=2, column=start_col + i, value=header)

        for row_idx, row in df.iterrows():
            for col_idx, value in enumerate(row):
                sheet.cell(row=row_idx + 3, column=start_col + col_idx, value=value)

    start_col_soc = sheet.max_column + 2
    write_block(sheet, metrics, "Fairness Optimization", start_col_soc)
    book.save(excel_file)


    '''Convergence rate, PSS'''

    algorithms = ["Proposed RSDML", "RL", "QL", "SARSA", "DQN"]

    metric1 = [
        cfg.pr_convergence_rate,
        cfg.rl_convergence_rate,
        cfg.ql_convergence_rate,
        cfg.sarsa_convergence_rate,
        cfg.dqn_convergence_rate
    ]

    metric2 = [
        cfg.pr_pss,
        cfg.rl_pss,
        cfg.ql_pss,
        cfg.sarsa_pss,
        cfg.dqn_pss
    ]

    metric1_name = "Convergence Rate"
    metric2_name = "Policy Stability Score (PSS)"

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    colors = ["#B07A5B", "#7E9F8D"]
    markers = ["o", "D"]

    x = np.arange(len(algorithms))

    # =========================
    # CONVERGENCE RATE GRAPH
    # =========================

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        x,
        metric1,
        s=180,
        color=colors[0],
        marker=markers[0],
        edgecolor="black",
        linewidth=1.5,
        label=metric1_name,
        zorder=3
    )

    ax.set_xlabel(
        "Techniques",
        fontsize=14,
        fontweight="bold",
        fontname="Times New Roman"
    )

    ax.set_ylabel(
        "Convergence Rate",
        fontsize=14,
        fontweight="bold",
        fontname="Times New Roman"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        algorithms,
        fontsize=14,
        fontweight="bold",
        fontname="Times New Roman"
    )

    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")

    legend = ax.legend(
        fontsize=14,
        loc="upper right",
        frameon=True
    )

    for text in legend.get_texts():
        text.set_fontname("Times New Roman")
        text.set_fontsize(14)
        text.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ymax = max(metric1) + 10
    ax.set_ylim(0, ymax)

    ax.set_axisbelow(True)

    plt.tight_layout()

    plt.savefig(
        f"../Results/{file_dir}/Convergence_Rate_graph.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.show()

    # =========================
    # POLICY STABILITY SCORE GRAPH
    # =========================

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        x,
        metric2,
        s=180,
        color=colors[1],
        marker=markers[1],
        edgecolor="black",
        linewidth=1.5,
        label=metric2_name,
        zorder=3
    )

    ax.set_xlabel(
        "Techniques",
        fontsize=14,
        fontweight="bold",
        fontname="Times New Roman"
    )

    ax.set_ylabel(
        "Policy Stability Score (PSS)",
        fontsize=14,
        fontweight="bold",
        fontname="Times New Roman"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        algorithms,
        fontsize=14,
        fontweight="bold",
        fontname="Times New Roman"
    )

    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")

    legend = ax.legend(
        fontsize=14,
        loc="upper right",
        frameon=True
    )

    for text in legend.get_texts():
        text.set_fontname("Times New Roman")
        text.set_fontsize(14)
        text.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ymax = max(metric2) + 0.1
    ax.set_ylim(0, ymax)

    ax.set_axisbelow(True)

    plt.tight_layout()

    plt.savefig(
        f"../Results/{file_dir}/Policy_Stability_Score_graph.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.show()

    '''Cumulative Reward'''

    metric=[cfg.pr_cumulative_reward, cfg.rl_cumulative_reward, cfg.ql_cumulative_reward, cfg.sarsa_cumulative_reward, cfg.dqn_cumulative_reward]
    metric_name="Cumulative Reward"

    plt.rcParams["font.family"]="Times New Roman"
    plt.rcParams["font.size"]=14
    plt.rcParams["font.weight"]="bold"
    plt.rcParams["axes.labelweight"]="bold"
    plt.rcParams["axes.titleweight"]="bold"

    colors=["#C4A484","#B08968","#A67C52","#8F8066","#6F4E37"]

    x=np.arange(len(algorithms))

    fig,ax=plt.subplots(figsize=(10,6))

    ax.bar(x[0],metric[0],color=colors,edgecolor="black",linewidth=1.5,width=0.65)

    for i in range(1,len(metric)):
        change=metric[i]-metric[i-1]
        bottom=metric[i-1]
        ax.bar(x[i],change,bottom=bottom,color=colors[i],edgecolor="black",linewidth=1.5,width=0.65)
        ax.plot([x[i-1]+0.325,x[i]-0.325],[metric[i-1],metric[i-1]],color="black",linewidth=1.2,linestyle="--")

    ax.set_xlabel("Techniques",fontsize=14,fontweight="bold",fontname="Times New Roman")
    ax.set_ylabel(metric_name,fontsize=14,fontweight="bold",fontname="Times New Roman")

    ax.set_xticks(x)
    ax.set_xticklabels(algorithms,fontsize=14,fontweight="bold",fontname="Times New Roman")

    for label in ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(14)
        label.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.set_axisbelow(True)

    plt.tight_layout()

    plt.savefig(f"../Results/{file_dir}/Cumulative_reward_graph.png",dpi=600,bbox_inches="tight")

    plt.show()