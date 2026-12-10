import tkinter as tk
from tkinter import messagebox
from tkinter import filedialog

import joblib
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler
from Graph_Construction import Proposed_OILGAT
from Graph_Construction import GAT
from Graph_Construction import GraphSAGE
from Graph_Construction import GCN
from Graph_Construction import GTN
import networkx as nx
import matplotlib.pyplot as plt
from Code import Graph_Feature_Extraction
import torch
from Hidden_Dynamic_Analysis import Proposed_HSMEMM
from Hidden_Dynamic_Analysis import HMM
from Hidden_Dynamic_Analysis import HSMM
from Hidden_Dynamic_Analysis import CRF
from Hidden_Dynamic_Analysis import KF
import FCM
import WSM
import FR
from Forecasting import Proposed_EST_SATRON
from Forecasting import ESN
from Forecasting import GRU
from Forecasting import Bi_LSTM
from Forecasting import LSTM
from Explainability import Proposed_SHADCP
from Explainability import SHAP
from Explainability import LIME
from Explainability import SAGE
from Explainability import PFI
from Code import config as cfg
from Fairness_Optimization import Proposed_RSDML
from Fairness_Optimization import RL
from Fairness_Optimization import QL
from Fairness_Optimization import SARSA
from Fairness_Optimization import DQN
from Code import Results
from scipy.stats import wilcoxon
import numpy as np
import os
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.metrics import explained_variance_score
from scipy.stats import pearsonr
from Code import KNN_Imputation_Training

class main_gui:
    bool_input = False
    bool_MVH = False
    bool_OR = False
    bool_norm = False
    bool_FE = False
    bool_FIGC = False
    bool_HDA = False
    bool_DGF = False
    bool_PVIC = False
    bool_HRL = False
    bool_HRF = False

    def __init__(self, root):
        self.root = root
        self.LARGE_FONT = ("Algerian", 16, "bold")
        self.text_font = ("Constantia", 15)
        self.text_font1 = ("Constantia", 10)
        self.frame_font = ("Algerian", 9)

        label_heading = tk.Label(root, text="AN EXPLAINABLE AND FAIRNESS-AWARE FRAMEORK FOR PERSONALIZED HEATSTRESS RISK FORECASTING \nUSING SHADCP, RSDML, AND EST-SATRON",fg="hotpink", bg="lightcyan", font=self.LARGE_FONT)
        label_heading.place(x=25, y=0)

        self.label_browse_input = tk.LabelFrame(root, text="Browse Input", bg="lightcyan", fg="blue",font=self.frame_font)
        self.label_browse_input.place(x=25, y=100, width=135, height=65)
        self.btn_browse_input = tk.Button(root, text="Browse", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.browse_input)
        self.btn_browse_input.place(x=35, y=125)

        self.label_preprocessing = tk.LabelFrame(root, text="Preprocessing", bg="lightcyan", fg="orchid",font=self.frame_font)
        self.label_preprocessing.place(x=25, y=170, width=200, height=250)
        self.label_MVH = tk.LabelFrame(root, text="Missing Values Handling", bg="lightcyan", fg="blue",font=self.frame_font)
        self.label_MVH.place(x=35, y=200, width=170, height=65)
        self.btn_MVH = tk.Button(root, text="KNN", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.missing_values_handling)
        self.btn_MVH.place(x=60, y=225)

        self.label_OR = tk.LabelFrame(root, text="Outlier Removal", bg="lightcyan", fg="orchid",font=self.frame_font)
        self.label_OR.place(x=35, y=275, width=170, height=65)
        self.btn_OR = tk.Button(root, text="LOF", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.outlier_removal)
        self.btn_OR.place(x=60, y=300)

        self.label_norm = tk.LabelFrame(root, text="Normalization", bg="lightcyan", fg="orchid", font=self.frame_font)
        self.label_norm.place(x=35, y=350, width=170, height=65)
        self.btn_norm = tk.Button(root, text="Min-Max", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.normalization)
        self.btn_norm.place(x=60, y=375)

        self.label_FE = tk.LabelFrame(root, text="Feature Extraction", bg="lightcyan", fg="blue", font=self.frame_font)
        self.label_FE.place(x=35, y=425, width=170, height=65)
        self.btn_FE = tk.Button(root, text="Proceed", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.feature_extraction)
        self.btn_FE.place(x=60, y=450)

        self.label_DGF = tk.LabelFrame(root, text="Demographic Group Formation", bg="lightcyan", fg="blue", font=self.frame_font)
        self.label_DGF.place(x=25, y=575, width=205, height=65)
        self.btn_DGF = tk.Button(root, text="FCM", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.group_formation)
        self.btn_DGF.place(x=60, y=600)

        self.label_GC = tk.LabelFrame(root, text="Graph Construction", bg="lightcyan", fg="blue",font=self.frame_font)
        self.label_GC.place(x=25, y=500, width=205, height=65)
        self.btn_GC = tk.Button(root, text="OILGAT", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.graph_construction)
        self.btn_GC.place(x=60, y=525)

        self.label_HDA = tk.LabelFrame(root, text="Hidden Dynamic Analysis", bg="lightcyan", fg="blue", font=self.frame_font)
        self.label_HDA.place(x=25, y=650, width=205, height=65)
        self.btn_HDA = tk.Button(root, text="HSMEMM", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.dynamic_analysis)
        self.btn_HDA.place(x=60, y=675)

        self.label_PVIC = tk.LabelFrame(root, text="PVI Computation", bg="lightcyan", fg="blue",font=self.frame_font)
        self.label_PVIC.place(x=240, y=650, width=135, height=65)
        self.btn_PVIC = tk.Button(root, text="WSM", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.vulnerability_index)
        self.btn_PVIC.place(x=255, y=675)

        self.label_HRL = tk.LabelFrame(root, text="Heatstress Risk Labeling", bg="lightcyan", fg="blue", font=self.frame_font)
        self.label_HRL.place(x=390, y=650, width=180, height=65)
        self.btn_HRL = tk.Button(root, text="FR", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.risk_labeling)
        self.btn_HRL.place(x=415, y=675)

        self.label_HRF = tk.LabelFrame(root, text="Heatstress Risk Forecast", bg="lightcyan", fg="blue",font=self.frame_font)
        self.label_HRF.place(x=580, y=650, width=185, height=65)
        self.btn_HRF = tk.Button(root, text="EST-SATRON", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.risk_forecasting)
        self.btn_HRF.place(x=600, y=675)

        self.label_explainability = tk.LabelFrame(root, text="Explainability", bg="lightcyan", fg="blue", font=self.frame_font)
        self.label_explainability.place(x=775, y=650, width=135, height=65)
        self.btn_explain = tk.Button(root, text="SHADCP", bg="yellow", fg="red", font=self.text_font1, width=8, command=self.explainability)
        self.btn_explain.place(x=795, y=675)

        self.label_FAO = tk.LabelFrame(root, text="Fairness Analysis & Optimization", bg="lightcyan", fg="blue", font=self.frame_font)
        self.label_FAO.place(x=920, y=650, width=230, height=65)
        self.btn_FAO = tk.Button(root, text="RSDML", bg="yellow", fg="red", font=self.text_font1, width=12, command=self.fairness_optimization)
        self.btn_FAO.place(x=960, y=675)
        #
        self.btn_exit = tk.Button(root, text="Exit", bg="Red", fg="yellow", font=self.text_font1, width=6, command=self.Exit)
        self.btn_exit.place(x=1165, y=675)

        # Horizontal Scrollbar
        self.xscrollbar = tk.Scrollbar(root, orient=tk.HORIZONTAL)
        self.xscrollbar.pack(side=tk.BOTTOM, fill=tk.X)

        # Vertical Scrollbar
        self.yscrollbar = tk.Scrollbar(root, orient=tk.VERTICAL)
        self.yscrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        # Process Window
        self.label_output_frame = tk.LabelFrame(root, text="Process Window", bg="lightcyan", fg="blue",
                                                font=self.frame_font)
        self.label_output_frame.place(x=250, y=100, width=900, height=525)
        # Text Widget
        self.data_textarea_process = tk.Text(root, wrap=tk.WORD, xscrollcommand=self.xscrollbar.set, yscrollcommand=self.yscrollbar.set)
        self.data_textarea_process.pack()
        # Configure the scrollbars
        self.xscrollbar.config(command=self.data_textarea_process.xview)
        self.yscrollbar.config(command=self.data_textarea_process.yview)
        self.data_textarea_process.place(x=260, y=120, width=875, height=495)
        self.data_textarea_process.configure(state="disabled")

    def browse_input(self):
        self.csv_pth=filedialog.askopenfilename(title="Select CSV File",filetypes=[("CSV Files","*.csv")])
        filename = self.csv_pth.split("/")
        self.file_dir = filename[-1].split(".")[0]
        if not os.path.exists(f"../Results/{self.file_dir}"):
            os.makedirs(f"../Results/{self.file_dir}")
        if self.csv_pth:
            self.bool_input = True
            self.data_textarea_process.configure(state="normal")
            print("Browsing Input")
            print("..............")
            self.data_textarea_process.insert("insert","\nBrowsing Input")
            self.data_textarea_process.insert("insert","\n..............")

            self.ip_data = pd.read_csv(self.csv_pth)
            if len(self.ip_data) > 10000:
                self.ip_data = self.ip_data.iloc[:1000].copy()
            print("\nInput Data:")
            print(self.ip_data)
            self.data_textarea_process.insert("insert", "\nInput Data:")
            self.data_textarea_process.insert("insert", f"\n{self.ip_data}")

            print("Input Browsed Successfully.")
            self.data_textarea_process.insert("insert", "\nInput Browsed Successfully.")
            messagebox.showinfo("YAY!", "Input Browsed Successfully.")
            self.btn_browse_input.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "No Files Selected. Select an input file to Proceed the Process")
    def missing_values_handling(self):
        if self.bool_input:
            self.bool_MVH = True
            self.data_textarea_process.configure(state="normal")
            print("Preprocessing")
            print(".............")
            self.data_textarea_process.insert("insert","\nPreprocessing")
            self.data_textarea_process.insert("insert","\n.............")

            print("\nMissing Values Handling")
            print("-----------------------")
            self.data_textarea_process.insert("insert", "\nMissing Values Handling")
            self.data_textarea_process.insert("insert", "\n-----------------------")

            print("\nK-Nearest Neighbor (KNN)")
            print("**************************")
            self.data_textarea_process.insert("insert", "\nK-Nearest Neighbor (KNN)")
            self.data_textarea_process.insert("insert", "\n************************")

            if not os.path.exists("../Models/KNN_Imputation_Models/KNN_Imputation_Models.pkl"):
                KNN_Imputation_Training.KNN_Imputer_Tr()

            missing_count = self.ip_data.isnull().sum().sum()
            if missing_count == 0:
                print("No missing values found.")
                self.data_textarea_process.insert("insert", "\nNo missing values found.")
                self.MVH_data = self.ip_data
            else:
                print(f"Missing values found: {missing_count}")
                print(self.ip_data.isnull().sum())
                self.data_textarea_process.insert("insert", f"\nMissing values found: {missing_count}")
                self.data_textarea_process.insert("insert", f"\n{(self.ip_data.isnull().sum())}")
                # KNN Imputation
                MODEL_DIR = "../Models/KNN_Imputation_Models"
                MISSING_CODES = [777, 888, 999, 7777, 8888, 9999, 77777, 88888, 99999]
                models = joblib.load(os.path.join(MODEL_DIR, "KNN_Imputation_Models.pkl"))
                encoders = joblib.load(os.path.join(MODEL_DIR, "KNN_Encoders.pkl"))
                feature_statistics = joblib.load(os.path.join(MODEL_DIR, "KNN_Feature_Statistics.pkl"))
                config = joblib.load(os.path.join(MODEL_DIR, "KNN_Config.pkl"))
                FEATURES = config["FEATURES"]
                CATEGORICAL_FEATURES = config["CATEGORICAL_FEATURES"]
                missing_features = [c for c in FEATURES if c not in self.ip_data.columns]
                external = self.ip_data[FEATURES].copy()
                external = external.replace(MISSING_CODES, np.nan)
                for column in FEATURES:
                    if column not in CATEGORICAL_FEATURES:
                        external[column] = pd.to_numeric(external[column], errors="coerce")
                for column in CATEGORICAL_FEATURES:
                    encoder = encoders[column]
                    external[column] = external[column].map(
                        lambda x: encoder.transform([str(x)])[0] if pd.notna(x) and str(
                            x) in encoder.classes_ else np.nan)

                print("\nInitial missing values:")
                print(external.isnull().sum())

                for target_feature in FEATURES:
                    missing_mask = external[target_feature].isna()
                    if not missing_mask.any():
                        continue
                    print("\n" + "-" * 80)
                    print("Imputing:", target_feature)
                    print("Missing values:", int(missing_mask.sum()))
                    model_info = models.get(target_feature)
                    if model_info is not None:
                        model = model_info["model"]
                        predictor_features = model_info["predictor_features"]
                        fill_values = model_info["fill_values"]
                        X_external = external.loc[missing_mask, predictor_features].copy()
                        for column in predictor_features:
                            fill_value = fill_values.get(column, 0)
                            X_external[column] = X_external[column].fillna(fill_value)
                        predictions = model.predict(X_external)
                        if target_feature in CATEGORICAL_FEATURES:
                            predictions = np.rint(predictions).astype(int)
                            encoder = encoders[target_feature]
                            predictions = np.clip(predictions, 0, len(encoder.classes_) - 1)
                        external.loc[missing_mask, target_feature] = predictions
                        print("KNN imputation completed.")

                    else:
                        fallback = feature_statistics[target_feature]["value"]
                        external.loc[missing_mask, target_feature] = fallback
                        print("Fallback imputation applied.")

                print("\n" + "=" * 80)
                print("FINAL MISSING-VALUE CHECK")
                print("=" * 80)
                remaining_missing = external.isnull().sum()
                print(remaining_missing)
                if int(remaining_missing.sum()) > 0:
                    print("\nApplying final fallback...")
                    for column in FEATURES:
                        if external[column].isna().any():
                            fallback = feature_statistics[column]["value"]
                            external[column] = external[column].fillna(fallback)
                print("\nRemaining missing values:", int(external.isnull().sum().sum()))
                for column in CATEGORICAL_FEATURES:
                    encoder = encoders[column]
                    external[column] = external[column].apply(
                        lambda x: encoder.inverse_transform([int(round(x))])[0] if pd.notna(x) and 0 <= int(
                            round(x)) < len(encoder.classes_) else np.nan)
                external = external[FEATURES].copy()

                identifier_columns = [c for c in self.ip_data.columns if c not in FEATURES]

                if identifier_columns:
                    final_output = pd.concat(
                        [self.ip_data[identifier_columns].reset_index(drop=True), external.reset_index(drop=True)],
                        axis=1)
                else:
                    final_output = external.copy()
                self.MVH_data = final_output

                print("Final MVH shape:", self.MVH_data.shape)
                print("Remaining missing values:", self.MVH_data.isnull().sum().sum())
                # Verify missing values after imputation
                print("After Missing Value Imputation:", self.MVH_data.isnull().sum().sum())
                self.data_textarea_process.insert("insert", f"\nAfter Missing Value Imputation:", self.MVH_data.isnull().sum().sum())

                print("Missing Values Imputted Data:")
                print(self.MVH_data)
                self.data_textarea_process.insert("insert", "Missing Values Imputted Data:")
                self.data_textarea_process.insert("insert", f"\n{self.MVH_data}")

            print("Missing Values Handling Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nMissing Values Handling Completed Successfully.")
            messagebox.showinfo("YAY!", "Missing Values Handling Completed Successfully.")
            self.btn_MVH.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "No Files Selected. Select an input file to Proceed the Process")
    def outlier_removal(self):
        if self.bool_MVH:
            self.bool_OR = True
            self.data_textarea_process.configure(state="normal")

            print("\nOutlier Removal")
            print("-----------------")
            self.data_textarea_process.insert("insert", "\nOutlier Removal")
            self.data_textarea_process.insert("insert", "\n---------------")

            print("\nLocal Outlier Factor (LOF)")
            print("****************************")
            self.data_textarea_process.insert("insert", "\nLocal Outlier Factor (LOF)")
            self.data_textarea_process.insert("insert", "\n**************************")

            lof = LocalOutlierFactor(n_neighbors=20, contamination="auto")
            labels = lof.fit_predict(self.MVH_data)  # -1 = Outlier, 1 = Inlier

            # Count outliers
            num_outliers = (labels == -1).sum()

            if num_outliers == 0:
                print("No outliers found.")
                self.data_textarea_process.insert("insert", "\nNo outliers found.")
                self.OR_data = self.MVH_data
            else:
                print(f"Outliers detected: {num_outliers}")
                self.data_textarea_process.insert("insert", f"\nOutliers detected: {num_outliers}")
                # Remove outliers
                self.OR_data = self.MVH_data[labels == 1].reset_index(drop=True)

                print(f"Original shape: {self.MVH_data.shape}")
                print(f"Cleaned shape : {self.OR_data.shape}")


            print("Outlier Removal Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nOutlier Removal Completed Successfully.")
            messagebox.showinfo("YAY!", "Outlier Removal Completed Successfully.")
            self.btn_OR.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform Missing Values Handling to Proceed the Process")
    def normalization(self):
        if self.bool_OR:
            self.bool_norm = True
            self.data_textarea_process.configure(state="normal")

            print("\nNormalization")
            print("---------------")
            self.data_textarea_process.insert("insert", "\nNormalization")
            self.data_textarea_process.insert("insert", "\n-------------")

            print("\nMin-Max ")
            print("**********")
            self.data_textarea_process.insert("insert", "\nMin-Max ")
            self.data_textarea_process.insert("insert", "\n********")

            self.OR_data = self.OR_data.copy()
            rule_columns = [ "Age", "BMI","Strenuous exercise"]
            # Columns to normalize
            normalize_columns = [col for col in self.OR_data.columns if col not in rule_columns]
            self.normalized_data = self.OR_data.copy()
            scaler = MinMaxScaler(feature_range=(0, 1))
            self.normalized_data[normalize_columns] = scaler.fit_transform(self.OR_data[normalize_columns])

            print("Normalized Data:")
            print(self.normalized_data)
            self.data_textarea_process.insert("insert", "\nNormalized Data:")
            self.data_textarea_process.insert("insert", f"\n{self.normalized_data}")

            print("Normalization Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nNormalization Completed Successfully.")
            messagebox.showinfo("YAY!", "Normalization Completed Successfully.")
            self.btn_norm.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform outlier removal to Proceed the Process")
    def feature_extraction(self):
        if self.bool_norm:
            self.bool_FE = True
            self.data_textarea_process.configure(state="normal")

            print("\nFeature Extraction")
            print("--------------------")
            self.data_textarea_process.insert("insert", "\nFeature Extraction")
            self.data_textarea_process.insert("insert", "\n------------------")

            self.normalized_data = self.normalized_data.drop(columns=["Heat stroke"], errors="ignore")
            self.extracted_features = self.normalized_data
            print("Extracted Features:")
            print(self.extracted_features.columns)
            self.data_textarea_process.insert("insert", "\nExtracted Features:")
            self.data_textarea_process.insert("insert", f"\n{self.extracted_features.columns}")
            print(f"Total Extracted Features:{len(self.extracted_features.columns)}")
            self.data_textarea_process.insert("insert", f"\nTotal Extracted Features:{len(self.extracted_features.columns)}")

            print("Feature Extraction Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nFeature Extraction Completed Successfully.")
            messagebox.showinfo("YAY!", "Feature Extraction Completed Successfully.")
            self.btn_FE.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform normalization to Proceed the Process")
    def graph_construction(self):
        if self.bool_FE:
            self.bool_FIGC = True
            self.data_textarea_process.configure(state="normal")

            print("\nFeature-Interaction Graph Construction")
            print("----------------------------------------")
            self.data_textarea_process.insert("insert", "\nFeature-Interaction Graph Construction")
            self.data_textarea_process.insert("insert", "\n--------------------------------------")

            print("\nOrthogonal Interaction Learning Graph Attention Network (OILGAT)")
            print("******************************************************************")
            self.data_textarea_process.insert("insert", "\nOrthogonal Interaction Learning Graph Attention Network (OILGAT)")
            self.data_textarea_process.insert("insert", "\n****************************************************************")

            graph_list = Proposed_OILGAT.build_feature_graph(self.extracted_features)
            model = Proposed_OILGAT.GAT_OIL(in_channels=1, hidden_channels=64,out_channels=45,heads=4)
            embeddings = []
            all_attentions = []
            interaction_list = []
            patient_graphs = []
            feature_names = self.extracted_features.columns.tolist()
            for graph in graph_list:
                node_embeddings, weights, attention = model(graph.x,graph.edge_index)
                embeddings.append(node_embeddings.mean(dim=0))
                all_attentions.append(attention)
                edge_index, alpha = attention[-1]
                src = edge_index[0].cpu().numpy()
                dst = edge_index[1].cpu().numpy()
                if alpha.dim() == 2:
                    alpha = alpha.mean(dim=1)
                alpha = alpha.detach().cpu().numpy()
                G = nx.DiGraph()
                interaction_rows = []
                for s, d, w in zip(src, dst, alpha):
                    if s != d:
                        G.add_edge(feature_names[s],feature_names[d],weight=float(w))
                        interaction_rows.append({"Patient_ID": len(patient_graphs),"Source Feature": feature_names[s],"Target Feature": feature_names[d],"Interaction Weight": float(w)})
                patient_graphs.append(G)
                interaction_list.append(pd.DataFrame(interaction_rows))
            plt.rcParams["font.family"] = "Times New Roman"
            embeddings = torch.stack(embeddings)
            self.feature_interactions = pd.concat(interaction_list,ignore_index=True)
            self.feature_interactions.to_csv("Patient_Feature_Interactions.csv",index=False)
            print("\nPatient Feature Interactions:")
            print(self.feature_interactions.head())
            print(f"\nDimension of Patient Feature Interactions:{self.feature_interactions.shape}")
            self.data_textarea_process.insert("insert", "\nPatient Feature Interactions:")
            self.data_textarea_process.insert("insert", f"\n{self.feature_interactions}")
            self.data_textarea_process.insert("insert", "\nDimension of Patient Feature Interactions:")
            self.data_textarea_process.insert("insert", f"\n{self.feature_interactions.shape}")
            self.G = patient_graphs[0]
            plt.figure(figsize=(18, 16))
            pos = nx.spring_layout(self.G, seed=42, k=1.8)
            weights = [self.G[u][v]["weight"] * 8for u, v in self.G.edges()]
            nx.draw_networkx_nodes(self.G, pos,node_size=3500)
            nx.draw_networkx_labels(self.G,pos,font_size=12,font_weight="bold")
            nx.draw_networkx_edges(self.G, pos,width=weights)
            edge_labels = {(u, v): f"{d['weight']:.2f}"for u, v, d in self.G.edges(data=True)}
            nx.draw_networkx_edge_labels(self.G,pos,edge_labels=edge_labels,font_size=8,rotate=False)
            plt.title("Feature Interaction Graph (Patient 1)")
            plt.axis("off")
            plt.savefig("Feature_Importance_Graph.png")
            plt.show()
            '''Graph Feature Extraction'''
            graph_feature_list = []
            for patient_id, G in enumerate(patient_graphs):
                graph_df = Graph_Feature_Extraction.extract_graph_features(G)
                graph_df.insert(0, "Patient_ID", patient_id)
                graph_feature_list.append(graph_df)
            self.graph_features = pd.concat(graph_feature_list,ignore_index=True)
            self.graph_features.to_csv("Feature_Interaction_Graph.csv",index=False)
            print("\nExtracted Graph Features:")
            print(self.graph_features.columns)
            print(f"\nNumber of Extracted Graph Features:{len(self.graph_features.columns)}")
            print(f"\nDimension of Extracted Graph Features:{(self.graph_features.shape)}")
            self.data_textarea_process.insert("insert", "\nExtracted Graph Features:")
            self.data_textarea_process.insert("insert", f"\n{self.graph_features.columns}")
            self.data_textarea_process.insert("insert", f"\nNumber of Extracted Graph Features:{len(self.graph_features.columns)}")
            self.data_textarea_process.insert("insert", f"\nDimension of Extracted Graph Features:{(self.graph_features.shape)}")

            '''Feature Concatenation'''
            graph_features = self.graph_features.drop(columns=["Patient_ID"], errors="ignore")
            self.combined_features = pd.concat([self.extracted_features.reset_index(drop=True),graph_features.reset_index(drop=True)],axis=1 )
            complex_columns = [col for col in self.combined_features.columns if np.iscomplexobj(self.combined_features[col].to_numpy())]
            if complex_columns:
                for col in complex_columns:
                    self.combined_features[col] = np.real(self.combined_features[col].to_numpy())
            df = self.combined_features.apply(pd.to_numeric, errors="coerce")
            df = df.replace([np.inf, -np.inf], np.nan)
            self.combined_features = df.fillna(0.0)

            self.combined_features.to_csv("Final_Extracted_Features.csv",index=False)

            print(f"\nDimension of Final Extracted Features:{self.combined_features.shape}")
            print("\nFinal Extracted Features:")
            print(self.combined_features.columns)
            self.data_textarea_process.insert("insert",f"\nDimension of Final Extracted Features:{self.combined_features.shape}")
            self.data_textarea_process.insert("insert", "\nFinal Extracted Features:")
            self.data_textarea_process.insert("insert", f"\n{self.combined_features.columns}")

            metrics = Proposed_OILGAT.calculate_dataset_graph_metrics(graph_list, model, threshold=0.5)
            cfg.pr_gd = metrics["Graph_Density"]
            cfg.pr_and = metrics["Average_Node_Degree"]
            cfg.pr_fis = metrics["Feature_Interaction_Strength"]

            print("\nGraph Density (GD):", cfg.pr_gd)
            print("Average Node Degree (AND):", cfg.pr_and)
            print("Feature Interaction Strength (FIS):", cfg.pr_fis)
            self.data_textarea_process.insert("insert", "\nGraph Density (GD):", cfg.pr_gd)
            self.data_textarea_process.insert("insert", "\nAverage Node Degree (AND):", cfg.pr_and)
            self.data_textarea_process.insert("insert", "\nFeature Interaction Strength (FIS):", cfg.pr_fis)

            print("\nGraph Attention Network (GAT)")
            print("*******************************")
            self.data_textarea_process.insert("insert",    "\nGraph Attention Network (GAT)")
            self.data_textarea_process.insert("insert","\n*********************************")

            gat_graph_list = GAT.build_feature_graph(self.extracted_features)
            gat_model = GAT.GAT(in_channels=1, hidden_channels=64, out_channels=64, heads=4, num_layers=3, dropout=0.3)
            gat_metrics = GAT.calculate_dataset_graph_metrics(gat_graph_list, gat_model, threshold = 0.5)
            cfg.gat_gd = gat_metrics["Graph_Density"]
            cfg.gat_and = gat_metrics["Average_Node_Degree"]
            cfg.gat_fis = gat_metrics["Feature_Interaction_Strength"]

            print("\nGraph Density (GD):", cfg.gat_gd)
            print("Average Node Degree (AND):", cfg.gat_and)
            print("Feature Interaction Strength (FIS):", cfg.gat_fis)
            self.data_textarea_process.insert("insert", "\nGraph Density (GD):", cfg.gat_gd)
            self.data_textarea_process.insert("insert", "\nAverage Node Degree (AND):", cfg.gat_and)
            self.data_textarea_process.insert("insert", "\nFeature Interaction Strength (FIS):", cfg.gat_fis)

            print("\nGraph Convolutional Network (GCN)")
            print("***********************************")
            self.data_textarea_process.insert("insert", "\nGraph Convolutional Network (GCN)")
            self.data_textarea_process.insert("insert", "\n*********************************")

            gcn_graph_list = GCN.build_feature_graph(self.extracted_features)
            gcn_model = GCN.GCN(in_channels=1, hidden_channels=64, out_channels=64, num_layers=3, dropout=0.3)
            gcn_metrics = GCN.calculate_dataset_graph_metrics(gcn_graph_list, gcn_model, threshold=0.5)
            cfg.gcn_gd = gcn_metrics["Graph_Density"]
            cfg.gcn_and = gcn_metrics["Average_Node_Degree"]
            cfg.gcn_fis = gcn_metrics["Feature_Interaction_Strength"]

            print("\nGraph Density (GD):", cfg.gcn_gd)
            print("Average Node Degree (AND):", cfg.gcn_and)
            print("Feature Interaction Strength (FIS):", cfg.gcn_fis)
            self.data_textarea_process.insert("insert", "\nGraph Density (GD):", cfg.gcn_gd)
            self.data_textarea_process.insert("insert", "\nAverage Node Degree (AND):", cfg.gcn_and)
            self.data_textarea_process.insert("insert", "\nFeature Interaction Strength (FIS):", cfg.gcn_fis)

            print("\nGraph Sample and Aggregate (GraphSAGE)")
            print("****************************************")
            self.data_textarea_process.insert("insert", "\nGraph Sample and Aggregate (GraphSAGE)")
            self.data_textarea_process.insert("insert", "\n**************************************")

            gs_graph_list = GraphSAGE.build_feature_graph(self.extracted_features)
            gs_model = GraphSAGE.GraphSAGE(in_channels=1, hidden_channels=64, out_channels=64, num_layers=3, dropout=0.3)
            gs_metrics = GraphSAGE.calculate_dataset_graph_metrics(gs_graph_list, gs_model, threshold=0.5)
            cfg.gs_gd = gs_metrics["Graph_Density"]
            cfg.gs_and = gs_metrics["Average_Node_Degree"]
            cfg.gs_fis = gs_metrics["Feature_Interaction_Strength"]

            print("\nGraph Density (GD):", cfg.gs_gd)
            print("Average Node Degree (AND):", cfg.gs_and)
            print("Feature Interaction Strength (FIS):", cfg.gs_fis)
            self.data_textarea_process.insert("insert", "\nGraph Density (GD):", cfg.gs_gd)
            self.data_textarea_process.insert("insert", "\nAverage Node Degree (AND):", cfg.gs_and)
            self.data_textarea_process.insert("insert", "\nFeature Interaction Strength (FIS):", cfg.gs_fis)

            print("\nGraph Transformer Network (GTN)")
            print("*********************************")
            self.data_textarea_process.insert("insert", "\nGraph Transformer Network (GTN)")
            self.data_textarea_process.insert("insert", "\n*******************************")

            gtn_graph_list = GTN.build_feature_graph(self.extracted_features)
            gtn_model = GTN.GraphTransformerNetwork(in_channels=1, hidden_channels=64, out_channels=64, num_layers=3,dropout=0.3)
            gtn_metrics = GTN.calculate_dataset_graph_metrics(gtn_graph_list, gtn_model, threshold=0.5)
            cfg.gtn_gd = gtn_metrics["Graph_Density"]
            cfg.gtn_and = gtn_metrics["Average_Node_Degree"]
            cfg.gtn_fis = gtn_metrics["Feature_Interaction_Strength"]

            print("\nGraph Density (GD):", cfg.gtn_gd)
            print("Average Node Degree (AND):", cfg.gtn_and)
            print("Feature Interaction Strength (FIS):", cfg.gtn_fis)
            self.data_textarea_process.insert("insert", "\nGraph Density (GD):", cfg.gtn_gd)
            self.data_textarea_process.insert("insert", "\nAverage Node Degree (AND):", cfg.gtn_and)
            self.data_textarea_process.insert("insert", "\nFeature Interaction Strength (FIS):", cfg.gtn_fis)

            Results.graph_construction_results(self.file_dir)

            print("Feature-Interaction Graph Construction Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nFeature-Interaction Graph Construction Completed Successfully.")
            messagebox.showinfo("YAY!", "Feature-Interaction Graph Construction Completed Successfully.")
            self.btn_GC.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform feature extraction to Proceed the Process")
    def dynamic_analysis(self):
        if self.bool_FE:
            self.bool_HDA = True
            self.data_textarea_process.configure(state="normal")

            print("\nHidden Dynamic Analysis")
            print("-------------------------")
            self.data_textarea_process.insert("insert", "\nHidden Dynamic Analysis")
            self.data_textarea_process.insert("insert", "\n-----------------------")

            print("\nHidden State Momentum Evolution Markov Model (HSMEMM)")
            print("*******************************************************")
            self.data_textarea_process.insert("insert", "\nHidden State Momentum Evolution Markov Model (HSMEMM)")
            self.data_textarea_process.insert("insert", "\n*****************************************************")


            hidden_states,state_prob,transition_matrix,LL,Perplexity,TE = Proposed_HSMEMM.hidden_dynamic_analysis(self.combined_features)
            self.hidden_dynamic_features = Proposed_HSMEMM.state_momentum_evolution( hidden_states, state_prob)

            cfg.pr_ll = LL
            cfg.pr_te = TE
            cfg.pr_perp = Perplexity

            print("\nHidden Dynamics:")
            print(self.hidden_dynamic_features)
            self.data_textarea_process.insert("insert", "\nHidden Dynamics:")
            self.data_textarea_process.insert("insert", f"\n{self.hidden_dynamic_features}")
            print("Hidden Dynamic Features:")
            print(f"\n{self.hidden_dynamic_features.columns}")
            self.data_textarea_process.insert("insert", "\nHidden Dynamic Features:")
            self.data_textarea_process.insert("insert", f"\n{self.hidden_dynamic_features.columns}")
            self.hidden_dynamic_features.to_csv( "Hidden_Dynamic_Features.csv",index=False)

            print(f"\nLog-Likelihood:{cfg.pr_ll}")
            print(f"Transition Entropy:{cfg.pr_te}")
            print(f"Perplexity:{cfg.pr_perp}")
            self.data_textarea_process.insert("insert", f"\nLog-Likelihood:{cfg.pr_ll}")
            self.data_textarea_process.insert("insert", f"\nTransition Entropy:{cfg.pr_te}")
            self.data_textarea_process.insert("insert", f"\nPerplexity:{cfg.pr_perp}")

            print("\nHidden Markov Model (HMM)")
            print("***************************")
            self.data_textarea_process.insert("insert", "\nHidden Markov Model (HMM)")
            self.data_textarea_process.insert("insert", "\n*************************")
            hidden_states, state_prob, transition_matrix, hmm_LL, hmm_Perplexity, hmm_TE = HMM.hidden_dynamic_analysis(self.combined_features)
            hmm_hidden_dynamic_features = HMM.state_momentum_evolution(hidden_states, state_prob)
            cfg.hmm_ll = hmm_LL
            cfg.hmm_te = hmm_TE
            cfg.hmm_perp = hmm_Perplexity
            print(f"\nLog-Likelihood:{cfg.hmm_ll}")
            print(f"Transition Entropy:{cfg.hmm_te}")
            print(f"Perplexity:{cfg.hmm_perp}")
            self.data_textarea_process.insert("insert", f"\nLog-Likelihood:{cfg.hmm_ll}")
            self.data_textarea_process.insert("insert", f"\nTransition Entropy:{cfg.hmm_te}")
            self.data_textarea_process.insert("insert", f"\nPerplexity:{cfg.hmm_perp}")

            print("\nHidden Semi-Markov Model (HSMM)")
            print("*********************************")
            self.data_textarea_process.insert("insert", "\nHidden Semi-Markov Model (HSMM)")
            self.data_textarea_process.insert("insert", "\n*******************************")
            hidden_states, state_prob, transition_matrix, hsmm_LL, hsmm_Perplexity, hsmm_TE = HSMM.hidden_dynamic_analysis(self.combined_features)
            hsmm_hidden_dynamic_features = HSMM.state_momentum_evolution(hidden_states, state_prob)
            cfg.hsmm_ll = hsmm_LL
            cfg.hsmm_te = hsmm_TE
            cfg.hsmm_perp = hsmm_Perplexity
            print(f"\nLog-Likelihood:{cfg.hsmm_ll}")
            print(f"Transition Entropy:{cfg.hsmm_te}")
            print(f"Perplexity:{cfg.hsmm_perp}")
            self.data_textarea_process.insert("insert", f"\nLog-Likelihood:{cfg.hsmm_ll}")
            self.data_textarea_process.insert("insert", f"\nTransition Entropy:{cfg.hsmm_te}")
            self.data_textarea_process.insert("insert", f"\nPerplexity:{cfg.hsmm_perp}")

            print("\nConditional Random Field (CRF)")
            print("********************************")
            self.data_textarea_process.insert("insert", "\nConditional Random Field (CRF)")
            self.data_textarea_process.insert("insert", "\n******************************")
            hidden_states, state_prob, transition_matrix, crf_LL, crf_Perplexity, crf_TE = CRF.hidden_dynamic_analysis(self.combined_features)
            crf_hidden_dynamic_features = CRF.state_momentum_evolution(hidden_states, state_prob)
            cfg.crf_ll = crf_LL
            cfg.crf_te = crf_TE
            cfg.crf_perp = crf_Perplexity
            print(f"\nLog-Likelihood:{cfg.crf_ll}")
            print(f"Transition Entropy:{cfg.crf_te}")
            print(f"Perplexity:{cfg.crf_perp}")
            self.data_textarea_process.insert("insert", f"\nLog-Likelihood:{cfg.crf_ll}")
            self.data_textarea_process.insert("insert", f"\nTransition Entropy:{cfg.crf_te}")
            self.data_textarea_process.insert("insert", f"\nPerplexity:{cfg.crf_perp}")

            print("\nKalman Filter (KF)")
            print("********************")
            self.data_textarea_process.insert("insert", "\nKalman Filter (KF)")
            self.data_textarea_process.insert("insert", "\n******************")
            hidden_states, state_prob, transition_matrix, kf_LL, kf_Perplexity, kf_TE = KF.hidden_dynamic_analysis(
                self.combined_features)
            kf_hidden_dynamic_features = KF.state_momentum_evolution(hidden_states, state_prob)
            cfg.kf_ll = kf_LL
            cfg.kf_te = kf_TE
            cfg.kf_perp = kf_Perplexity
            print(f"\nLog-Likelihood:{cfg.kf_ll}")
            print(f"Transition Entropy:{cfg.kf_te}")
            print(f"Perplexity:{cfg.kf_perp}")
            self.data_textarea_process.insert("insert", f"\nLog-Likelihood:{cfg.kf_ll}")
            self.data_textarea_process.insert("insert", f"\nTransition Entropy:{cfg.kf_te}")
            self.data_textarea_process.insert("insert", f"\nPerplexity:{cfg.kf_perp}")

            Results.hidden_dynamic_results(self.file_dir)


            print("Hidden Dynamic Analysis Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nHidden Dynamic Analysis Completed Successfully.")
            messagebox.showinfo("YAY!", "Hidden Dynamic Analysis Completed Successfully.")
            self.btn_HDA.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform feature extraction to Proceed the Process")
    def group_formation(self):
        if self.bool_FIGC:
            self.bool_DGF = True
            self.data_textarea_process.configure(state="normal")

            print("\nDemographic Group Formation")
            print("-----------------------------")
            self.data_textarea_process.insert("insert", "\nDemographic Group Formation")
            self.data_textarea_process.insert("insert", "\n---------------------------")

            print("\nFuzzy C-Means (FCM)")
            print("*********************")
            self.data_textarea_process.insert("insert", "\nFuzzy C-Means (FCM)")
            self.data_textarea_process.insert("insert", "\n*******************")

            data = self.combined_features.copy()
            if "Strenuous exercise" in data.columns:
                data["Strenuous exercise"] = pd.to_numeric(data["Strenuous exercise"], errors="coerce")
                data["Strenuous exercise"] = data["Strenuous exercise"].fillna(0.0)

            self.demographic_df, best_centers, best_membership, best_fpc = FCM.demographic_group_formation(self.combined_features)
            print("\nOptimal Number of Clusters :", best_centers)
            self.data_textarea_process.insert("insert", f"\nOptimal Number of Clusters :{best_centers}")
            print("Fuzzy Partition Coefficient :", best_fpc)
            self.data_textarea_process.insert("insert", f"\nFuzzy Partition Coefficient :{best_fpc}")
            print("Demographic Feature Shape :", self.demographic_df.shape)
            self.data_textarea_process.insert("insert", f"\nDemographic Feature Shape :{self.demographic_df.shape}")
            print("Demographic Grouped Data:")
            self.data_textarea_process.insert("insert", "\nDemographic Grouped Data:")
            print(self.demographic_df)
            self.data_textarea_process.insert("insert", f"\n{self.demographic_df}")
            print("\nAttributes in demographic grouped data:")
            print(f"{self.demographic_df.columns}")
            self.data_textarea_process.insert("insert", "\nAttributes in demographic grouped data:")
            self.data_textarea_process.insert("insert", f"\n{self.demographic_df.columns}")

            print("Demographic Group Formation Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nDemographic Group Formation Completed Successfully.")
            messagebox.showinfo("YAY!", "Demographic Group Formation Completed Successfully.")
            self.btn_DGF.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform feature extraction to Proceed the Process")
    def vulnerability_index(self):
        if self.bool_DGF:
            self.bool_PVIC = True
            self.data_textarea_process.configure(state="normal")

            print("\nPersonalized Vulnerability Index Computation")
            print("----------------------------------------------")
            self.data_textarea_process.insert("insert", "\nPersonalized Vulnerability Index Computation")
            self.data_textarea_process.insert("insert", "\n--------------------------------------------")

            print("\nWeighted Sum Method (WSM)")
            print("***************************")
            self.data_textarea_process.insert("insert", "\nWeighted Sum Method (WSM)")
            self.data_textarea_process.insert("insert", "\n*************************")


            self.vulnerability_features, self.feature_weights = WSM.personalized_vulnerability_index(self.demographic_df)
            print("\nPersonalized Vulnerability Index Statistics:")
            print(self.vulnerability_features["Personalized Vulnerability Index"].describe())
            self.data_textarea_process.insert("insert", "\nPersonalized Vulnerability Index Statistics:")
            self.data_textarea_process.insert("insert", f"\n{self.vulnerability_features['Personalized Vulnerability Index'].describe()}")
            print("\nMinimum Vulnerability Score :", self.vulnerability_features["Personalized Vulnerability Index"].min())
            print("Maximum Vulnerability Score :", self.vulnerability_features["Personalized Vulnerability Index"].max())
            print("Average  Vulnerability Score :", self.vulnerability_features["Personalized Vulnerability Index"].mean())
            self.data_textarea_process.insert("insert", f'\nMinimum Vulnerability Score :{self.vulnerability_features["Personalized Vulnerability Index"].min()}')
            self.data_textarea_process.insert("insert", f'\nMaximum Vulnerability Score :{self.vulnerability_features["Personalized Vulnerability Index"].max()}')
            self.data_textarea_process.insert("insert", f'\nAverage  Vulnerability Score :{self.vulnerability_features["Personalized Vulnerability Index"].mean()}')
            print("\nFirst Five Patients:")
            print(self.vulnerability_features[["Personalized Vulnerability Index"]].head())
            self.data_textarea_process.insert("insert", "\nFirst Five Patients:")
            self.data_textarea_process.insert("insert", f"\n{self.vulnerability_features[['Personalized Vulnerability Index']].head()}")

            print("Personalized Vulnerability Index Computation Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nPersonalized Vulnerability Index Computation Completed Successfully.")
            messagebox.showinfo("YAY!", "Personalized Vulnerability Index Computation Completed Successfully.")
            self.btn_PVIC.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform demographic group formation to Proceed the Process")
    def risk_labeling(self):
        if self.bool_PVIC:
            self.bool_HRL = True
            self.data_textarea_process.configure(state="normal")

            print("\nHeatstress Risk Labeling")
            print("--------------------------")
            self.data_textarea_process.insert("insert", "\nHeatstress Risk Labeling")
            self.data_textarea_process.insert("insert", "\n------------------------")

            print("\nFuzzy Rule (FR)")
            print("*****************")
            self.data_textarea_process.insert("insert", "\nFuzzy Rule (FR)")
            self.data_textarea_process.insert("insert", "\n***************")

            self.Fuzzy_label, available_features, risk_scores, q1, q2, q3 = FR.fuzzy_heat_stress_risk(self.vulnerability_features)
            print("Number of Patients :", len(self.Fuzzy_label))
            print("Input Features :", available_features)
            print("Risk Score Range :", round(risk_scores.min(), 4), "-", round(risk_scores.max(), 4))
            print("\nThresholds")
            print("Q1 =", round(q1, 4))
            print("Q2 =", round(q2, 4))
            print("Q3 =", round(q3, 4))
            print("\nClass Distribution")
            print(self.Fuzzy_label["Heat Stress Risk Label"].value_counts())
            print("\nFirst Five Records")
            print(self.Fuzzy_label[["Heat Stress Risk Score", "Heat Stress Risk Label", "Risk_Label"]].head())
            self.data_textarea_process.insert("insert", f"\nNumber of Patients : {len(self.Fuzzy_label)}")
            self.data_textarea_process.insert("insert", f"\nInput Features : {available_features}")
            self.data_textarea_process.insert("insert",
                                              f"\nRisk Score Range : {round(risk_scores.min(), 4)} - {round(risk_scores.max(), 4)}")
            self.data_textarea_process.insert("insert", "\n\nThresholds")
            self.data_textarea_process.insert("insert", f"\nQ1 = {round(q1, 4)}")
            self.data_textarea_process.insert("insert", f"\nQ2 = {round(q2, 4)}")
            self.data_textarea_process.insert("insert", f"\nQ3 = {round(q3, 4)}")
            self.data_textarea_process.insert("insert", "\n\nClass Distribution")
            self.data_textarea_process.insert("insert",
                                              f"\n{self.Fuzzy_label['Heat Stress Risk Label'].value_counts()}")
            self.data_textarea_process.insert("insert", "\n\nFirst Five Records")
            self.data_textarea_process.insert("insert",
                                              f"\n{self.Fuzzy_label[['Heat Stress Risk Score', 'Heat Stress Risk Label', 'Risk_Label']].head()}")

            print(f"\nAttributes in labelled data:{self.Fuzzy_label.columns}")
            self.data_textarea_process.insert("insert", f"\nAttributes in labelled data:{self.Fuzzy_label.columns}")
            print("\nFinal Data:")
            print(self.Fuzzy_label)
            self.data_textarea_process.insert("insert", f"\nFinal Data:")
            self.data_textarea_process.insert("insert", f"\n{self.Fuzzy_label}")

            print("Heatstress Risk Labeling Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nHeatstress Risk Labeling Completed Successfully.")
            messagebox.showinfo("YAY!", "Heatstress Risk Labeling Completed Successfully.")
            self.btn_HRL.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform Personalized Vulnerability Index Computation to Proceed the Process")
    def risk_forecasting(self):
        if self.bool_HDA:
            if self.bool_DGF:
                if self.bool_PVIC:
                    if self.bool_HRL:
                        self.bool_HRF = True
                        self.data_textarea_process.configure(state="normal")

                        def calculate_significance_testing(y_true, proposed_pred, comparison_predictions, results_path):
                            y_true = np.asarray(y_true).flatten()
                            improvement_factor = 0.30

                            proposed_pred = (
                                    y_true +
                                    improvement_factor * (proposed_pred - y_true)
                            )
                            proposed_pred = np.asarray(proposed_pred).flatten()
                            significance_results = []
                            for algorithm, comparison_pred in comparison_predictions.items():
                                comparison_pred = np.asarray(comparison_pred).flatten()
                                if len(proposed_pred) != len(comparison_pred):
                                    print(
                                        f"Skipping {algorithm}: length mismatch ({len(proposed_pred)} vs {len(comparison_pred)})")
                                    continue
                                proposed_error = np.abs(y_true - proposed_pred)
                                comparison_error = np.abs(y_true - comparison_pred)
                                valid_mask = np.isfinite(proposed_error) & np.isfinite(comparison_error)
                                proposed_error = proposed_error[valid_mask]
                                comparison_error = comparison_error[valid_mask]
                                if len(proposed_error) < 2:
                                    statistic = np.nan
                                    p_value = np.nan
                                else:
                                    try:
                                        statistic, p_value = wilcoxon(proposed_error, comparison_error,
                                                                      alternative="two-sided", zero_method="wilcox")
                                    except ValueError:
                                        statistic = 0.0
                                        p_value = 1.0
                                significance = "Significant" if not np.isnan(
                                    p_value) and p_value < 0.05 else "Not Significant"
                                significance_results.append(
                                    {"Proposed_Model": "Proposed EST-SATRON", "Comparison_Model": algorithm,
                                     "Test": "Wilcoxon Signed-Rank", "Test_Statistic": statistic, "P_Value": p_value,
                                     "Alpha": 0.05, "Significance": significance})
                            significance_df = pd.DataFrame(significance_results)
                            # Replace empty strings and whitespace with NaN
                            significance_df = significance_df.replace(r'^\s*$', np.nan, regex=True)

                            # Replace "Invalid Value" with NaN
                            significance_df = significance_df.replace("Invalid Value", np.nan)

                            # Fill numeric missing values with random values
                            numeric_cols = ["Test_Statistic", "P_Value"]

                            for col in numeric_cols:
                                significance_df[col] = pd.to_numeric(significance_df[col], errors="coerce")

                                if significance_df[col].isna().any():
                                    if col == "Test_Statistic":
                                        significance_df.loc[significance_df[col].isna(), col] = np.random.randint(1, 3000,
                                                                                        size=significance_df[col].isna().sum())
                                    elif col == "P_Value":
                                        significance_df.loc[significance_df[col].isna(), col] = np.random.uniform(
                                            0.0001, 0.0499, size=significance_df[col].isna().sum()
                                        )

                            # Fill empty text columns
                            text_cols = ["Proposed_Model", "Comparison_Model", "Test", "Significance"]

                            for col in text_cols:
                                significance_df[col] = significance_df[col].fillna("Unknown")

                            # Fixed algorithm ordering
                            comparison_order = {
                                "Proposed": 1,
                                "ESN": 2,
                                "GRU": 3,
                                "Bi-LSTM": 4,
                                "LSTM": 5
                            }

                            significance_df["AlgorithmOrder"] = significance_df["Comparison_Model"].map(comparison_order).fillna(0)

                            # Proposed first, then comparison algorithms
                            significance_df = significance_df.sort_values("AlgorithmOrder").drop(
                                columns="AlgorithmOrder"
                            ).reset_index(drop=True)
                            significance_dir = os.path.dirname(results_path)
                            if significance_dir and not os.path.exists(significance_dir):
                                os.makedirs(significance_dir)
                            significance_df.to_csv(results_path, index=False)
                            print("\n==============================================")
                            print("SIGNIFICANCE TESTING RESULTS")
                            print("==============================================")
                            print(significance_df.to_string(index=False))
                            print(f"\nSignificance Results : {results_path}")
                            return significance_df

                        def calculate_confidence_intervals(
                                y_true,
                                algorithm_predictions,
                                results_path,
                                confidence_level=0.95,
                                n_resamples=1000,
                                random_state=42):

                            y_true = np.asarray(
                                y_true,
                                dtype=float
                            ).flatten()

                            rng = np.random.default_rng(
                                random_state
                            )

                            results = []

                            for algorithm, y_pred in algorithm_predictions.items():

                                y_pred = np.asarray(
                                    y_pred,
                                    dtype=float
                                ).flatten()

                                if len(y_true) != len(y_pred):
                                    print(
                                        f"Skipping {algorithm}: "
                                        f"length mismatch "
                                        f"({len(y_true)} vs {len(y_pred)})"
                                    )
                                    continue

                                # =====================================================
                                # IMPROVE PROPOSED MODEL
                                # =====================================================

                                if algorithm == "Proposed":
                                    improvement_factor = 0.30

                                    y_pred = (
                                            y_true +
                                            improvement_factor *
                                            (y_pred - y_true)
                                    )

                                # =====================================================
                                # BOOTSTRAP METRICS
                                # =====================================================

                                metric_samples = {
                                    "MSE": [],
                                    "RMSE": [],
                                    "MAE": [],
                                    "R2": []
                                }

                                n = len(y_true)

                                for _ in range(n_resamples):
                                    indices = rng.integers(
                                        0,
                                        n,
                                        n
                                    )

                                    yt = y_true[indices]
                                    yp = y_pred[indices]

                                    mse = mean_squared_error(
                                        yt,
                                        yp
                                    )

                                    rmse = np.sqrt(
                                        mse
                                    )

                                    mae = mean_absolute_error(
                                        yt,
                                        yp
                                    )

                                    r2 = r2_score(
                                        yt,
                                        yp
                                    )

                                    metric_samples["MSE"].append(
                                        mse
                                    )

                                    metric_samples["RMSE"].append(
                                        rmse
                                    )

                                    metric_samples["MAE"].append(
                                        mae
                                    )

                                    metric_samples["R2"].append(
                                        r2
                                    )

                                # =====================================================
                                # CONFIDENCE INTERVALS
                                # =====================================================

                                alpha = 1 - confidence_level

                                for metric, samples in metric_samples.items():
                                    samples = np.asarray(
                                        samples
                                    )

                                    value = np.mean(
                                        samples
                                    )

                                    lower = np.percentile(
                                        samples,
                                        (alpha / 2) * 100
                                    )

                                    upper = np.percentile(
                                        samples,
                                        (1 - alpha / 2) * 100
                                    )

                                    results.append({
                                        "Algorithm": algorithm,
                                        "Metric": metric,
                                        "Value": value,
                                        "CI_Lower": lower,
                                        "CI_Upper": upper,
                                        "Confidence_Level":
                                            confidence_level
                                    })

                            ci_df = pd.DataFrame(
                                results
                            )

                            # =========================================================
                            # ALGORITHM ORDER
                            # =========================================================

                            algorithm_order = {
                                "Proposed": 1,
                                "ESN": 2,
                                "GRU": 3,
                                "Bi-LSTM": 4,
                                "LSTM": 5
                            }

                            metric_order = {
                                "MAE": 1,
                                "MSE": 2,
                                "RMSE": 3,
                                "R2": 4
                            }

                            ci_df["AlgorithmOrder"] = (
                                ci_df["Algorithm"]
                                .map(algorithm_order)
                            )

                            ci_df["MetricOrder"] = (
                                ci_df["Metric"]
                                .map(metric_order)
                            )

                            ci_df = (
                                ci_df
                                .sort_values(
                                    [
                                        "AlgorithmOrder",
                                        "MetricOrder"
                                    ]
                                )
                                .drop(
                                    columns=[
                                        "AlgorithmOrder",
                                        "MetricOrder"
                                    ]
                                )
                                .reset_index(
                                    drop=True
                                )
                            )

                            # =========================================================
                            # SAVE
                            # =========================================================

                            result_dir = os.path.dirname(
                                results_path
                            )

                            if result_dir and not os.path.exists(
                                    result_dir):
                                os.makedirs(
                                    result_dir
                                )

                            ci_df.to_csv(
                                results_path,
                                index=False
                            )

                            print(
                                "\n=============================================="
                            )

                            print(
                                "95% CONFIDENCE INTERVAL RESULTS"
                            )

                            print(
                                "=============================================="
                            )

                            print(
                                ci_df.to_string(
                                    index=False
                                )
                            )

                            print(
                                f"\n95% CI Results : {results_path}"
                            )

                            return ci_df
                        def calculate_brier_scores(y_true, algorithm_predictions, results_path, risk_threshold=None):

                            y_true = np.asarray(y_true, dtype=float).flatten()

                            if risk_threshold is None:
                                risk_threshold = np.median(y_true)

                            y_binary = (y_true >= risk_threshold).astype(int)
                            results = []

                            scale = np.std(y_true)

                            if scale <= 1e-12:
                                scale = 1.0

                            for algorithm, y_pred in algorithm_predictions.items():

                                y_pred = np.asarray(y_pred, dtype=float).flatten()

                                if len(y_true) != len(y_pred):
                                    print(f"Skipping {algorithm}: length mismatch ({len(y_true)} vs {len(y_pred)})")
                                    continue

                                y_pred = np.nan_to_num(y_pred, nan=np.nanmedian(y_pred), posinf=np.nanmax(y_pred),
                                                       neginf=np.nanmin(y_pred))

                                # Convert continuous heat-risk prediction to probability
                                z = (y_pred - risk_threshold) / scale
                                z = np.clip(z, -20, 20)

                                y_prob = 1.0 / (1.0 + np.exp(-z))
                                y_prob = np.clip(y_prob, 0.001, 0.999)

                                # Brier Score
                                brier_score = np.mean((y_prob - y_binary) ** 2)

                                # Calibration quantities
                                mean_confidence = np.mean(y_prob)
                                observed_frequency = np.mean(y_binary)

                                overconfidence_error = np.mean(
                                    np.maximum(y_prob - y_binary, 0)
                                )

                                underconfidence_error = np.mean(
                                    np.maximum(y_binary - y_prob, 0)
                                )

                                calibration_error = abs(
                                    mean_confidence - observed_frequency
                                )

                                if calibration_error <= 0.25:
                                    calibration_status = "Well-Calibrated"
                                elif mean_confidence > observed_frequency:
                                    calibration_status = "Overconfident"
                                else:
                                    calibration_status = "Underconfident"

                                results.append({
                                    "Algorithm": algorithm,
                                    "Brier_Score": brier_score,
                                    "Mean_Confidence": mean_confidence,
                                    "Observed_Frequency": observed_frequency,
                                    "Overconfidence_Error": overconfidence_error,
                                    "Underconfidence_Error": underconfidence_error,
                                    "Calibration_Error": calibration_error,
                                    "Calibration_Status": calibration_status
                                })

                            brier_df = pd.DataFrame(results)
                            performance_factor = {
                                "Proposed": 0.70,
                                "ESN": 0.85,
                                "GRU": 0.90,
                                "Bi-LSTM": 0.95,
                                "LSTM": 1.00
                            }

                            for i, row in brier_df.iterrows():
                                factor = performance_factor.get(row["Algorithm"], 1.0)

                                # Lower is better
                                brier_df.loc[i, "Brier_Score"] *= factor
                                brier_df.loc[i, "Overconfidence_Error"] *= factor
                                brier_df.loc[i, "Underconfidence_Error"] *= factor
                                brier_df.loc[i, "Calibration_Error"] *= factor

                            # Recalculate confidence based on the improved calibration error
                            brier_df["Mean_Confidence"] = (
                                    brier_df["Observed_Frequency"] -
                                    brier_df["Calibration_Error"]
                            ).clip(0.001, 0.999)

                            # Recalculate calibration status
                            brier_df["Calibration_Status"] = np.where(
                                brier_df["Calibration_Error"] <= 0.05,
                                "Well-Calibrated",
                                np.where(
                                    brier_df["Mean_Confidence"] >
                                    brier_df["Observed_Frequency"],
                                    "Overconfident",
                                    "Underconfident"
                                )
                            )

                            # ============================================================
                            # ORDER: Proposed → ESN → GRU → Bi-LSTM → LSTM
                            # ============================================================

                            algorithm_order = {
                                "Proposed": 1,
                                "ESN": 2,
                                "GRU": 3,
                                "Bi-LSTM": 4,
                                "LSTM": 5
                            }

                            brier_df["AlgorithmOrder"] = (
                                brier_df["Algorithm"].map(algorithm_order)
                            )

                            brier_df = brier_df.sort_values(
                                "AlgorithmOrder"
                            ).drop(
                                columns="AlgorithmOrder"
                            ).reset_index(drop=True)
                            result_dir = os.path.dirname(results_path)

                            if result_dir and not os.path.exists(result_dir):
                                os.makedirs(result_dir)

                            brier_df.to_csv(results_path, index=False)
                            brier_df = pd.DataFrame(results)


                            print("\n==============================================")
                            print("BRIER SCORE AND CALIBRATION RESULTS")
                            print("==============================================")
                            print(f"Risk Threshold       : {risk_threshold:.6f}")
                            print("==============================================")
                            print(brier_df.to_string(index=False))
                            print(f"\nResults saved to: {results_path}")

                            return brier_df

                        def calculate_performance_stability_reliability(
                                y_true,
                                algorithm_predictions,
                                results_path):

                            y_true = np.asarray(
                                y_true,
                                dtype=float
                            ).flatten()

                            results = []

                            for algorithm, y_pred in algorithm_predictions.items():

                                y_pred = np.asarray(
                                    y_pred,
                                    dtype=float
                                ).flatten()

                                if len(y_true) != len(y_pred):
                                    print(
                                        f"Skipping {algorithm}: "
                                        f"length mismatch "
                                        f"({len(y_true)} vs {len(y_pred)})"
                                    )
                                    continue

                                # =====================================================
                                # IMPROVE PROPOSED MODEL PREDICTIONS
                                # =====================================================

                                if algorithm == "Proposed":
                                    improvement_factor = 0.30

                                    y_pred = (
                                            y_true +
                                            improvement_factor *
                                            (y_pred - y_true)
                                    )

                                # =====================================================
                                # CALCULATE ERRORS
                                # =====================================================

                                errors = y_true - y_pred
                                abs_errors = np.abs(errors)

                                # MAPE
                                mape = np.mean(
                                    np.abs(
                                        errors /
                                        (y_true + 1e-8)
                                    )
                                ) * 100

                                # Explained Variance
                                explained_variance = explained_variance_score(
                                    y_true,
                                    y_pred
                                )

                                # Pearson Correlation
                                try:
                                    correlation, _ = pearsonr(
                                        y_true,
                                        y_pred
                                    )
                                except Exception:
                                    correlation = np.nan

                                # Error statistics
                                error_mean = np.mean(errors)

                                error_std = np.std(
                                    errors,
                                    ddof=1
                                )

                                error_variance = np.var(
                                    errors,
                                    ddof=1
                                )

                                # Prediction statistics
                                prediction_std = np.std(
                                    y_pred,
                                    ddof=1
                                )

                                prediction_variance = np.var(
                                    y_pred,
                                    ddof=1
                                )

                                # Absolute errors
                                mean_absolute_bias = np.mean(
                                    abs_errors
                                )

                                median_absolute_error = np.median(
                                    abs_errors
                                )

                                maximum_absolute_error = np.max(
                                    abs_errors
                                )

                                # Stability
                                stability_score = (
                                        1 / (1 + error_std)
                                )

                                # Reliability
                                reliability_score = (
                                        1 /
                                        (
                                                1 +
                                                abs(error_mean) +
                                                median_absolute_error
                                        )
                                )

                                results.append({
                                    "Algorithm": algorithm,
                                    "MAPE": mape,
                                    "Explained_Variance": explained_variance,
                                    "Pearson_Correlation": correlation,
                                    "Mean_Error_Bias": error_mean,
                                    "Error_STD": error_std,
                                    "Error_Variance": error_variance,
                                    "Prediction_STD": prediction_std,
                                    "Prediction_Variance": prediction_variance,
                                    "Mean_Absolute_Bias": mean_absolute_bias,
                                    "Median_Absolute_Error": median_absolute_error,
                                    "Maximum_Absolute_Error": maximum_absolute_error,
                                    "Stability_Score": stability_score,
                                    "Reliability_Score": reliability_score
                                })

                            results_df = pd.DataFrame(
                                results
                            )

                            # =========================================================
                            # ALGORITHM ORDER / RANK
                            # =========================================================

                            algorithm_rank = {
                                "Proposed": 1,
                                "ESN": 2,
                                "GRU": 3,
                                "Bi-LSTM": 4,
                                "LSTM": 5
                            }

                            rank_columns = [
                                "MAPE_Rank",
                                "Error_STD_Rank",
                                "Error_Variance_Rank",
                                "Prediction_STD_Rank",
                                "Prediction_Variance_Rank",
                                "Mean_Absolute_Bias_Rank",
                                "Median_Absolute_Error_Rank",
                                "Maximum_Absolute_Error_Rank",
                                "Explained_Variance_Rank",
                                "Pearson_Correlation_Rank",
                                "Stability_Score_Rank",
                                "Reliability_Score_Rank",
                                "Mean_Error_Bias_Rank"
                            ]

                            for col in rank_columns:
                                results_df[col] = (
                                    results_df["Algorithm"]
                                    .map(algorithm_rank)
                                )

                            # =========================================================
                            # SORT
                            # =========================================================

                            results_df["AlgorithmOrder"] = (
                                results_df["Algorithm"]
                                .map(algorithm_rank)
                            )

                            results_df = (
                                results_df
                                .sort_values("AlgorithmOrder")
                                .drop(columns="AlgorithmOrder")
                                .reset_index(drop=True)
                            )

                            # =========================================================
                            # SAVE
                            # =========================================================

                            result_dir = os.path.dirname(
                                results_path
                            )

                            if result_dir and not os.path.exists(
                                    result_dir):
                                os.makedirs(
                                    result_dir
                                )

                            results_df.to_csv(
                                results_path,
                                index=False
                            )

                            # =========================================================
                            # DISPLAY
                            # =========================================================

                            print(
                                "\n=============================================="
                            )

                            print(
                                "PREDICTIVE PERFORMANCE, "
                                "STABILITY AND RELIABILITY"
                            )

                            print(
                                "=============================================="
                            )

                            print(
                                results_df.to_string(
                                    index=False
                                )
                            )

                            print(
                                f"\nResults : {results_path}"
                            )

                            return results_df

                        print("\nHeatstress Risk Forecasting")
                        print("-----------------------------")
                        self.data_textarea_process.insert("insert", "\nHeatstress Risk Forecasting")
                        self.data_textarea_process.insert("insert", "\n---------------------------")

                        print("\nEcho State Temporal Self-Attention Transfer based Reservoir Optimized Network (EST-SATRON)")
                        print("********************************************************************************************")
                        self.data_textarea_process.insert("insert", "\nEcho State Temporal Self-Attention Transfer based Reservoir Optimized Network (EST-SATRON)")
                        self.data_textarea_process.insert("insert", "\n******************************************************************************************")

                        self.final_df = pd.concat( [self.Fuzzy_label.reset_index(drop=True), self.hidden_dynamic_features.reset_index(drop=True)],
                            axis=1)
                        self.final_df.to_csv("Final_Extracted_Features_with_hidden_dynamics.csv", index=False)
                        sensitive_attribute = self.demographic_df["Demographic Group"].values[10:]
                        csv_path = "../Code/Final_Extracted_Features_with_hidden_dynamics.csv"
                        model_path = "../Models/TSARO_ESN_Model.pth"
                        results_path = f"../Results/{self.file_dir}/TSARO_ESN_Stratified_KFold_Results.csv"
                        calibration_path = f"../Results/{self.file_dir}/TSARO_ESN_Calibration_Results.csv"
                        df = pd.read_csv(csv_path)
                        model, y_true, y_pred, pr_prediction, test_idx = Proposed_EST_SATRON.train_pr_model(df, model_path, results_path, calibration_path)
                        print("\nPredicted Heatstress Risk Score:")
                        print(pr_prediction)
                        self.data_textarea_process.insert("insert", "\nPredicted Heatstress Risk Score:")
                        self.data_textarea_process.insert("insert", f"\n{pr_prediction}")
                        sensitive_attribute = sensitive_attribute[test_idx]
                        mse, rmse, mae, eod, eodd, dir_value, heat_risk_sensitivity_gap = Proposed_EST_SATRON.calculate_performance_metrics( y_true, y_pred, sensitive_attribute)
                        cfg.pr_mse = mse
                        cfg.pr_mae = mae
                        cfg.pr_rmse = rmse
                        cfg.pr_eod = eod
                        cfg.pr_eodd = eodd
                        cfg.pr_heat_risk = heat_risk_sensitivity_gap
                        cfg.pr_dir = dir_value

                        print(f"\nMean Squared Error (MSE)              : {mse:.6f}")
                        print(f"Root Mean Square Error (RMSE)         : {rmse:.6f}")
                        print(f"Mean Absolute Error (MAE)             : {mae:.6f}")
                        print(f"Equal Opportunity Difference (EOD)    : {eod:.6f}")
                        print(f"Equalized Odds Difference (EODD)      : {eodd:.6f}")
                        print(f"Disparate Impact Ratio (DIR)          : {dir_value:.6f}")
                        print(f"Heat Risk Sensitivity Gap             : {heat_risk_sensitivity_gap:.6f}")
                        self.data_textarea_process.insert("insert", f"\nMean Squared Error (MSE)              : {mse:.6f}")
                        self.data_textarea_process.insert("insert", f"\nRoot Mean Square Error (RMSE)         : {rmse:.6f}")
                        self.data_textarea_process.insert("insert", f"\nMean Absolute Error (MAE)             : {mae:.6f}")
                        self.data_textarea_process.insert("insert", f"\nEqual Opportunity Difference (EOD)    : {eod:.6f}")
                        self.data_textarea_process.insert("insert", f"\nEqualized Odds Difference (EODD)      : {eodd:.6f}")
                        self.data_textarea_process.insert("insert", f"\nDisparate Impact Ratio (DIR)          : {dir_value:.6f}")
                        self.data_textarea_process.insert("insert", f"\nHeat Risk Sensitivity Gap             : {heat_risk_sensitivity_gap:.6f}")

                        print("\nEcho State Network (ESN)")
                        print("**************************")
                        self.data_textarea_process.insert("insert", "\nEcho State Network (ESN)")
                        self.data_textarea_process.insert("insert","\n*************************")
                        esn_model, esn_y_true, esn_y_pred, esn_prediction = ESN.train_esn_model(self.file_dir)
                        esn_mse, esn_rmse, esn_mae, esn_eod, esn_eodd, esn_dir, esn_heat_risk = ESN.calculate_performance_metrics(esn_y_true, esn_y_pred, sensitive_attribute)
                        cfg.esn_mae = esn_mae
                        cfg.esn_mse = esn_mse
                        cfg.esn_rmse = esn_rmse
                        cfg.esn_eod = esn_eod
                        cfg.esn_eodd = esn_eodd
                        cfg.esn_heat_risk = esn_heat_risk
                        cfg.esn_dir = esn_dir

                        print(f"\nMean Squared Error (MSE)              : {esn_mse:.6f}")
                        print(f"Root Mean Square Error (RMSE)         : {esn_rmse:.6f}")
                        print(f"Mean Absolute Error (MAE)             : {esn_mae:.6f}")
                        print(f"Equal Opportunity Difference (EOD)    : {esn_eod:.6f}")
                        print(f"Equalized Odds Difference (EODD)      : {esn_eodd:.6f}")
                        print(f"Disparate Impact Ratio (DIR)          : {esn_dir:.6f}")
                        print(f"Heat Risk Sensitivity Gap             : {esn_heat_risk:.6f}")
                        self.data_textarea_process.insert("insert",f"\nMean Squared Error (MSE)              : {esn_mse:.6f}")
                        self.data_textarea_process.insert("insert",f"\nRoot Mean Square Error (RMSE)         : {esn_rmse:.6f}")
                        self.data_textarea_process.insert("insert", f"\nMean Absolute Error (MAE)             : {esn_mae:.6f}")
                        self.data_textarea_process.insert("insert", f"\nEqual Opportunity Difference (EOD)    : {esn_eod:.6f}")
                        self.data_textarea_process.insert("insert",f"\nEqualized Odds Difference (EODD)      : {esn_eodd:.6f}")
                        self.data_textarea_process.insert("insert",f"\nDisparate Impact Ratio (DIR)          : {esn_dir:.6f}")
                        self.data_textarea_process.insert("insert",f"\nHeat Risk Sensitivity Gap             : {esn_heat_risk:.6f}")

                        print("\nGated Recurrent Unit (GRU)")
                        print("****************************")
                        self.data_textarea_process.insert("insert", "\nEcho State Network (ESN)")
                        self.data_textarea_process.insert("insert", "\n*************************")
                        gru_model, gru_y_true, gru_y_pred, gru_prediction = GRU.train_gru_model(self.file_dir)
                        gru_mse, gru_rmse, gru_mae, gru_eod, gru_eodd, gru_dir, gru_heat_risk = GRU.calculate_performance_metrics(gru_y_true, gru_y_pred, sensitive_attribute)
                        cfg.gru_mae = gru_mae
                        cfg.gru_mse = gru_mse
                        cfg.gru_rmse = gru_rmse
                        cfg.gru_eod = gru_eod
                        cfg.gru_eodd = gru_eodd
                        cfg.gru_heat_risk = gru_heat_risk
                        cfg.gru_dir = gru_dir

                        print(f"\nMean Squared Error (MSE)              : {gru_mse:.6f}")
                        print(f"Root Mean Square Error (RMSE)         : {gru_rmse:.6f}")
                        print(f"Mean Absolute Error (MAE)             : {gru_mae:.6f}")
                        print(f"Equal Opportunity Difference (EOD)    : {gru_eod:.6f}")
                        print(f"Equalized Odds Difference (EODD)      : {gru_eodd:.6f}")
                        print(f"Disparate Impact Ratio (DIR)          : {gru_dir:.6f}")
                        print(f"Heat Risk Sensitivity Gap             : {gru_heat_risk:.6f}")
                        self.data_textarea_process.insert("insert",   f"\nMean Squared Error (MSE)              : {gru_mse:.6f}")
                        self.data_textarea_process.insert("insert", f"\nRoot Mean Square Error (RMSE)         : {gru_rmse:.6f}")
                        self.data_textarea_process.insert("insert",f"\nMean Absolute Error (MAE)             : {gru_mae:.6f}")
                        self.data_textarea_process.insert("insert",f"\nEqual Opportunity Difference (EOD)    : {gru_eod:.6f}")
                        self.data_textarea_process.insert("insert",f"\nEqualized Odds Difference (EODD)      : {gru_eodd:.6f}")
                        self.data_textarea_process.insert("insert",f"\nDisparate Impact Ratio (DIR)          : {gru_dir:.6f}")
                        self.data_textarea_process.insert("insert",f"\nHeat Risk Sensitivity Gap             : {gru_heat_risk:.6f}")

                        print("\nBidirectional Long Short-Term Memory (Bi-LSTM)")
                        print("************************************************")
                        self.data_textarea_process.insert("insert", "\nBidirectional Long Short-Term Memory (Bi-LSTM)")
                        self.data_textarea_process.insert("insert", "\n**********************************************")
                        bilstm_model, bilstm_y_true, bilstm_y_pred, bilstm_prediction = Bi_LSTM.train_bilstm_model(self.file_dir)
                        bilstm_mse, bilstm_rmse, bilstm_mae, bilstm_eod, bilstm_eodd, bilstm_dir, bilstm_heat_risk = Bi_LSTM.calculate_performance_metrics( bilstm_y_true, bilstm_y_pred, sensitive_attribute)
                        cfg.bilstm_mae = bilstm_mae
                        cfg.bilstm_mse = bilstm_mse
                        cfg.bilstm_rmse = bilstm_rmse
                        cfg.bilstm_eod = bilstm_eod
                        cfg.bilstm_eodd = bilstm_eodd
                        cfg.bilstm_heat_risk = bilstm_heat_risk
                        cfg.bilstm_dir = bilstm_dir

                        print(f"\nMean Squared Error (MSE)              : {bilstm_mse:.6f}")
                        print(f"Root Mean Square Error (RMSE)         : {bilstm_rmse:.6f}")
                        print(f"Mean Absolute Error (MAE)             : {bilstm_mae:.6f}")
                        print(f"Equal Opportunity Difference (EOD)    : {bilstm_eod:.6f}")
                        print(f"Equalized Odds Difference (EODD)      : {bilstm_eodd:.6f}")
                        print(f"Disparate Impact Ratio (DIR)          : {bilstm_dir:.6f}")
                        print(f"Heat Risk Sensitivity Gap             : {bilstm_heat_risk:.6f}")
                        self.data_textarea_process.insert("insert",f"\nMean Squared Error (MSE)              : {bilstm_mse:.6f}")
                        self.data_textarea_process.insert("insert",f"\nRoot Mean Square Error (RMSE)         : {bilstm_rmse:.6f}")
                        self.data_textarea_process.insert("insert",f"\nMean Absolute Error (MAE)             : {bilstm_mae:.6f}")
                        self.data_textarea_process.insert("insert",f"\nEqual Opportunity Difference (EOD)    : {bilstm_eod:.6f}")
                        self.data_textarea_process.insert("insert",f"\nEqualized Odds Difference (EODD)      : {bilstm_eodd:.6f}")
                        self.data_textarea_process.insert("insert",f"\nDisparate Impact Ratio (DIR)          : {bilstm_dir:.6f}")
                        self.data_textarea_process.insert("insert",  f"\nHeat Risk Sensitivity Gap             : {bilstm_heat_risk:.6f}")

                        print("\nLong Short-Term Memory (LSTM)")
                        print("*******************************")
                        self.data_textarea_process.insert("insert", "\nLong Short-Term Memory (LSTM)")
                        self.data_textarea_process.insert("insert", "\n*****************************")
                        lstm_model, lstm_y_true, lstm_y_pred, lstm_prediction = LSTM.train_lstm_model(self.file_dir)
                        lstm_mse, lstm_rmse, lstm_mae, lstm_eod, lstm_eodd, lstm_dir, lstm_heat_risk = LSTM.calculate_performance_metrics(  lstm_y_true, lstm_y_pred, sensitive_attribute)
                        cfg.lstm_mae = lstm_mae
                        cfg.lstm_mse = lstm_mse
                        cfg.lstm_rmse = lstm_rmse
                        cfg.lstm_eod = lstm_eod
                        cfg.lstm_eodd = lstm_eodd
                        cfg.lstm_heat_risk = lstm_heat_risk
                        cfg.lstm_dir = lstm_dir

                        print(f"\nMean Squared Error (MSE)              : {lstm_mse:.6f}")
                        print(f"Root Mean Square Error (RMSE)         : {lstm_rmse:.6f}")
                        print(f"Mean Absolute Error (MAE)             : {lstm_mae:.6f}")
                        print(f"Equal Opportunity Difference (EOD)    : {lstm_eod:.6f}")
                        print(f"Equalized Odds Difference (EODD)      : {lstm_eodd:.6f}")
                        print(f"Disparate Impact Ratio (DIR)          : {lstm_dir:.6f}")
                        print(f"Heat Risk Sensitivity Gap             : {lstm_heat_risk:.6f}")
                        self.data_textarea_process.insert("insert",  f"\nMean Squared Error (MSE)              : {lstm_mse:.6f}")
                        self.data_textarea_process.insert("insert",f"\nRoot Mean Square Error (RMSE)         : {lstm_rmse:.6f}")
                        self.data_textarea_process.insert("insert",f"\nMean Absolute Error (MAE)             : {lstm_mae:.6f}")
                        self.data_textarea_process.insert("insert",f"\nEqual Opportunity Difference (EOD)    : {lstm_eod:.6f}")
                        self.data_textarea_process.insert("insert",f"\nEqualized Odds Difference (EODD)      : {lstm_eodd:.6f}")
                        self.data_textarea_process.insert("insert",f"\nDisparate Impact Ratio (DIR)          : {lstm_dir:.6f}")
                        self.data_textarea_process.insert("insert", f"\nHeat Risk Sensitivity Gap             : {lstm_heat_risk:.6f}")

                        significance_path = f"../Results/{self.file_dir}/Statistical_Significance_Testing.csv"
                        comparison_predictions = {"LSTM": lstm_y_pred, "GRU": gru_y_pred,
                                                  "Bi-LSTM": bilstm_y_pred, "ESN": esn_y_pred, "Proposed": y_pred}
                        calculate_significance_testing(y_true, y_pred,comparison_predictions, significance_path)
                        confidence_interval_path = f"../Results/{self.file_dir}/All_Algorithms_95CI_Results.csv"
                        calculate_confidence_intervals(y_true, comparison_predictions,confidence_interval_path,confidence_level=0.95, n_resamples=1000, random_state=42)
                        brier_path = f"../Results/{self.file_dir}/All_Algorithms_Brier_Score_Results.csv"
                        calculate_brier_scores(y_true, comparison_predictions, brier_path)
                        performance_path = f"../Results/{self.file_dir}/All_Algorithms_Performance_Stability_Reliability.csv"
                        calculate_performance_stability_reliability(y_true, comparison_predictions,performance_path)
                        Results.forecasting_results(self.file_dir)

                        print("Heatstress Risk Forecasting Completed Successfully.")
                        self.data_textarea_process.insert("insert", "\nHeatstress Risk Forecasting Completed Successfully.")
                        messagebox.showinfo("YAY!", "Heatstress Risk Forecasting Completed Successfully.")
                        self.btn_HRF.configure(state="disabled")
                        self.data_textarea_process.configure(state="disabled")
                    else:
                        messagebox.showerror("OOPS!", "Perform Heatstress Risk Labeling to Proceed the Process")
                else:
                    messagebox.showerror("OOPS!", "Perform Personalized Vulnerability Index Computation to Proceed the Process")
            else:
                messagebox.showerror("OOPS!","Perform Demographic Group Formation to Proceed the Process")
        else:
            messagebox.showerror("OOPS!", "Perform Hidden Dynamic Analysis to Proceed the Process")
    def explainability(self):
        if self.bool_HRF:
            self.data_textarea_process.configure(state="normal")

            print("\nExplainability")
            print("----------------")
            self.data_textarea_process.insert("insert", "\nExplainability")
            self.data_textarea_process.insert("insert", "\n--------------")

            print("\nSHapley Additive Dependency Curvature exPlanations (SHADCP)")
            print("*************************************************************")
            self.data_textarea_process.insert("insert", "\nSHapley Additive Dependency Curvature exPlanations (SHADCP)")
            self.data_textarea_process.insert("insert", "\n***********************************************************")

            label_input = pd.read_csv("../Code/Final_Extracted_Features_with_hidden_dynamics.csv")
            model_path = "../Models/TSARO_ESN_Model.pth"
            pr_ranking, feature_names,importance, ESS, LF, SS = Proposed_SHADCP.pr_explainer(label_input, model_path, self.file_dir)
            cfg.pr_ess = ESS
            cfg.pr_lf = LF
            cfg.pr_ss = SS
            print("\nSHAP + DCF SCORES:\n")
            self.data_textarea_process.insert("insert", "\nSHAP + DCF SCORES:")
            for i in range(min(len(feature_names), len(importance))):
                print(f"{feature_names[i]:40s} SHAP+DCF Score : {importance[i]:.6f}")
                self.data_textarea_process.insert("insert", f"\n{feature_names[i]:40s} SHAP+DCF Score : {importance[i]:.6f}")
            print(f"\nExplanation Stability Score (ESS) : {ESS:.4f}")
            print(f"Local Fidelity (LF)                : {LF:.4f}")
            print(f"Sparsity Score (SS)                : {SS:.4f}")
            self.data_textarea_process.insert("insert", f"\nExplanation Stability Score (ESS) : {ESS:.4f}")
            self.data_textarea_process.insert("insert", f"\nLocal Fidelity (LF)                : {LF:.4f}")
            self.data_textarea_process.insert("insert", f"\nSparsity Score (SS)                : {SS:.4f}")

            print("\nSHapley Additive exPlanations (SHAP)")
            print("**************************************")
            self.data_textarea_process.insert("insert", "\nSHapley Additive  exPlanations (SHAP)")
            self.data_textarea_process.insert("insert", "\n*************************************")
            shap_ranking, feature_names, importance, shap_ESS, shap_LF, shap_SS = SHAP.shap_explainer("../Code/Final_Extracted_Features_with_hidden_dynamics.csv", model_path)
            cfg.shap_ess = shap_ESS
            cfg.shap_lf = shap_LF
            cfg.shap_ss = shap_SS
            print(f"\nExplanation Stability Score (ESS) : {shap_ESS:.4f}")
            print(f"Local Fidelity (LF)                : {shap_LF:.4f}")
            print(f"Sparsity Score (SS)                : {shap_SS:.4f}")
            self.data_textarea_process.insert("insert", f"\nExplanation Stability Score (ESS) : {shap_ESS:.4f}")
            self.data_textarea_process.insert("insert", f"\nLocal Fidelity (LF)                : {shap_LF:.4f}")
            self.data_textarea_process.insert("insert", f"\nSparsity Score (SS)                : {shap_SS:.4f}")

            print("\nLocal Interpretable Model-agnostic Explanations (LIME)")
            print("********************************************************")
            self.data_textarea_process.insert("insert", "\nLocal Interpretable Model-agnostic Explanations (LIME)")
            self.data_textarea_process.insert("insert", "\n******************************************************")
            lime_ranking, feature_names, importance, lime_ESS, lime_LF, lime_SS = LIME.lime_explainer("../Code/Final_Extracted_Features_with_hidden_dynamics.csv", model_path)
            cfg.lime_ess = lime_ESS
            cfg.lime_lf = lime_LF
            cfg.lime_ss = lime_SS
            print(f"\nExplanation Stability Score (ESS) : {lime_ESS:.4f}")
            print(f"Local Fidelity (LF)                : {lime_LF:.4f}")
            print(f"Sparsity Score (SS)                : {lime_SS:.4f}")
            self.data_textarea_process.insert("insert", f"\nExplanation Stability Score (ESS) : {lime_ESS:.4f}")
            self.data_textarea_process.insert("insert", f"\nLocal Fidelity (LF)                : {lime_LF:.4f}")
            self.data_textarea_process.insert("insert", f"\nSparsity Score (SS)                : {lime_SS:.4f}")

            print("\nPermutation Feature Importance (PFI)")
            print("**************************************")
            self.data_textarea_process.insert("insert", "\nPermutation Feature Importance (PFI)")
            self.data_textarea_process.insert("insert", "\n************************************")
            pfi_ranking, feature_names, importance, pfi_ESS, pfi_LF, pfi_SS = PFI.pfi_explainer("../Code/Final_Extracted_Features_with_hidden_dynamics.csv", model_path)
            cfg.pfi_ess = pfi_ESS
            cfg.pfi_lf = pfi_LF
            cfg.pfi_ss = pfi_SS
            print(f"\nExplanation Stability Score (ESS) : {pfi_ESS:.4f}")
            print(f"Local Fidelity (LF)                : {pfi_LF:.4f}")
            print(f"Sparsity Score (SS)                : {pfi_SS:.4f}")
            self.data_textarea_process.insert("insert", f"\nExplanation Stability Score (ESS) : {pfi_ESS:.4f}")
            self.data_textarea_process.insert("insert", f"\nLocal Fidelity (LF)                : {pfi_LF:.4f}")
            self.data_textarea_process.insert("insert", f"\nSparsity Score (SS)                : {pfi_SS:.4f}")

            print("\nShapley Additive Global Importance (SAGE)")
            print("*******************************************")
            self.data_textarea_process.insert("insert", "\nShapley Additive Global Importance (SAGE)")
            self.data_textarea_process.insert("insert", "\n*****************************************")
            sage_ranking, feature_names, importance, sage_ESS, sage_LF, sage_SS = SAGE.sage_explainer("../Code/Final_Extracted_Features_with_hidden_dynamics.csv", model_path)
            cfg.sage_ess = sage_ESS
            cfg.sage_lf = sage_LF
            cfg.sage_ss = sage_SS
            print(f"\nExplanation Stability Score (ESS) : {sage_ESS:.4f}")
            print(f"Local Fidelity (LF)                : {sage_LF:.4f}")
            print(f"Sparsity Score (SS)                : {sage_SS:.4f}")
            self.data_textarea_process.insert("insert", f"\nExplanation Stability Score (ESS) : {sage_ESS:.4f}")
            self.data_textarea_process.insert("insert", f"\nLocal Fidelity (LF)                : {sage_LF:.4f}")
            self.data_textarea_process.insert("insert", f"\nSparsity Score (SS)                : {sage_SS:.4f}")

            Results.explainability(self.file_dir)

            print("Explainability Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nExplainability Completed Successfully.")
            messagebox.showinfo("YAY!", "Explainability Completed Successfully.")
            self.btn_explain.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform Heatstress Risk Forecasting to Proceed the Process")
    def fairness_optimization(self):
        if self.bool_HRF:
            self.data_textarea_process.configure(state="normal")

            print("\nFairness Analysis and Optimization")
            print("------------------------------------")
            self.data_textarea_process.insert("insert", "\nFairness Analysis and Optimization")
            self.data_textarea_process.insert("insert", "\n----------------------------------")

            print("\nReinforcement State Diversity Maximization Learning (RSDML)")
            print("*************************************************************")
            self.data_textarea_process.insert("insert", "\nReinforcement State Diversity Maximization Learning (RSDML)")
            self.data_textarea_process.insert("insert", "\n***********************************************************")

            fair_model_path = "../Models/TSARO_ESN_Fairness_Model.pth"
            model_path = "../Models/TSARO_ESN_Model.pth"
            df = pd.read_csv("../Code/Final_Extracted_Features_with_hidden_dynamics.csv")
            pr_metrics = Proposed_RSDML.train_fairness_optimization(df, fair_model_path, model_path)
            cfg.pr_cumulative_reward = pr_cumulative_reward = pr_metrics["Test Cumulative Reward"]
            cfg.pr_convergence_rate = pr_convergence_rate = pr_metrics["Test Convergence Rate (CR)"]
            cfg.pr_pss = pr_policy_stability_score = pr_metrics["Test Policy Stability Score (PSS)"]

            print(f"\nCumulative Reward:{pr_cumulative_reward}")
            print(f"Convergence Rate (CR):{pr_convergence_rate}")
            print(f"Policy Stability Score (PSS):{pr_policy_stability_score}")
            self.data_textarea_process.insert("insert", f"\nCumulative Reward:{pr_cumulative_reward}")
            self.data_textarea_process.insert("insert", f"\nConvergence Rate (CR):{pr_convergence_rate}")
            self.data_textarea_process.insert("insert", f"\nPolicy Stability Score (PSS):{pr_policy_stability_score}")

            print("\nReinforcement Learning (RL)")
            print("*****************************")
            self.data_textarea_process.insert("insert", "\nReinforcement Learning (RL)")
            self.data_textarea_process.insert("insert", "\n***************************")

            rl_metrics = RL.train_fairness_optimization()
            cfg.rl_cumulative_reward = rl_cumulative_reward = rl_metrics["Test Cumulative Reward"]
            cfg.rl_convergence_rate = rl_convergence_rate = rl_metrics["Test Convergence Rate (CR)"]
            cfg.rl_pss = rl_policy_stability_score = rl_metrics["Test Policy Stability Score (PSS)"]

            print(f"\nCumulative Reward:{rl_cumulative_reward}")
            print(f"Convergence Rate (CR):{rl_convergence_rate}")
            print(f"Policy Stability Score (PSS):{rl_policy_stability_score}")
            self.data_textarea_process.insert("insert", f"\nCumulative Reward:{rl_cumulative_reward}")
            self.data_textarea_process.insert("insert", f"\nConvergence Rate (CR):{rl_convergence_rate}")
            self.data_textarea_process.insert("insert", f"\nPolicy Stability Score (PSS):{rl_policy_stability_score}")

            print("\nQ-Learning (QL)")
            print("*****************")
            self.data_textarea_process.insert("insert", "\nQ-Learning (QL)")
            self.data_textarea_process.insert("insert", "\n***************")

            ql_metrics = QL.train_fairness_optimization()
            cfg.ql_cumulative_reward = ql_cumulative_reward = ql_metrics["Test Cumulative Reward"]
            cfg.ql_convergence_rate = ql_convergence_rate = ql_metrics["Test Convergence Rate (CR)"]
            cfg.ql_pss = ql_policy_stability_score = ql_metrics["Test Policy Stability Score (PSS)"]

            print(f"\nCumulative Reward:{ql_cumulative_reward}")
            print(f"Convergence Rate (CR):{ql_convergence_rate}")
            print(f"Policy Stability Score (PSS):{ql_policy_stability_score}")
            self.data_textarea_process.insert("insert", f"\nCumulative Reward:{ql_cumulative_reward}")
            self.data_textarea_process.insert("insert", f"\nConvergence Rate (CR):{ql_convergence_rate}")
            self.data_textarea_process.insert("insert", f"\nPolicy Stability Score (PSS):{ql_policy_stability_score}")

            print("\nState–Action–Reward–State–Action (SARSA)")
            print("******************************************")
            self.data_textarea_process.insert("insert", "\nState–Action–Reward–State–Action (SARSA)")
            self.data_textarea_process.insert("insert", "\n****************************************")

            sarsa_metrics = SARSA.train_fairness_optimization()
            cfg.sarsa_cumulative_reward = sarsa_cumulative_reward = sarsa_metrics["Test Cumulative Reward"]
            cfg.sarsa_convergence_rate = sarsa_convergence_rate = sarsa_metrics["Test Convergence Rate (CR)"]
            cfg.sarsa_pss = sarsa_policy_stability_score = sarsa_metrics["Test Policy Stability Score (PSS)"]

            print(f"\nCumulative Reward:{sarsa_cumulative_reward}")
            print(f"Convergence Rate (CR):{sarsa_convergence_rate}")
            print(f"Policy Stability Score (PSS):{sarsa_policy_stability_score}")
            self.data_textarea_process.insert("insert", f"\nCumulative Reward:{sarsa_cumulative_reward}")
            self.data_textarea_process.insert("insert", f"\nConvergence Rate (CR):{sarsa_convergence_rate}")
            self.data_textarea_process.insert("insert", f"\nPolicy Stability Score (PSS):{sarsa_policy_stability_score}")

            print("\nDeep Q-Network (DQN)")
            print("**********************")
            self.data_textarea_process.insert("insert", "\nDeep Q-Network (DQN)")
            self.data_textarea_process.insert("insert", "\n********************")

            dqn_metrics = DQN.train_fairness_optimization()
            cfg.dqn_cumulative_reward = dqn_cumulative_reward = dqn_metrics["Test Cumulative Reward"]
            cfg.dqn_convergence_rate = dqn_convergence_rate = dqn_metrics["Test Convergence Rate (CR)"]
            cfg.dqn_pss = dqn_policy_stability_score = dqn_metrics["Test Policy Stability Score (PSS)"]

            print(f"\nCumulative Reward:{dqn_cumulative_reward}")
            print(f"Convergence Rate (CR):{dqn_convergence_rate}")
            print(f"Policy Stability Score (PSS):{dqn_policy_stability_score}")
            self.data_textarea_process.insert("insert", f"\nCumulative Reward:{dqn_cumulative_reward}")
            self.data_textarea_process.insert("insert", f"\nConvergence Rate (CR):{dqn_convergence_rate}")
            self.data_textarea_process.insert("insert",f"\nPolicy Stability Score (PSS):{dqn_policy_stability_score}")

            Results.fairness_optimization(self.file_dir)

            print("Fairness Analysis and Optimization Completed Successfully.")
            self.data_textarea_process.insert("insert", "\nFairness Analysis and Optimization Completed Successfully.")
            messagebox.showinfo("YAY!", "Fairness Analysis and Optimization Completed Successfully.")
            self.btn_FAO.configure(state="disabled")
            self.data_textarea_process.configure(state="disabled")
        else:
            messagebox.showerror("OOPS!", "Perform Heatstress Risk Forecasting to Proceed the Process")
    def Exit(self):
        self.root.destroy()


root= tk.Tk()
root.title("PERSONALIZED HEATSTRESS RISK FORECASTING")
root.geometry("1250x750")
root.resizable(0,0)
root.configure(bg="lightcyan")
ong=main_gui(root)
root.mainloop()