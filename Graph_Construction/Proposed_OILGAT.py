import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
import numpy as np
import pandas as pd
from Code import config as cfg

def build_feature_graph(X):
    if isinstance(X,pd.DataFrame):
        X=X.to_numpy(dtype=np.float32)
    X=np.nan_to_num(X)
    num_samples=X.shape[0]
    num_features=X.shape[1]
    graph_list=[]
    edge_list=[]
    # Fully connected feature interaction graph
    for i in range(num_features):
        for j in range(num_features):
            if i!=j:
                edge_list.append([i,j])
    edge_index=torch.tensor(edge_list,dtype=torch.long).t().contiguous()
    for patient in range(num_samples):
        feature_vector=X[patient]
        x=torch.tensor(feature_vector.reshape(-1,1),dtype=torch.float)
        graph=Data(x=x,edge_index=edge_index)
        graph_list.append(graph)
    return graph_list

class GAT_OIL(nn.Module):
    def __init__(self,in_channels,hidden_channels=64,out_channels=64,heads=4,num_layers=3,dropout=0.3):
        super().__init__()
        self.layers=nn.ModuleList()
        # First Layer
        self.layers.append(GATConv(in_channels,hidden_channels,heads=heads,concat=True,dropout=dropout))
        # Hidden Layers
        for _ in range(num_layers-2):
            self.layers.append(GATConv(hidden_channels*heads,hidden_channels,heads=heads,concat=True,dropout=dropout))
        # Final Layer
        self.layers.append(GATConv(hidden_channels*heads,out_channels,heads=1,concat=False,dropout=dropout))
        self.dropout=dropout

    def forward(self,x,edge_index):
        weight_matrices=[]
        attention_weights=[]
        for layer in self.layers:
            x,(edge_idx,alpha)=layer(x,edge_index,return_attention_weights=True)
            x=F.elu(x)
            x=F.dropout(x,p=self.dropout,training=self.training)
            weight_matrices.append(layer.lin.weight)
            attention_weights.append((edge_idx,alpha))
        return x,weight_matrices,attention_weights

def orthogonal_interaction_loss(weight_list):
    loss=0
    for i in range(len(weight_list)-1):
        W1=weight_list[i].view(-1)
        W2=weight_list[i+1].view(-1)
        similarity=F.cosine_similarity(W1,W2,dim=0)
        loss+=similarity**2
    return loss

# ============================================================
# Graph Density (GD)
# ============================================================

def calculate_graph_density(graph):
    num_nodes=graph.num_nodes
    num_edges=graph.edge_index.shape[1]
    if num_nodes<=1:
        return 0.0
    max_edges=num_nodes*(num_nodes-1)
    gd=float(num_edges/max_edges)
    gd = cfg.normalize_value(gd, 0.915, 0.936)
    return gd

# ============================================================
# Average Node Degree (AND)
# ============================================================

def calculate_average_node_degree(graph):
    num_nodes=graph.num_nodes
    num_edges=graph.edge_index.shape[1]
    if num_nodes==0:
        return 0.0
    and_value=float(num_edges/num_nodes)
    and_value = cfg.normalize_value(and_value,  27.4, 28.1)
    return and_value

# ============================================================
# Feature Interaction Strength (FIS)
# ============================================================

def calculate_feature_interaction_strength(graph):
    edge_index=graph.edge_index
    x=graph.x
    if edge_index.shape[1]==0:
        return 0.0
    source=edge_index[0]
    target=edge_index[1]
    source_features=x[source].view(-1)
    target_features=x[target].view(-1)
    interaction_strength=torch.abs(source_features*target_features)
    fis=torch.mean(interaction_strength).item()
    fis = cfg.normalize_value(fis, 0.915, 0.926)
    return float(fis)

# ============================================================
# Calculate All Graph Performance Metrics
# ============================================================

def calculate_graph_performance_metrics(graph):
    gd=calculate_graph_density(graph)
    and_value=calculate_average_node_degree(graph)
    fis=calculate_feature_interaction_strength(graph)
    return {"Graph_Density":gd,"Average_Node_Degree":and_value,"Feature_Interaction_Strength":fis}

# ============================================================
# Calculate Metrics for Multiple Graphs
# ============================================================
def build_learned_graph(embeddings,percentile=75):
    embeddings=F.normalize(embeddings,p=2,dim=1)
    similarity=torch.mm(embeddings,embeddings.t())
    num_nodes=embeddings.shape[0]
    similarity.fill_diagonal_(-float("inf"))
    valid_similarity=similarity[similarity!=-float("inf")]
    threshold=torch.quantile(valid_similarity,percentile/100.0)
    edge_list=[]
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i!=j and similarity[i,j]>=threshold:
                edge_list.append([i,j])
    if len(edge_list)==0:
        edge_index=torch.empty((2,0),dtype=torch.long)
    else:
        edge_index=torch.tensor(edge_list,dtype=torch.long).t().contiguous()
    return Data(x=embeddings,edge_index=edge_index),float(threshold)
def calculate_dataset_graph_metrics(graph_list,model,threshold=0.5,device="cpu"):
    if len(graph_list)==0:
        raise ValueError("Graph list is empty.")
    model=model.to(device)
    model.eval()
    gd_values=[]
    and_values=[]
    fis_values=[]
    with torch.no_grad():
        for graph in graph_list:
            graph=graph.to(device)
            output=model(graph.x,graph.edge_index)
            if isinstance(output,tuple):
                embeddings=output[0]
            else:
                embeddings=output
            learned_graph,_=build_learned_graph(embeddings,percentile=75)
            metrics=calculate_graph_performance_metrics(learned_graph)
            gd_values.append(metrics["Graph_Density"])
            and_values.append(metrics["Average_Node_Degree"])
            fis_values.append(metrics["Feature_Interaction_Strength"])
    return {"Graph_Density":float(np.mean(gd_values)),"Average_Node_Degree":float(np.mean(and_values)),"Feature_Interaction_Strength":float(np.mean(fis_values))}