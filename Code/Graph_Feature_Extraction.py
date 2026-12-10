import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import greedy_modularity_communities

def extract_graph_features(G):

    features = {}

    # =====================================================
    # Node-level Features
    # =====================================================

    features["Degree Centrality"] = nx.degree_centrality(G)
    features["Weighted Degree"] = dict(G.degree(weight="weight"))

    if G.is_directed():
        features["In-Degree"] = dict(G.in_degree(weight="weight"))
        features["Out-Degree"] = dict(G.out_degree(weight="weight"))
    else:
        features["In-Degree"] = dict(G.degree())
        features["Out-Degree"] = dict(G.degree())

    features["Betweenness Centrality"] = nx.betweenness_centrality(
        G,
        weight="weight"
    )

    features["Closeness Centrality"] = nx.closeness_centrality(G)

    try:
        features["Eigenvector Centrality"] = nx.eigenvector_centrality(
            G,
            weight="weight",
            max_iter=1000
        )
    except:
        features["Eigenvector Centrality"] = {}

    features["PageRank"] = nx.pagerank(
        G,
        weight="weight"
    )

    try:
        features["Katz Centrality"] = nx.katz_centrality(
            G,
            alpha=0.005,
            beta=1,
            max_iter=1000
        )
    except:
        features["Katz Centrality"] = {}

    features["Harmonic Centrality"] = nx.harmonic_centrality(G)

    UG = G.to_undirected()

    features["Local Clustering Coefficient"] = nx.clustering(
        UG,
        weight="weight"
    )

    features["Triangle Count"] = nx.triangles(UG)

    features["k-Core Number"] = nx.core_number(UG)

    # =====================================================
    # Community Features
    # =====================================================

    communities = list(greedy_modularity_communities(UG))

    community_dict = {}

    community_size = {}

    for idx, com in enumerate(communities):

        for node in com:
            community_dict[node] = idx
            community_size[node] = len(com)

    features["Community Membership"] = community_dict
    features["Community Size"] = community_size

    features["Modularity Score"] = nx.community.modularity(
        UG,
        communities
    )

    # =====================================================
    # Connectivity
    # =====================================================

    if nx.is_connected(UG):

        features["Node Connectivity"] = nx.node_connectivity(UG)

        features["Edge Connectivity"] = nx.edge_connectivity(UG)

    else:

        features["Node Connectivity"] = 0

        features["Edge Connectivity"] = 0

    features["Average Neighbor Degree"] = nx.average_neighbor_degree(
        G
    )

    # =====================================================
    # Graph-level Features
    # =====================================================

    features["Graph Density"] = nx.density(G)

    if nx.is_connected(UG):

        features["Average Path Length"] = nx.average_shortest_path_length(UG)

        features["Graph Diameter"] = nx.diameter(UG)

        features["Graph Radius"] = nx.radius(UG)

        features["Eccentricity"] = nx.eccentricity(UG)

    else:

        largest = UG.subgraph(max(nx.connected_components(UG), key=len))

        features["Average Path Length"] = nx.average_shortest_path_length(largest)

        features["Graph Diameter"] = nx.diameter(largest)

        features["Graph Radius"] = nx.radius(largest)

        features["Eccentricity"] = nx.eccentricity(largest)

    # =====================================================
    # Shortest Paths
    # =====================================================

    features["Shortest Path Distance"] = dict(
        nx.all_pairs_shortest_path_length(UG)
    )

    # =====================================================
    # Assortativity
    # =====================================================

    features["Assortativity Coefficient"] = nx.degree_assortativity_coefficient(
        UG
    )

    # =====================================================
    # Spectral Features
    # =====================================================

    A = nx.to_numpy_array(UG)

    eigvals = np.linalg.eigvals(A)

    features["Adjacency Matrix Eigenvalues"] = eigvals

    features["Spectral Radius"] = np.max(np.abs(eigvals))

    L = nx.laplacian_matrix(UG).todense()

    lap_eig = np.linalg.eigvals(L)

    features["Laplacian Eigenvalues"] = lap_eig

    if len(lap_eig) > 1:
        features["Algebraic Connectivity"] = np.sort(lap_eig)[1]
    else:
        features["Algebraic Connectivity"] = 0

    features["Laplacian Energy"] = np.sum(
        np.abs(
            lap_eig - np.mean(lap_eig)
        )
    )

    # =====================================================
    # Edge Weight Statistics
    # =====================================================

    weights = np.array(
        [d["weight"] for _, _, d in G.edges(data=True)]
    )

    features["Edge Weight Statistics"] = {
        "Mean": np.mean(weights),
        "Std": np.std(weights),
        "Min": np.min(weights),
        "Max": np.max(weights)
    }

    # =====================================================
    # Link Prediction Features
    # =====================================================

    common = {}

    jaccard = {}

    adamic = {}

    for u, v in G.edges():

        common[(u, v)] = len(
            list(nx.common_neighbors(UG, u, v))
        )

    for u, v, p in nx.jaccard_coefficient(
        UG
    ):
        jaccard[(u, v)] = p

    for u, v, p in nx.adamic_adar_index(
        UG
    ):
        adamic[(u, v)] = p

    features["Common Neighbor Count"] = common
    features["Jaccard Similarity"] = jaccard
    features["Adamic-Adar Index"] = adamic

    # =====================================================
    # Graph Entropy
    # =====================================================

    degree = np.array(
        [d for _, d in UG.degree()]
    )

    p = degree / np.sum(degree)

    features["Graph Entropy"] = -np.sum(
        p * np.log2(p + 1e-12)
    )

    # =====================================================
    # Network Efficiency
    # =====================================================

    features["Network Efficiency"] = nx.global_efficiency(
        UG
    )

    # =====================================================
    # Edge Betweenness
    # =====================================================

    features["Edge Betweenness Centrality"] = nx.edge_betweenness_centrality(
        G,
        weight="weight"
    )

    # =====================================================
    # Node Activity Score
    # =====================================================

    activity = {}

    deg = features["Degree Centrality"]

    btw = features["Betweenness Centrality"]

    pr = features["PageRank"]

    for node in G.nodes():

        activity[node] = (
            deg[node]
            + btw[node]
            + pr[node]
        ) / 3

    features["Node Activity Score"] = activity

    patient_features = {}

    # =====================================================
    # Node-level Features (Mean over all feature nodes)
    # =====================================================

    patient_features["Degree Centrality"] = np.mean(list(features["Degree Centrality"].values()))
    patient_features["Weighted Degree"] = np.mean(list(features["Weighted Degree"].values()))
    patient_features["In-Degree"] = np.mean(list(features["In-Degree"].values()))
    patient_features["Out-Degree"] = np.mean(list(features["Out-Degree"].values()))
    patient_features["Betweenness Centrality"] = np.mean(list(features["Betweenness Centrality"].values()))
    patient_features["Closeness Centrality"] = np.mean(list(features["Closeness Centrality"].values()))

    patient_features["Eigenvector Centrality"] = np.mean(
        list(features["Eigenvector Centrality"].values())
    ) if len(features["Eigenvector Centrality"]) > 0 else 0

    patient_features["PageRank Score"] = np.mean(list(features["PageRank"].values()))

    patient_features["Katz Centrality"] = np.mean(
        list(features["Katz Centrality"].values())
    ) if len(features["Katz Centrality"]) > 0 else 0

    patient_features["Harmonic Centrality"] = np.mean(list(features["Harmonic Centrality"].values()))
    patient_features["Local Clustering Coefficient"] = np.mean(list(features["Local Clustering Coefficient"].values()))
    patient_features["Triangle Count"] = np.mean(list(features["Triangle Count"].values()))
    patient_features["k-Core Number"] = np.mean(list(features["k-Core Number"].values()))
    patient_features["Community Membership"] = np.mean(list(features["Community Membership"].values()))
    patient_features["Community Size"] = np.mean(list(features["Community Size"].values()))
    patient_features["Average Neighbor Degree"] = np.mean(list(features["Average Neighbor Degree"].values()))
    patient_features["Node Activity Score"] = np.mean(list(features["Node Activity Score"].values()))

    patient_features["Eccentricity"] = np.mean(
        list(features["Eccentricity"].values())
    ) if isinstance(features["Eccentricity"], dict) else features["Eccentricity"]

    # =====================================================
    # Average Shortest Path
    # =====================================================

    sp_values = []

    for node in features["Shortest Path Distance"]:
        vals = list(features["Shortest Path Distance"][node].values())
        if len(vals) > 0:
            sp_values.append(np.mean(vals))

    patient_features["Average Shortest Path"] = np.mean(sp_values) if len(sp_values) > 0 else 0

    # =====================================================
    # Link Prediction Features
    # =====================================================

    patient_features["Common Neighbor Count"] = np.mean(
        list(features["Common Neighbor Count"].values())
    ) if len(features["Common Neighbor Count"]) > 0 else 0

    patient_features["Jaccard Similarity"] = np.mean(
        list(features["Jaccard Similarity"].values())
    ) if len(features["Jaccard Similarity"]) > 0 else 0

    patient_features["Adamic-Adar Index"] = np.mean(
        list(features["Adamic-Adar Index"].values())
    ) if len(features["Adamic-Adar Index"]) > 0 else 0

    patient_features["Edge Betweenness Centrality"] = np.mean(
        list(features["Edge Betweenness Centrality"].values())
    )

    # =====================================================
    # Graph-level Features
    # =====================================================

    patient_features["Graph Density"] = features["Graph Density"]
    patient_features["Average Path Length"] = features["Average Path Length"]
    patient_features["Graph Diameter"] = features["Graph Diameter"]
    patient_features["Graph Radius"] = features["Graph Radius"]
    patient_features["Node Connectivity"] = features["Node Connectivity"]
    patient_features["Edge Connectivity"] = features["Edge Connectivity"]
    patient_features["Modularity Score"] = features["Modularity Score"]
    patient_features["Assortativity Coefficient"] = features["Assortativity Coefficient"]
    patient_features["Spectral Radius"] = features["Spectral Radius"]
    patient_features["Algebraic Connectivity"] = features["Algebraic Connectivity"]
    patient_features["Laplacian Energy"] = features["Laplacian Energy"]
    patient_features["Graph Entropy"] = features["Graph Entropy"]
    patient_features["Network Efficiency"] = features["Network Efficiency"]

    # =====================================================
    # Spectral Statistics
    # =====================================================

    patient_features["Adjacency Eigenvalue Mean"] = np.mean(features["Adjacency Matrix Eigenvalues"]).real
    patient_features["Adjacency Eigenvalue Max"] = np.max(features["Adjacency Matrix Eigenvalues"]).real

    patient_features["Laplacian Eigenvalue Mean"] = np.mean(features["Laplacian Eigenvalues"]).real
    patient_features["Laplacian Eigenvalue Max"] = np.max(features["Laplacian Eigenvalues"]).real

    # =====================================================
    # Edge Weight Statistics
    # =====================================================

    patient_features["Edge Weight Mean"] = features["Edge Weight Statistics"]["Mean"]
    patient_features["Edge Weight Std"] = features["Edge Weight Statistics"]["Std"]
    patient_features["Edge Weight Min"] = features["Edge Weight Statistics"]["Min"]
    patient_features["Edge Weight Max"] = features["Edge Weight Statistics"]["Max"]

    # =====================================================
    # Return one row per patient
    # =====================================================

    graph_feature_df = pd.DataFrame([patient_features])

    return graph_feature_df

