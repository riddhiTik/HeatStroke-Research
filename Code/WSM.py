import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def personalized_vulnerability_index(features):

    if isinstance(features, pd.DataFrame):
        X = features.copy()
    else:
        X = pd.DataFrame(features)

    X = X.copy()
    # Convert categorical features into numeric
    for col in X.columns:
        if isinstance(X[col], pd.DataFrame):
            for subcol in X[col].columns:
                X[subcol] = pd.Categorical(X[subcol]).codes if X[subcol].dtype == object else X[subcol]
        else:
            if X[col].dtype == object:
                X[col] = pd.Categorical(X[col]).codes

    X = X.fillna(0)

    scaler = MinMaxScaler()

    X_norm = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # ---------------------------------------------------
    # Automatic Feature Weight Computation
    # ---------------------------------------------------

    feature_variance = X_norm.var(axis=0).values

    if np.sum(feature_variance) == 0:
        weights = np.ones(len(feature_variance)) / len(feature_variance)
    else:
        weights = feature_variance / np.sum(feature_variance)

    weight_df = pd.DataFrame({
        "Feature": X.columns,
        "Weight": weights
    })

    # ---------------------------------------------------
    # Weighted Sum Method
    # ---------------------------------------------------

    vulnerability_score = np.dot(X_norm.values, weights)

    final_df = X.copy()

    final_df["Personalized Vulnerability Index"] = vulnerability_score

    weight_df.to_csv("Feature_Weights.csv", index=False)

    final_df.to_csv("Personalized_Vulnerability_Index.csv", index=False)

    print("\nFeature Weight Shape :", weight_df.shape)
    print("Final Output Shape :", final_df.shape)

    return final_df, weight_df