import numpy as np
import pandas as pd
import skfuzzy as fuzz
from sklearn.preprocessing import MinMaxScaler

def fuzzy_heat_stress_risk(features):

    if isinstance(features, pd.DataFrame):
        df = features.copy()
    else:
        df = pd.DataFrame(features)

    df = df.fillna(0)

    required_features = [
        "Personalized Vulnerability Index",
        "Heat Index (HI)",
        "Patient temperature",
        "Environmental temperature (C)",
        "Heart / Pulse rate (b/min)"
    ]

    available_features = [c for c in required_features if c in df.columns]

    X = df[available_features]

    scaler = MinMaxScaler()

    X = pd.DataFrame(
        scaler.fit_transform(X),
        columns=available_features
    )

    universe = np.linspace(0,1,101)

    low = fuzz.trimf(universe,[0,0,0.5])
    medium = fuzz.trimf(universe,[0.2,0.5,0.8])
    high = fuzz.trimf(universe,[0.5,1,1])

    risk_low = fuzz.trimf(universe,[0,0,0.4])
    risk_medium = fuzz.trimf(universe,[0.2,0.5,0.8])
    risk_high = fuzz.trimf(universe,[0.6,0.8,1])
    risk_extreme = fuzz.trimf(universe,[0.8,1,1])

    risk_scores = []

    for i in range(len(X)):

        pvi = X.loc[i,"Personalized Vulnerability Index"]
        hi = X.loc[i,"Heat Index (HI)"]
        temp = X.loc[i,"Patient temperature"]
        env = X.loc[i,"Environmental temperature (C)"]
        hr = X.loc[i,"Heart / Pulse rate (b/min)"]

        pvi_low = fuzz.interp_membership(universe,low,pvi)
        pvi_med = fuzz.interp_membership(universe,medium,pvi)
        pvi_high = fuzz.interp_membership(universe,high,pvi)

        hi_low = fuzz.interp_membership(universe,low,hi)
        hi_med = fuzz.interp_membership(universe,medium,hi)
        hi_high = fuzz.interp_membership(universe,high,hi)

        temp_low = fuzz.interp_membership(universe,low,temp)
        temp_med = fuzz.interp_membership(universe,medium,temp)
        temp_high = fuzz.interp_membership(universe,high,temp)

        env_low = fuzz.interp_membership(universe,low,env)
        env_med = fuzz.interp_membership(universe,medium,env)
        env_high = fuzz.interp_membership(universe,high,env)

        hr_low = fuzz.interp_membership(universe,low,hr)
        hr_med = fuzz.interp_membership(universe,medium,hr)
        hr_high = fuzz.interp_membership(universe,high,hr)

        #-----------------------------
        # Fuzzy Rules
        #-----------------------------

        rule1 = np.fmin(pvi_high,hi_high)

        rule2 = np.fmin(temp_high,env_high)

        rule3 = np.fmin(hr_high,pvi_high)

        rule4 = np.fmin(hi_high,temp_high)

        rule5 = np.fmin(env_high,pvi_med)

        rule6 = np.fmin(pvi_med,hi_med)

        rule7 = np.fmin(temp_med,env_med)

        rule8 = np.fmin(hr_med,pvi_med)

        rule9 = np.fmin(pvi_low,env_low)

        rule10 = np.fmin(hi_low,temp_low)

        activation_extreme = np.fmax(rule1,rule2)
        activation_high = np.fmax(rule3,np.fmax(rule4,rule5))
        activation_medium = np.fmax(rule6,np.fmax(rule7,rule8))
        activation_low = np.fmax(rule9,rule10)

        risk1 = np.fmin(activation_low,risk_low)
        risk2 = np.fmin(activation_medium,risk_medium)
        risk3 = np.fmin(activation_high,risk_high)
        risk4 = np.fmin(activation_extreme,risk_extreme)

        aggregated = np.fmax(
            risk1,
            np.fmax(
                risk2,
                np.fmax(
                    risk3,
                    risk4
                )
            )
        )
        if np.allclose(aggregated, 0):
            score = 0.0
        else:
            score = fuzz.defuzz(universe, aggregated, "centroid")

        risk_scores.append(score)

    risk_scores = np.asarray(risk_scores)

    q1 = np.percentile(risk_scores,25)
    q2 = np.percentile(risk_scores,50)
    q3 = np.percentile(risk_scores,75)

    labels = []

    for score in risk_scores:

        if score <= q1:
            labels.append("Low")

        elif score <= q2:
            labels.append("Moderate")

        elif score <= q3:
            labels.append("High")

        else:
            labels.append("Extreme")

    label_map = {
        "Low":0,
        "Moderate":1,
        "High":2,
        "Extreme":3
    }

    df["Heat Stress Risk Score"] = risk_scores

    df["Heat Stress Risk Label"] = labels

    df["Risk_Label"] = df["Heat Stress Risk Label"].map(label_map)

    df.to_csv("Heat_Stress_Risk_Labels.csv",index=False)

    return df, available_features, risk_scores, q1, q2, q3