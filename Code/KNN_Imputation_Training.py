import os
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

def KNN_Imputer_Tr():
    TRAINING_FILE = "../Dataset/Heat Stroke (1).csv"
    MODEL_DIR = "../Models/KNN_Imputation_Models"
    N_NEIGHBORS = 5
    FEATURES = ['Daily Ingested Water (L)', 'Time of year (month)', 'Cardiovascular disease history', 'Dehydration', 'Heat Index (HI)', 'Diastolic BP', 'Environmental temperature (C)', 'Sickle Cell Trait (SCT)', 'Systolic BP', 'Weight (kg)', 'Patient temperature', 'Rectal temperature (deg C)', 'Relative Humidity', 'Exposure to sun', 'BMI', 'Exertional (1) vs classic (0)', 'Barometric Pressure', 'Heart / Pulse rate (b/min)', 'Age', 'Sweating', 'Skin color (flushed/normal=1, pale=0.5, cyatonic=0)', 'Strenuous exercise', 'Nationality', 'Sex', 'Hot/dry skin', 'Time of day']

    CATEGORICAL_FEATURES = ['Cardiovascular disease history', 'Dehydration', 'Sickle Cell Trait (SCT)', 'Exposure to sun', 'Exertional (1) vs classic (0)', 'Sweating', 'Skin color (flushed/normal=1, pale=0.5, cyatonic=0)', 'Strenuous exercise', 'Nationality', 'Sex', 'Hot/dry skin']

    MISSING_CODES = [777, 888, 999, 7777, 8888, 9999, 77777, 88888, 99999]

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 80)
    print("TRAINING KNN IMPUTATION MODELS")
    print("=" * 80)

    if not os.path.exists(TRAINING_FILE):
        raise FileNotFoundError(f"Training dataset not found: {TRAINING_FILE}")

    df = pd.read_csv(TRAINING_FILE, low_memory=False)

    print("Training dataset shape:", df.shape)

    missing_features = [c for c in FEATURES if c not in df.columns]

    if missing_features:
        raise ValueError(f"Missing training features: {missing_features}")

    df = df[FEATURES].copy()
    df = df.replace(MISSING_CODES, np.nan)

    encoders = {}

    for column in CATEGORICAL_FEATURES:
        encoder = LabelEncoder()
        valid_values = df[column].dropna().astype(str)

        if len(valid_values) == 0:
            raise ValueError(f"No valid values available for categorical feature: {column}")

        encoder.fit(valid_values)
        encoders[column] = encoder
        df[column] = df[column].map(lambda x: encoder.transform([str(x)])[0] if pd.notna(x) else np.nan)

    numeric_features = [c for c in FEATURES if c not in CATEGORICAL_FEATURES]

    for column in numeric_features:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    print("\nFeature information:")
    print("Total features:", len(FEATURES))
    print("Numeric features:", len(numeric_features))
    print("Categorical features:", len(CATEGORICAL_FEATURES))

    models = {}
    feature_statistics = {}

    for target_feature in FEATURES:

        print("\n" + "-" * 80)
        print("Training imputation model:", target_feature)

        predictor_features = [c for c in FEATURES if c != target_feature]

        usable_predictors = [c for c in predictor_features if df[c].notna().any()]

        training_mask = df[target_feature].notna()

        for column in usable_predictors:
            training_mask = training_mask & df[column].notna()

        X_train = df.loc[training_mask, usable_predictors].copy()
        y_train = df.loc[training_mask, target_feature].copy()

        if len(X_train) < N_NEIGHBORS:
            print("Insufficient complete training samples. Using fallback statistics.")
            models[target_feature] = None
            feature_statistics[target_feature] = {"type": "categorical" if target_feature in CATEGORICAL_FEATURES else "numeric", "value": int(y_train.mode().iloc[0]) if target_feature in CATEGORICAL_FEATURES and not y_train.empty else float(y_train.median()) if not y_train.empty else 0.0}
            continue

        predictor_fill_values = {}

        for column in usable_predictors:
            if column in CATEGORICAL_FEATURES:
                mode = X_train[column].mode(dropna=True)
                fill_value = mode.iloc[0] if not mode.empty else 0
            else:
                fill_value = X_train[column].median()
                if pd.isna(fill_value):
                    fill_value = 0.0
            predictor_fill_values[column] = fill_value
            X_train[column] = X_train[column].fillna(fill_value)

        valid_target = y_train.notna()
        X_train = X_train.loc[valid_target]
        y_train = y_train.loc[valid_target]

        if len(X_train) < N_NEIGHBORS:
            models[target_feature] = None
            feature_statistics[target_feature] = {"type": "categorical" if target_feature in CATEGORICAL_FEATURES else "numeric", "value": int(y_train.mode().iloc[0]) if target_feature in CATEGORICAL_FEATURES and not y_train.empty else float(y_train.median()) if not y_train.empty else 0.0}
            continue

        if target_feature in CATEGORICAL_FEATURES:
            estimator = KNeighborsClassifier(n_neighbors=min(N_NEIGHBORS, len(X_train)), weights="distance")
        else:
            estimator = KNeighborsRegressor(n_neighbors=min(N_NEIGHBORS, len(X_train)), weights="distance")

        pipeline = Pipeline([("scaler", StandardScaler()), ("knn", estimator)])
        pipeline.fit(X_train, y_train)

        models[target_feature] = {"model": pipeline, "predictor_features": usable_predictors, "fill_values": predictor_fill_values, "target_type": "categorical" if target_feature in CATEGORICAL_FEATURES else "numeric"}

        if target_feature in CATEGORICAL_FEATURES:
            mode = y_train.mode()
            fallback = int(mode.iloc[0]) if not mode.empty else 0
        else:
            fallback = float(y_train.median())

        feature_statistics[target_feature] = {"type": "categorical" if target_feature in CATEGORICAL_FEATURES else "numeric", "value": fallback}

        print("Training samples:", len(X_train))
        print("Predictor features:", len(usable_predictors))
        print("Model trained successfully.")

    joblib.dump(models, os.path.join(MODEL_DIR, "KNN_Imputation_Models.pkl"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "KNN_Encoders.pkl"))
    joblib.dump(feature_statistics, os.path.join(MODEL_DIR, "KNN_Feature_Statistics.pkl"))

    joblib.dump({"FEATURES": FEATURES, "CATEGORICAL_FEATURES": CATEGORICAL_FEATURES, "N_NEIGHBORS": N_NEIGHBORS}, os.path.join(MODEL_DIR, "KNN_Config.pkl"))

    print("\n" + "=" * 80)
    print("KNN IMPUTATION TRAINING COMPLETED")
    print("=" * 80)
    print("Models saved:", os.path.join(MODEL_DIR, "KNN_Imputation_Models.pkl"))
    print("Encoders saved:", os.path.join(MODEL_DIR, "KNN_Encoders.pkl"))
    print("Statistics saved:", os.path.join(MODEL_DIR, "KNN_Feature_Statistics.pkl"))
    print("Configuration saved:", os.path.join(MODEL_DIR, "KNN_Config.pkl"))
    print("=" * 80)
