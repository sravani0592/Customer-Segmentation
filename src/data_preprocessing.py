# src/data_preprocessing.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(path):
    df = pd.read_csv(path)

    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    return df