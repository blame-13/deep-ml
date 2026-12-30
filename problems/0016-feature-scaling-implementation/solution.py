import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    standardized_data = StandardScaler().fit_transform(data)
    normalized_data = MinMaxScaler().fit_transform(data)
    return standardized_data, normalized_data