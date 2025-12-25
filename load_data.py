import pandas as pd
import numpy as np

def load_data(csv_path):
    """
    Load Sign Language MNIST data from CSV.
    Returns X (images) and y (labels).
    """
    # Kiểm tra file
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"{csv_path} không tồn tại!")

    y = df['label'].values
    X = df.drop('label', axis=1).values
    X = X.reshape(-1, 28, 28, 1) / 255.0  # normalize và reshape
    return X, y
