import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def orthogonalize_features(df_features):
    """
    Orthogonalizes features using Principal Component Analysis (PCA).

    Args:
        df_features (pd.DataFrame): DataFrame with features.

    Returns:
        pd.DataFrame: DataFrame with orthogonal features (principal components).
        sklearn.decomposition.PCA: The fitted PCA object.
    """
    print("Orthogonalizing features using PCA...")

    # Standardize the features before applying PCA
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(df_features)

    # Apply PCA
    pca = PCA()
    principal_components = pca.fit_transform(features_scaled)

    # Create a new DataFrame with the principal components
    df_pca = pd.DataFrame(data=principal_components, 
                            index=df_features.index, 
                            columns=[f'PC_{i+1}' for i in range(principal_components.shape[1])])

    print("Features orthogonalized successfully.")
    return df_pca, pca
