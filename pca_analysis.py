import pandas as pd

def analyze_pca(pca, original_feature_names, top_n_components=5, top_n_features=5):
    """
    Analyzes and prints the top contributing features for the top principal components.

    Args:
        pca (sklearn.decomposition.PCA): The fitted PCA object.
        original_feature_names (list): List of original feature names.
        top_n_components (int): Number of top principal components to analyze.
        top_n_features (int): Number of top contributing features to show for each component.
    """
    print("\n--- PCA Interpretation: Top Contributing Features ---")

    # Get the importance of each feature for each component
    components = pd.DataFrame(pca.components_, columns=original_feature_names, index=[f'PC_{i+1}' for i in range(pca.n_components_)])

    for i in range(top_n_components):
        pc_name = f'PC_{i+1}'
        print(f"\n--- {pc_name} ---")
        
        # Get the absolute weights of features for the current component
        component = components.loc[pc_name].abs().sort_values(ascending=False)
        
        # Print the top N features
        print(component.head(top_n_features))
