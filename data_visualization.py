import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

def plot_feature_predictive_power(importance_df, top_n=20, title="Top Features Predictive Power"):
    """
    Plots the top N most important features using Plotly.
    """
    print(f"Plotting {title}...")
    top_features = importance_df.head(top_n)
    
    fig = px.bar(top_features, 
                 x='importance', 
                 y='feature', 
                 orientation='h',
                 title=title,
                 labels={'importance': 'Permutation Importance', 'feature': 'Feature'})
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    fig.show()

def plot_simulation_data(all_results, title="Simulation Feature Importance Distribution"):
    """
    Plots the distribution of feature importances across all simulations using Plotly.
    """
    print(f"Plotting {title}...")
    
    # Flatten the list of dataframes into a single dataframe suitable for plotting
    flat_results = pd.concat(all_results)

    fig = px.box(flat_results, 
                 x='importance', 
                 y='feature', 
                 orientation='h',
                 title=title,
                 labels={'importance': 'Permutation Importance', 'feature': 'Feature'})
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    fig.show()
