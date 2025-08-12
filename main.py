import pandas as pd
import random
from datetime import datetime, timedelta
import importlib # Import importlib
import feature_engineering # Import feature_engineering module directly
from data_visualization import plot_feature_predictive_power, plot_simulation_data
from rf_feature_analysis import get_data, get_labels, run_feature_analysis, get_indian_tickers
from orthogonalization import orthogonalize_features
from pca_analysis import analyze_pca

def run_simulation(ticker, start_date, end_date, market_df):
    """
    Runs a single feature analysis simulation.
    """
    
    
    # --- Run Pipeline ---
    try:
        df = get_data(ticker, start_date, end_date)
        if df.empty:
            
            return None, None, None
            
        df_features = feature_engineering.create_manual_features(df, market_df)
        
        # Store original feature names before dropping columns
        original_feature_names = df_features.drop(columns=['Open', 'High', 'Low', 'Close', 'Volume']).columns.tolist()

        df_orthogonal, pca_object = orthogonalize_features(df_features.drop(columns=['Open', 'High', 'Low', 'Close', 'Volume']))
        
        labels = get_labels(df_features)
        
        # Align data
        aligned_idx = df_orthogonal.index.intersection(labels.index)
        X = df_orthogonal.loc[aligned_idx]
        y = labels.loc[aligned_idx]
        
        # Run Analysis
        importance_df = run_feature_analysis(X, y)
        
        # --- Report Results ---
        
        
        return importance_df, pca_object, original_feature_names

    except Exception as e:
        
        return None, None, None

def main():
    """
    Main function to run multiple feature analysis simulations.
    """
    # Reload feature_engineering module to pick up latest changes
    importlib.reload(feature_engineering) # Reload feature_engineering

    # --- Parameters ---
    ALL_STOCKS = get_indian_tickers() # Get a huge list of stocks
    NUM_SIMULATIONS = 50 # Increase the number of simulations
    MARKET_TICKER = '^NSEI' # Nifty 50 index for Indian market
    
    all_results = []
    last_pca_object = None
    last_original_feature_names = None

    # Download market data once
    end_date = datetime.now()
    start_date = end_date - timedelta(days=10*365) # 10 years of market data
    market_df = get_data(MARKET_TICKER, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))




    for i in range(NUM_SIMULATIONS):
        # Select a random number of stocks for this simulation
        num_stocks_in_sim = random.randint(1, 5) # Choose between 1 and 5 stocks
        selected_tickers = random.sample(ALL_STOCKS, num_stocks_in_sim)

        for ticker in selected_tickers:
            # Generate random start and end dates
            sim_end_date = datetime.now() - timedelta(days=random.randint(365, 1825))
            sim_start_date = sim_end_date - timedelta(days=random.randint(365, 1095))
            
            start_date_str = sim_start_date.strftime('%Y-%m-%d')
            end_date_str = sim_end_date.strftime('%Y-%m-%d')

            importance_df, pca_object, original_feature_names = run_simulation(ticker, start_date_str, end_date_str, market_df)
            if importance_df is not None and pca_object is not None and original_feature_names is not None:
                all_results.append(importance_df)
                last_pca_object = pca_object
                last_original_feature_names = original_feature_names

    # --- Aggregate and Summarize Results ---
    if all_results:
        # Concatenate all importance dataframes
        final_importance = pd.concat(all_results)
        
        # Group by feature and calculate the mean importance
        summary = final_importance.groupby('feature')['importance'].mean().sort_values(ascending=False)
        
        print("\n--- Overall Top 20 Most Important Features Across All Simulations ---")
        print(summary.head(20))
        
        # Plot the overall importances (Feature's Predictive Power)
        plot_feature_predictive_power(summary.reset_index(), top_n=20, title="Overall Feature Predictive Power")

        # Plot the simulation data (Distribution of Feature Importances)
        plot_simulation_data(all_results, title="Simulation Feature Importance Distribution")

        # Analyze PCA for the last successful simulation
        if last_pca_object is not None and last_original_feature_names is not None:
            analyze_pca(last_pca_object, last_original_feature_names)

    else:
        print("\nNo simulations were completed successfully.")

if __name__ == '__main__':
    main()

