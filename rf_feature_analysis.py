
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from feature_engineering import create_manual_features
from data_visualization import plot_feature_predictive_power, plot_simulation_data

# --- Phase 1: Data Acquisition ---
def get_data(ticker, start_date, end_date):
    """
    Fetches historical stock data using yfinance.
    """
    print(f"Fetching data for {ticker} from {start_date} to {end_date}...")
    df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
    df.columns = [col[0] for col in df.columns]
    # yfinance auto-adjusts 'Close' by default, so no reassignment is needed.
    print("Data fetched successfully.")
    return df

def get_indian_tickers():
    """
    Returns a hardcoded list of common Indian stock tickers (NSE) for demonstration.
    This list is a placeholder for a more dynamic fetching mechanism.
    """
    print("Using hardcoded list of Indian tickers...")
    # This list contains a mix of large-cap and mid-cap stocks from NSE
    # It's a representative sample, not exhaustive.
    tickers = [
        'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'INFY.NS',
        'HINDUNILVR.NS', 'ITC.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'LT.NS',
        'BAJFINANCE.NS', 'ASIANPAINT.NS', 'KOTAKBANK.NS', 'AXISBANK.NS', 'MARUTI.NS',
        'ULTRACEMCO.NS', 'WIPRO.NS', 'NESTLEIND.NS', 'TECHM.NS', 'TITAN.NS',
        'HCLTECH.NS', 'POWERGRID.NS', 'NTPC.NS', 'INDUSINDBK.NS', 'GRASIM.NS',
        'ADANIENT.NS', 'ADANIPORTS.NS', 'APOLLOHOSP.NS', 'BPCL.NS', 'BRITANNIA.NS',
        'CIPLA.NS', 'COALINDIA.NS', 'DIVISLAB.NS', 'DRREDDY.NS', 'EICHERMOT.NS',
        'GAIL.NS', 'GRASIM.NS', 'HDFCLIFE.NS', 'HEROMOTOCO.NS', 'HINDALCO.NS',
        'HINDZINC.NS', 'ICICIPRULI.NS', 'INFY.NS', 'IOC.NS', 'JSWSTEEL.NS',
        'LTIM.NS', 'M&M.NS', 'NESTLEIND.NS', 'ONGC.NS', 'PIDILITIND.NS',
        'PNB.NS', 'POWERGRID.NS', 'SBILIFE.NS', 'SHREECEM.NS', 'SIEMENS.NS',
        'SUNPHARMA.NS', 'TATACONSUM.NS', 'TATAMOTORS.NS', 'TATASTEEL.NS', 'TCS.NS',
        'TECHM.NS', 'TITAN.NS', 'ULTRACEMCO.NS', 'UPL.NS', 'WIPRO.NS',
        'ZEEL.NS', 'ACC.NS', 'AMBUJACEM.NS', 'AUROPHARMA.NS', 'BANDHANBNK.NS',
        'BERGEPAINT.NS', 'BIOCON.NS', 'BOSCHLTD.NS', 'CADILAHC.NS', 'CHOLAFIN.NS',
        'COLPAL.NS', 'CONCOR.NS', 'CUMMINSIND.NS', 'DABUR.NS', 'DLF.NS',
        'DMART.NS', 'GODREJCP.NS', 'HAVELLS.NS', 'HINDPETRO.NS', 'IBULHSGFIN.NS',
        'IDEA.NS', 'INDIGO.NS', 'INDUSTOWER.NS', 'IRCTC.NS', 'JINDALSTEL.NS',
        'JUBLFOOD.NS', 'L&TFH.NS', 'LICHSGFIN.NS', 'LUPIN.NS', 'MGL.NS',
        'MINDTREE.NS', 'MUTHOOTFIN.NS', 'NAUKRI.NS', 'NMDC.NS', 'OFSS.NS',
        'PAGEIND.NS', 'PEL.NS', 'PERSISTENT.NS', 'PETRONET.NS', 'PIIND.NS',
        'POLYCAB.NS', 'PVRINOX.NS', 'RAMCOCEM.NS', 'RECLTD.NS', 'SAIL.NS',
        'SRF.NS', 'STAR.NS', 'SUNTV.NS', 'TATACHEM.NS', 'TATAPOWER.NS',
        'TATACOMM.NS', 'TVSMOTOR.NS', 'UBL.NS', 'VEDL.NS', 'VOLTAS.NS',
        'YESBANK.NS', 'ZYDUSLIFE.NS', 'ABCAPITAL.NS', 'ABFRL.NS', 'ADANIGREEN.NS',
        'ALKEM.NS', 'AMARAJABAT.NS', 'APLLTD.NS', 'BALKRISIND.NS', 'BHEL.NS',
        'BSE.NS', 'CANFINHOME.NS', 'CGCL.NS', 'CLEANSCIENCE.NS', 'COFORGE.NS',
        'COROMANDEL.NS', 'CROMPTON.NS', 'DEEPAKNTR.NS', 'DELHIVERY.NS', 'DEVYANI.NS',
        'DIXON.NS', 'EMAMILTD.NS', 'EXIDEIND.NS', 'FACT.NS', 'FINEORG.NS',
        'FORTIS.NS', 'FRETAIL.NS', 'GMRINFRA.NS', 'GRAPHITE.NS', 'GUJGASLTD.NS',
        'HAL.NS', 'HAPPSTMNDS.NS', 'HATSUN.NS', 'HBLPOWER.NS', 'HFCL.NS',
        'HUDCO.NS', 'IBREALEST.NS', 'ICICIGI.NS', 'ICICILEAD.NS', 'IDBI.NS',
        'IDFCFIRSTB.NS', 'IGL.NS', 'INDIAMART.NS', 'INDIANB.NS', 'INDIGO.NS',
        'IPCALAB.NS', 'IRB.NS', 'IRFC.NS', 'ITI.NS', 'J&KBANK.NS',
        'JKLAKSHMI.NS', 'JUBILANT.NS', 'KALYANKJIL.NS', 'KEC.NS', 'LAURUSLABS.NS',
        'LEMONTREE.NS', 'LINDEINDIA.NS', 'MAHABANK.NS', 'MAHINDCIE.NS', 'MANAPPURAM.NS',
        'MAXHEALTH.NS', 'METROPOLIS.NS', 'MINDACORP.NS', 'MOTILALOFS.NS', 'MPHASIS.NS',
        'MRF.NS', 'NAM-INDIA.NS', 'NATCOPHARM.NS', 'NAVINFLUOR.NS', 'NBCC.NS',
        'NCC.NS', 'NHPC.NS', 'NIACL.NS', 'NLCINDIA.NS', 'NMDC.NS',
        'NTPC.NS', 'OBEROIRLTY.NS', 'ONGC.NS', 'ORIENTELEC.NS', 'PAGEIND.NS',
        'PERSISTENT.NS', 'PETRONET.NS', 'PFC.NS', 'PGHL.NS', 'PHOENIXLTD.NS',
        'PIDILITIND.NS', 'PIIND.NS', 'PNBHOUSING.NS', 'POLYCAB.NS', 'POWERGRID.NS',
        'PRESTIGE.NS', 'PRINCEPIPE.NS', 'PRSMJOHNSN.NS', 'PTCIL.NS', 'PVRINOX.NS',
        'RAINBOW.NS', 'RAJESHEXPO.NS', 'RBLBANK.NS', 'RECLTD.NS', 'RELIANCE.NS',
        'ROUTE.NS', 'RVNL.NS', 'SAIL.NS', 'SBICARD.NS', 'SBILIFE.NS',
        'SCHAEFFLER.NS', 'SEQUENT.NS', 'SHREECEM.NS', 'SIEMENS.NS', 'SONATSOFTW.NS',
        'SPANDANA.NS', 'SRF.NS', 'STAR.NS', 'SUNTV.NS', 'SUZLON.NS',
        'SYMPHONY.NS', 'TATACHEM.NS', 'TATACOMM.NS', 'TATAELXSI.NS', 'TATAMOTORS.NS',
        'TATAPOWER.NS', 'TATASTEEL.NS', 'TCS.NS', 'TECHM.NS', 'TIDEWATER.NS',
        'TIINDIA.NS', 'TIMKEN.NS', 'TITAN.NS', 'TORNTPHARM.NS', 'TRENT.NS',
        'TRIDENT.NS', 'TTKPRESTIG.NS', 'TV18BRDCST.NS', 'TVSMOTOR.NS', 'UBL.NS',
        'UNIONBANK.NS', 'UPL.NS', 'VBL.NS', 'VEDL.NS', 'VOLTAS.NS',
        'VGUARD.NS', 'WHIRLPOOL.NS', 'WIPRO.NS', 'YESBANK.NS', 'ZEEL.NS',
        'ZOMATO.NS', 'ZYDUSLIFE.NS', 'AARTIIND.NS', 'ABBOTINDIA.NS', 'ADANIGREEN.NS',
        'ADANITRANS.NS', 'ALKEM.NS', 'AMARAJABAT.NS', 'APOLLOTYRE.NS', 'ASHOKLEY.NS',
        'ATGL.NS', 'AUBANK.NS', 'BALKRISIND.NS', 'BANDHANBNK.NS', 'BANKBARODA.NS',
        'BATAINDIA.NS', 'BEL.NS', 'BHARATFORG.NS', 'BIOCON.NS', 'BOSCHLTD.NS',
        'BPCL.NS', 'BRITANNIA.NS', 'CADILAHC.NS', 'CANBK.NS', 'CHOLAFIN.NS',
        'CIPLA.NS', 'COALINDIA.NS', 'CONCOR.NS', 'CUMMINSIND.NS', 'DABUR.NS',
        'DALBHARAT.NS', 'DEEPAKNTR.NS', 'DELHIVERY.NS', 'DEVYANI.NS', 'DIXON.NS',
        'DLF.NS', 'DMART.NS', 'DRREDDY.NS', 'EICHERMOT.NS', 'EMAMILTD.NS',
        'ESCORTS.NS', 'EXIDEIND.NS', 'FEDERALBNK.NS', 'FINEORG.NS', 'FORTIS.NS',
        'GAIL.NS', 'GLAND.NS', 'GODREJCP.NS', 'GODREJPROP.NS', 'GRAPHITE.NS',
        'GRASIM.NS', 'GUJGASLTD.NS', 'HAL.NS', 'HAVELLS.NS', 'HCLTECH.NS',
        'HDFCAMC.NS', 'HDFCLIFE.NS', 'HEROMOTOCO.NS', 'HINDALCO.NS', 'HINDCOPPER.NS',
        'HINDPETRO.NS', 'HINDUNILVR.NS', 'ICICIBANK.NS', 'ICICIGI.NS', 'ICICIPRULI.NS',
        'IDEA.NS', 'IDFCFIRSTB.NS', 'IGL.NS', 'INDIACEM.NS', 'INDIAMART.NS',
        'INDIANB.NS', 'INDIGO.NS', 'INDUSINDBK.NS', 'INFY.NS', 'IOC.NS',
        'IPCALAB.NS', 'IRCTC.NS', 'ITC.NS', 'JINDALSTEL.NS', 'JSWSTEEL.NS',
        'JUBLFOOD.NS', 'KOTAKBANK.NS', 'L&TFH.NS', 'LAURUSLABS.NS', 'LICHSGFIN.NS',
        'LT.NS', 'LTIM.NS', 'LUPIN.NS', 'M&M.NS', 'M&MFIN.NS',
        'MANAPPURAM.NS', 'MARICO.NS', 'MARUTI.NS', 'MGL.NS', 'MINDTREE.NS',
        'MOTILALOFS.NS', 'MPHASIS.NS', 'MRF.NS', 'MUTHOOTFIN.NS', 'NAM-INDIA.NS',
        'NATCOPHARM.NS', 'NAUKRI.NS', 'NESTLEIND.NS', 'NIACL.NS', 'NTPC.NS',
        'OBEROIRLTY.NS', 'OFSS.NS', 'ONGC.NS', 'ORIENTELEC.NS', 'PAGEIND.NS',
        'PEL.NS', 'PERSISTENT.NS', 'PETRONET.NS', 'PFC.NS', 'PIDILITIND.NS',
        'PIIND.NS', 'PNB.NS', 'PNBHOUSING.NS', 'POLYCAB.NS', 'POWERGRID.NS',
        'PRESTIGE.NS', 'PRINCEPIPE.NS', 'PRSMJOHNSN.NS', 'PTCIL.NS', 'PVRINOX.NS',
        'RAINBOW.NS', 'RAJESHEXPO.NS', 'RBLBANK.NS', 'RECLTD.NS', 'RELIANCE.NS',
        'ROUTE.NS', 'RVNL.NS', 'SAIL.NS', 'SBICARD.NS', 'SBILIFE.NS',
        'SCHAEFFLER.NS', 'SEQUENT.NS', 'SHREECEM.NS', 'SIEMENS.NS', 'SONATSOFTW.NS',
        'SPANDANA.NS', 'SRF.NS', 'STAR.NS', 'SUNTV.NS', 'SUZLON.NS',
        'SYMPHONY.NS', 'TATACHEM.NS', 'TATACOMM.NS', 'TATAELXSI.NS', 'TATAMOTORS.NS',
        'TATAPOWER.NS', 'TATASTEEL.NS', 'TCS.NS', 'TECHM.NS', 'TIDEWATER.NS',
        'TIINDIA.NS', 'TIMKEN.NS', 'TITAN.NS', 'TORNTPHARM.NS', 'TRENT.NS',
        'TRIDENT.NS', 'TTKPRESTIG.NS', 'TV18BRDCST.NS', 'TVSMOTOR.NS', 'UBL.NS',
        'UNIONBANK.NS', 'UPL.NS', 'VBL.NS', 'VEDL.NS', 'VOLTAS.NS',
        'VGUARD.NS', 'WHIRLPOOL.NS', 'WIPRO.NS', 'YESBANK.NS', 'ZEEL.NS',
        'ZOMATO.NS', 'ZYDUSLIFE.NS', 'AARTIIND.NS', 'ABBOTINDIA.NS', 'ADANIGREEN.NS',
        'ADANITRANS.NS', 'ALKEM.NS', 'AMARAJABAT.NS', 'APOLLOTYRE.NS', 'ASHOKLEY.NS',
        'ATGL.NS', 'AUBANK.NS', 'BALKRISIND.NS', 'BANDHANBNK.NS', 'BANKBARODA.NS',
        'BATAINDIA.NS', 'BEL.NS', 'BHARATFORG.NS', 'BIOCON.NS', 'BOSCHLTD.NS',
        'BPCL.NS', 'BRITANNIA.NS', 'CADILAHC.NS', 'CANBK.NS', 'CHOLAFIN.NS',
        'CIPLA.NS', 'COALINDIA.NS', 'CONCOR.NS', 'CUMMINSIND.NS', 'DABUR.NS',
        'DALBHARAT.NS', 'DEEPAKNTR.NS', 'DELHIVERY.NS', 'DEVYANI.NS', 'DIXON.NS',
        'DLF.NS', 'DMART.NS', 'DRREDDY.NS', 'EICHERMOT.NS', 'EMAMILTD.NS',
        'ESCORTS.NS', 'EXIDEIND.NS', 'FEDERALBNK.NS', 'FINEORG.NS', 'FORTIS.NS',
        'GAIL.NS', 'GLAND.NS', 'GODREJCP.NS', 'GODREJPROP.NS', 'GRAPHITE.NS',
        'GRASIM.NS', 'GUJGASLTD.NS', 'HAL.NS', 'HAVELLS.NS', 'HCLTECH.NS',
        'HDFCAMC.NS', 'HDFCLIFE.NS', 'HEROMOTOCO.NS', 'HINDALCO.NS', 'HINDCOPPER.NS',
        'HINDPETRO.NS', 'HINDUNILVR.NS', 'ICICIBANK.NS', 'ICICIGI.NS', 'ICICIPRULI.NS',
        'IDEA.NS', 'IDFCFIRSTB.NS', 'IGL.NS', 'INDIACEM.NS', 'INDIAMART.NS',
        'INDIANB.NS', 'INDIGO.NS', 'INDUSINDBK.NS', 'INFY.NS', 'IOC.NS',
        'IPCALAB.NS', 'IRCTC.NS', 'ITC.NS', 'JINDALSTEL.NS', 'JSWSTEEL.NS',
        'JUBLFOOD.NS', 'KOTAKBANK.NS', 'L&TFH.NS', 'LAURUSLABS.NS', 'LICHSGFIN.NS',
        'LT.NS', 'LTIM.NS', 'LUPIN.NS', 'M&M.NS', 'M&MFIN.NS',
        'MANAPPURAM.NS', 'MARICO.NS', 'MARUTI.NS', 'MGL.NS', 'MINDTREE.NS',
        'MOTILALOFS.NS', 'MPHASIS.NS', 'MRF.NS', 'MUTHOOTFIN.NS', 'NAM-INDIA.NS',
        'NATCOPHARM.NS', 'NAUKRI.NS', 'NESTLEIND.NS', 'NIACL.NS', 'NTPC.NS',
        'OBEROIRLTY.NS', 'OFSS.NS', 'ONGC.NS', 'ORIENTELEC.NS', 'PAGEIND.NS',
        'PEL.NS', 'PERSISTENT.NS', 'PETRONET.NS', 'PFC.NS', 'PIDILITIND.NS',
        'PIIND.NS', 'PNB.NS', 'PNBHOUSING.NS', 'POLYCAB.NS', 'POWERGRID.NS',
        'PRESTIGE.NS', 'PRINCEPIPE.NS', 'PRSMJOHNSN.NS', 'PTCIL.NS', 'PVRINOX.NS',
        'RAINBOW.NS', 'RAJESHEXPO.NS', 'RBLBANK.NS', 'RECLTD.NS', 'RELIANCE.NS',
        'ROUTE.NS', 'RVNL.NS', 'SAIL.NS', 'SBICARD.NS', 'SBILIFE.NS',
        'SCHAEFFLER.NS', 'SEQUENT.NS', 'SHREECEM.NS', 'SIEMENS.NS', 'SONATSOFTW.NS',
        'SPANDANA.NS', 'SRF.NS', 'STAR.NS', 'SUNTV.NS', 'SUZLON.NS',
        'SYMPHONY.NS', 'TATACHEM.NS', 'TATACOMM.NS', 'TATAELXSI.NS', 'TATAMOTORS.NS',
        'TATAPOWER.NS', 'TATASTEEL.NS', 'TCS.NS', 'TECHM.NS', 'TIDEWATER.NS',
        'TIINDIA.NS', 'TIMKEN.NS', 'TITAN.NS', 'TORNTPHARM.NS', 'TRENT.NS',
        'TRIDENT.NS', 'TTKPRESTIG.NS', 'TV18BRDCST.NS', 'TVSMOTOR.NS', 'UBL.NS',
        'UNIONBANK.NS', 'UPL.NS', 'VBL.NS', 'VEDL.NS', 'VOLTAS.NS',
        'VGUARD.NS', 'WHIRLPOOL.NS', 'WIPRO.NS', 'YESBANK.NS', 'ZEEL.NS',
        'ZOMATO.NS', 'ZYDUSLIFE.NS']
    print(f"Using hardcoded list of {len(tickers)} Indian tickers.")
    return tickers


# --- Phase 3: Label Generation (Triple-Barrier Method) ---
def get_labels(df, profit_take_pct=0.03, stop_loss_pct=0.03, time_horizon_days=10):
    """
    Creates labels based on the Triple-Barrier Method.
    Returns:
        - 1: Profit take hit
        - -1: Stop loss hit
        - 0: Time horizon hit
    """
    print("Generating labels...")
    prices = df['Close']
    labels = pd.Series(np.nan, index=prices.index)
    
    for i in range(len(prices) - time_horizon_days):
        entry_price = prices.iloc[i]
        upper_barrier = entry_price * (1 + profit_take_pct)
        lower_barrier = entry_price * (1 - stop_loss_pct)
        
        for j in range(1, time_horizon_days + 1):
            future_price = prices.iloc[i + j]
            if future_price >= upper_barrier:
                labels.iloc[i] = 1
                break
            elif future_price <= lower_barrier:
                labels.iloc[i] = -1
                break
        
        if pd.isna(labels.iloc[i]):
            labels.iloc[i] = 0 # Time barrier hit
            
    print("Labels generated.")
    return labels.dropna()

# --- Phase 4: Feature Importance Analysis ---
def run_feature_analysis(X, y):
    """
    Performs rigorous feature importance analysis using a Random Forest
    within a time-series cross-validation loop.
    """
    print("Starting feature importance analysis...")
    
    # We only care about predicting real moves, not sideways markets
    y = y[y != 0]
    X = X.loc[y.index]

    # Scale features for better performance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, index=X.index, columns=X.columns)

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    cv = TimeSeriesSplit(n_splits=5)
    
    all_importances = []

    for train_idx, test_idx in cv.split(X_scaled):
        X_train, X_test = X_scaled.iloc[train_idx], X_scaled.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        model.fit(X_train, y_train)
        
        result = permutation_importance(
            model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
        )
        all_importances.append(result.importances_mean)

    # Aggregate results
    avg_importances = np.mean(all_importances, axis=0)
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': avg_importances
    }).sort_values('importance', ascending=False)
    
    print("Feature analysis complete.")
    return importance_df



