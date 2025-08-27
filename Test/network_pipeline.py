# network_pipeline.py
import re
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from datetime import datetime

# ---------- Utilities ----------
def parse_bandwidth_to_mbps(x):
    """Convert strings like '64.56 Gbps', '81.71 Mbps' to Mbps (float)."""
    if pd.isna(x): return np.nan
    s = str(x).strip()
    m = re.match(r'([0-9,.]+)\s*([GMk]?b|Gbps|Mbps|Kbps|Gb)', s, re.I)
    if not m:
        # try numeric fallback
        try:
            return float(s)
        except:
            return np.nan
    value = float(m.group(1).replace(',', ''))
    unit = m.group(2).lower()
    if 'gb' in unit:       # Gbps
        return value * 1000.0
    if 'mb' in unit:       # Mbps
        return value
    if 'kb' in unit:       # Kbps
        return value / 1000.0
    return value

def parse_bool(x):
    if pd.isna(x): return False
    if isinstance(x, bool): return x
    s = str(x).strip().lower()
    return s in ('true','t','1','yes','y')

def safe_float(x):
    try:
        return float(x)
    except:
        return np.nan

# ---------- Ingest ----------
def load_csv(path, parse_dates=['timestamp']):
    df = pd.read_csv(path, parse_dates=parse_dates, low_memory=False)
    return df

# ---------- Cleaning & Normalization ----------
def clean_df(df):
    # Standardize column names
    df.columns = [c.strip() for c in df.columns]

    # Parse booleans
    if 'is_test_tower' in df.columns:
        df['is_test_tower'] = df['is_test_tower'].apply(parse_bool)

    # Bandwidth numeric
    if 'bandwidth' in df.columns:
        df['bandwidth_mbps'] = df['bandwidth'].apply(parse_bandwidth_to_mbps)
    elif 'bandwidth_mbps' in df.columns:
        df['bandwidth_mbps'] = df['bandwidth_mbps'].apply(safe_float)

    # Location parse
    if 'location.latitude' in df.columns and 'location.longitude' in df.columns:
        df['lat'] = pd.to_numeric(df['location.latitude'], errors='coerce')
        df['lon'] = pd.to_numeric(df['location.longitude'], errors='coerce')

    # Nested signal strength columns
    for col in ['signal_strength.RSSI','signal_strength.RSRP','signal_strength.SINR']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Create call_drop_rate
    if set(['dropped_calls','total_calls']).issubset(df.columns):
        df['call_drop_rate'] = pd.to_numeric(df['dropped_calls'], errors='coerce') / pd.to_numeric(df['total_calls'], errors='coerce')
    
    # Standardize timestamp to timezone-aware UTC
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.sort_values('timestamp')

    # Feature: hour, dayofweek
    df['hour'] = df['timestamp'].dt.hour
    df['dow'] = df['timestamp'].dt.dayofweek

    # Fill or mark missing
    df = df.fillna({'call_drop_rate':0})
    return df

# ---------- Time-series anomaly (simple rolling z-score) ----------
def add_rolling_anomaly_flags(df, group_col='tower_id', value_col='latency_sec', window=12, z_thresh=3.0):
    df = df.copy()
    df['rolling_mean'] = df.groupby(group_col)[value_col].transform(lambda s: s.rolling(window, min_periods=3).mean())
    df['rolling_std'] = df.groupby(group_col)[value_col].transform(lambda s: s.rolling(window, min_periods=3).std())
    df['zscore'] = (df[value_col] - df['rolling_mean']) / (df['rolling_std'] + 1e-9)
    df['ts_anomaly'] = df['zscore'].abs() > z_thresh
    return df

# ---------- Multivariate anomaly (IsolationForest) ----------
def multivariate_anomaly(df, features, contamination=0.01, random_state=42):
    df_sub = df.dropna(subset=features).copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(df_sub[features])
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    df_sub['anomaly_if'] = iso.fit_predict(X)  # -1 outlier, 1 normal
    df_sub['anomaly_if'] = df_sub['anomaly_if'] == -1
    return df_sub[['timestamp','tower_id'] + features + ['anomaly_if']]

# ---------- Spatial clustering (DBSCAN) ----------
def spatial_clustering(df, eps_meters=500, min_samples=3):
    # eps_meters -> approximate degrees; use haversine if desired; here naive degree approx
    df_geo = df.dropna(subset=['lat','lon']).copy()
    # convert to radians for haversine DBSCAN (scikit-learn expects array in radians when using haversine)
    coords = np.radians(df_geo[['lat','lon']].values)
    kms_per_radian = 6371.0088
    eps = eps_meters / 1000.0 / kms_per_radian  # convert meters to radians
    db = DBSCAN(eps=eps, min_samples=min_samples, metric='haversine')
    labels = db.fit_predict(coords)
    df_geo['spatial_cluster'] = labels
    return df_geo

# ---------- Basic recommendation rules ----------
def generate_recommendations(df):
    recs = []
    # rule examples
    for tower, group in df.groupby('tower_id'):
        avg_latency = group['latency_sec'].mean()
        drop_rate = group['call_drop_rate'].mean()
        packet_loss = group['packet_loss_percent'].mean() if 'packet_loss_percent' in group.columns else np.nan
        if avg_latency > 0.6 or drop_rate > 0.02 or packet_loss > 2.0:
            recs.append({
                'tower_id': tower,
                'avg_latency': avg_latency,
                'call_drop_rate': drop_rate,
                'packet_loss_percent': packet_loss,
                'recommendation': 'Investigate radio interference & backhaul. Consider capacity upgrade or antenna retune.',
                'confidence': min(0.99, (avg_latency/1.0 + drop_rate*10 + (packet_loss/5 if not np.isnan(packet_loss) else 0))/3)
            })
    return pd.DataFrame(recs)

# ---------- Example pipeline runner ----------
def run_pipeline(csv_path):
    df = load_csv(csv_path)
    df = clean_df(df)
    df = add_rolling_anomaly_flags(df, value_col='latency_sec', window=12, z_thresh=3.0)
    features = ['latency_sec','bandwidth_mbps','call_drop_rate','packet_loss_percent','jitter_ms']
    fv = [f for f in features if f in df.columns]
    multivar = multivariate_anomaly(df, fv, contamination=0.01)
    spatial = spatial_clustering(df)
    recs = generate_recommendations(df)
    return {'cleaned': df, 'multivariate_anomaly': multivar, 'spatial': spatial, 'recommendations': recs}

# If running as script:
if __name__ == '__main__':
    out = run_pipeline('cleaned_network_data.csv')
    print('Recommendations sample:')
    print(out['recommendations'])
