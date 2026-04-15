import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load data clean
df = pd.read_csv('data/clean/traffic_clean.csv')

# Ubah datetime ke format datetime
df['datetime'] = pd.to_datetime(df['datetime'])

# Feature Engineering
df['hour'] = df['datetime'].dt.hour
df['day'] = df['datetime'].dt.dayofweek

# Tentukan fitur dan target
X = df[['hour', 'day']]
y = df['traffic']

# Split data training dan testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Buat model Random Forest
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Simpan model
with open('models/traffic_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model berhasil dibuat dan disimpan!")