import pandas as pd

# Load dataset
df = pd.read_csv('data/raw/traffic_smartcity_v1.csv')

# Tampilkan 5 data pertama
print("Data Awal:")
print(df.head())

# Cek missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Hapus data kosong
df = df.dropna()

# Simpan data bersih
df.to_csv('data/clean/traffic_clean.csv', index=False)

print("\nData cleaning selesai!")
