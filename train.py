import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
import re

# 1. Load Dataset
df = pd.read_csv('rumah123_yogya_unfiltered.csv')

# 2. Data Cleaning (Sangat Penting untuk Dataset Kaggle ini)
def clean_price(price_str):
    if pd.isna(price_str): return 0
    price_str = price_str.replace('Rp', '').replace('.', '').replace(',', '.').strip()
    if 'Miliar' in price_str:
        return float(re.findall(r"[-+]?\d*\.\d+|\d+", price_str)[0]) * 1_000_000_000
    elif 'Juta' in price_str:
        return float(re.findall(r"[-+]?\d*\.\d+|\d+", price_str)[0]) * 1_000_000
    return 0

def clean_area(area_str):
    if pd.isna(area_str): return 0
    # Mengambil angka saja dari string "120 m²"
    res = re.findall(r'\d+', str(area_str))
    return int(res[0]) if res else 0

# Terapkan pembersihan data
df['price_numeric'] = df['price'].apply(clean_price)
df['surface_area_numeric'] = df['surface_area'].apply(clean_area)
df['building_area_numeric'] = df['building_area'].apply(clean_area)

# Isi nilai kosong (NaN) pada bed, bath, carport dengan angka 0 atau median
df['bed'] = df['bed'].fillna(0)
df['bath'] = df['bath'].fillna(0)
df['carport'] = df['carport'].fillna(0)

# 3. Memilih Fitur (X) dan Target (y)
# Sesuai dengan yang kita buat di main.py dan index.html
features = ['surface_area_numeric', 'building_area_numeric', 'bed', 'bath', 'carport']
X = df[features]
y = df['price_numeric']

# Hapus data yang harganya 0 agar tidak merusak model
X = X[y > 0]
y = y[y > 0]

# 4. Split Data (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Evaluasi Sederhana
score = model.score(X_test, y_test)
print(f"Model Akurasi (R^2 Score): {score:.2f}")

# Coba Prediksi: LT: 120, LB: 90, Bed: 3, Bath: 2, Carport: 1
sample_pred = model.predict([[120, 90, 3, 2, 1]])
print(f"Contoh Prediksi Harga: Rp {sample_pred[0]:,.0f}")

# 7. Save Model
# Pastikan nama file ini sama dengan yang dipanggil di main.py
joblib.dump(model, 'house_price_model.pkl')
print("Model berhasil disimpan sebagai 'house_price_model.pkl'")