from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

# 1. Ganti nama file model sesuai dengan nama file model yang Anda simpan/train
# Contoh: 'model_harga_rumah.pkl' atau 'house_price_model.pkl'
try:
    model = joblib.load('house_price_model.pkl')
except:
    print("Peringatan: File model tidak ditemukan. Pastikan nama file .pkl sudah benar.")

# Create a FastAPI app
app = FastAPI()

# Mengizinkan koneksi dari frontend (CORS)
origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Definisikan model input data sesuai dengan fitur di dataset rumah123_yogya
class HouseData(BaseModel):
    surface_area: float   # Luas Tanah
    building_area: float  # Luas Bangunan
    bed: int             # Kamar Tidur
    bath: int            # Kamar Mandi
    carport: int         # Carport

# 3. Route untuk prediksi harga
@app.post("/predict")
def predict_house_price(data: HouseData):
    # Mengambil data dari request dan menyusunnya dalam bentuk array 2D
    # Urutan fitur harus SAMA dengan urutan saat Anda melatih (train) model
    input_features = np.array([[
        data.surface_area, 
        data.building_area, 
        data.bed, 
        data.bath, 
        data.carport
    ]])
    
    # Melakukan prediksi
    prediction = model.predict(input_features)[0]
    
    # Jika hasil prediksi dalam bentuk array (misal: [1500000000]), 
    # kita ambil nilai pertamanya.
    
    # Return hasil prediksi dalam format JSON
    # Key 'price' harus sesuai dengan yang dipanggil di index.html (data.price)
    return {"price": float(prediction)}

# Untuk menjalankan server: uvicorn main:app --reload