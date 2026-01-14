@echo off
REM Batch file untuk menjalankan API Prediksi Harga Rumah Yogyakarta
REM Dibuat untuk memudahkan menjalankan server

echo ==============================================
echo   Sistem Prediksi Harga Rumah DIY - Yogyakarta
echo ==============================================
echo.
echo Starting server...
echo Server akan berjalan di: http://localhost:8000
echo.
echo Tekan CTRL+C untuk menghentikan server
echo.

python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload

pause
