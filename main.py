from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import numpy as np
import json
import uuid  # Tambahan untuk generate ID unik
from datetime import datetime

from utils.face_utils import (
    get_embedding_from_image_bytes,
    get_embedding_from_image_path
)

app = FastAPI(title="Face Recognition API", description="Absensi Wajah Lebih Akurat")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================
# GLOBAL
# =====================================================
database = {}
DATASET_DIR = "dataset"
EMB_FILE = "embeddings.json"

def load_database():
    if not os.path.exists(EMB_FILE):
        return {}
    try:
        with open(EMB_FILE, "r") as f:
            return json.load(f)
    except:
        return {}

def save_database(db):
    with open(EMB_FILE, "w") as f:
        json.dump(db, f)

@app.on_event("startup")
def startup_event():
    global database
    os.makedirs(DATASET_DIR, exist_ok=True)
    database = load_database()
    print(f"🚀 API READY. User terdaftar: {len(database)}")

# =====================================================
# REGISTER WAJAH (FIXED)
# =====================================================
@app.post("/register", summary="Daftarkan wajah baru")
async def register_face(
    file: UploadFile = File(...),
    name: str = Form(None)  # <--- JADI OPSIONAL (Boleh kosong)
):
    global database

    # 1. Cek Wajah Dulu sebelum simpan
    img_bytes = await file.read()
    emb = get_embedding_from_image_bytes(img_bytes)

    if emb is None:
        return JSONResponse(content={
            "status": "failed",
            "message": "Wajah tidak terdeteksi! Pastikan pencahayaan cukup."
        }, status_code=400)

    # 2. Jika nama kosong, buat ID otomatis
    if not name:
        # Generate ID unik: user_a1b2c3d4
        unique_id = str(uuid.uuid4())[:8]
        name = f"user_{unique_id}"

    # 3. Simpan File (Opsional, buat backup)
    user_folder = os.path.join(DATASET_DIR, name)
    os.makedirs(user_folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = os.path.join(user_folder, f"{timestamp}.jpg")
    
    with open(img_path, "wb") as f:
        f.write(img_bytes)

    # 4. Update Database
    if name in database:
        # Average embedding (Hati-hati, ini bisa menurunkan akurasi jika foto jelek)
        old_emb = np.array(database[name], dtype=np.float32)
        new_emb = (old_emb + emb) / 2
        database[name] = new_emb.tolist()
    else:
        database[name] = emb.tolist()

    save_database(database)

    return {
        "status": "success",
        "message": f"Berhasil didaftarkan sebagai {name}",
        "registered_name": name
    }

# =====================================================
# RECOGNIZE WAJAH (FIXED THRESHOLD)
# =====================================================
@app.post("/recognize", summary="Kenali wajah")
async def recognize_face(file: UploadFile = File(...)):
    img_bytes = await file.read()
    emb_input = get_embedding_from_image_bytes(img_bytes)

    if emb_input is None:
        return JSONResponse(content={
            "status": "failed",
            "message": "Wajah tidak terdeteksi"
        }, status_code=400)

    best_user = "Unknown"
    best_dist = float("inf")

    # Loop database
    for username, emb in database.items():
        emb_db = np.array(emb, dtype=np.float32)
        dist = np.linalg.norm(emb_input - emb_db)

        if dist < best_dist:
            best_dist = dist
            best_user = username

    # =====================================================
    # PERBAIKAN THRESHOLD DISINI
    # =====================================================
    # 0.6 = Standar
    # 0.5 = Ketat (Saran saya gunakan ini agar orang lain tidak tembus)
    # 0.4 = Sangat Ketat (Mungkin wajah sendiri pun kadang gagal jika sudut beda)
    THRESHOLD = 0.5 

    print(f"🔍 Jarak terdekat: {best_dist} | User: {best_user}")

    if best_dist < THRESHOLD:
        return {
            "status": "success",
            "user": best_user,
            "distance": float(best_dist),
            "match": True
        }
    else:
        return {
            "status": "unknown",
            "message": "Wajah tidak dikenali (Tidak terdaftar)",
            "distance": float(best_dist),
            "match": False
        }

@app.get("/")
def root():
    return {"message": "Face Recognition API Running ✅"}