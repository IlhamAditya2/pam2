# main.py
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import face_recognition
import numpy as np
import json
from datetime import datetime

from utils.face_utils import (
    get_embedding_from_image_bytes,
    get_embedding_from_image_path
)

app = FastAPI(
    title="Face Recognition API",
    description="Absensi Wajah (DeepFace + FaceNet)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Boleh diakses dari mana saja (Bintang = Semua)
    allow_credentials=True,
    allow_methods=["*"],  # Boleh method apa aja (GET, POST, dll)
    allow_headers=["*"],  # Boleh header apa aja
)

# =====================================================
# GLOBAL
# =====================================================
database = {}
DATASET_DIR = "dataset"
EMB_FILE = "embeddings.json"


# =====================================================
# LOAD DATABASE
# =====================================================
def load_database():
    if not os.path.exists(EMB_FILE):
        return {}
    with open(EMB_FILE, "r") as f:
        return json.load(f)


# =====================================================
# SAVE DATABASE
# =====================================================
def save_database(db):
    with open(EMB_FILE, "w") as f:
        json.dump(db, f)


# =====================================================
# STARTUP
# =====================================================
@app.on_event("startup")
def startup_event():
    global database
    os.makedirs(DATASET_DIR, exist_ok=True)
    database = load_database()
    print("🚀 API READY")
    print("👤 User terdaftar:", list(database.keys()))


# =====================================================
# REGISTER WAJAH
# =====================================================
@app.post("/register", summary="Daftarkan wajah baru")
async def register_face(
    name: str = Form(...),
    file: UploadFile = File(...)
):
    global database

    user_folder = os.path.join(DATASET_DIR, name)
    os.makedirs(user_folder, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = os.path.join(user_folder, f"{timestamp}.jpg")

    # Simpan foto
    with open(img_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Ambil embedding
    emb = get_embedding_from_image_path(img_path)

    if emb is None:
        return {
            "status": "failed",
            "message": "Wajah tidak terdeteksi"
        }

    # Update database
    if name in database:
        old_emb = np.array(database[name], dtype=np.float32)
        new_emb = (old_emb + emb) / 2
        database[name] = new_emb.tolist()
    else:
        database[name] = emb.tolist()

    save_database(database)

    return {
        "status": "success",
        "message": f"Wajah {name} berhasil didaftarkan"
    }


# =====================================================
# RECOGNIZE WAJAH
# =====================================================
@app.post("/recognize", summary="Kenali wajah")
async def recognize_face(file: UploadFile = File(...)):
    img_bytes = await file.read()
    emb_input = get_embedding_from_image_bytes(img_bytes)

    if emb_input is None:
        return {
            "status": "failed",
            "message": "Wajah tidak terdeteksi"
        }

    best_user = None
    best_dist = float("inf")

    print("\n📸 Wajah diterima")
    print("👤 Total user:", len(database))

    for username, emb in database.items():
        emb_db = np.array(emb, dtype=np.float32)
        dist = np.linalg.norm(emb_input - emb_db)

        print(f"🔍 {username} | distance = {dist}")

        if dist < best_dist:
            best_dist = dist
            best_user = username

    threshold = 0.7  # DeepFace FaceNet (128 dim)

    if best_user and best_dist < threshold:
        return {
            "status": "success",
            "user": best_user,
            "distance": float(best_dist)
        }
    else:
        return {
            "status": "unknown",
            "distance": float(best_dist)
        }


# =====================================================
# DEBUG DATABASE
# =====================================================
@app.get("/debug/db")
def debug_db():
    return {
        "total_user": len(database),
        "users": list(database.keys())
    }


# =====================================================
# HEALTH CHECK
# =====================================================
@app.get("/")
def root():
    return {"message": "Face Recognition API Running ✅"}
