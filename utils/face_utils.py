import face_recognition
import numpy as np
import os
from PIL import Image, ImageOps
import io

def process_image_array(pil_img):
    """Fungsi pembantu buat nge-fix gambar"""
    # 1. Convert RGB
    if pil_img.mode != 'RGB':
        pil_img = pil_img.convert('RGB')
    
    # 2. FIX ROTASI
    pil_img = ImageOps.exif_transpose(pil_img)

    # 3. RESIZE (PENTING! Biar dlib gak error baca size aneh)
    # Kita kecilin jadi max lebar/tinggi 800px
    pil_img.thumbnail((800, 800))

    # 4. Jadiin Array
    img_arr = np.array(pil_img)

    # 5. Debug dikit
    # print(f"Processing size: {img_arr.shape}")

    return img_arr

def get_embedding_from_image_path(image_path):
    try:
        if not os.path.exists(image_path):
            return None
        
        pil_img = Image.open(image_path)
        img_arr = process_image_array(pil_img)
        
        # Deteksi
        encodings = face_recognition.face_encodings(img_arr)
        
        if len(encodings) > 0:
            return encodings[0]
        else:
            print(f"[INFO] Wajah tidak terdeteksi di: {image_path}")
            return None

    except Exception as e:
        print(f"[ERROR] {image_path}: {e}")
        return None

def get_embedding_from_image_bytes(image_bytes):
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        img_arr = process_image_array(pil_img)
        
        encodings = face_recognition.face_encodings(img_arr)
        if len(encodings) > 0:
            return encodings[0]
        return None
    except Exception as e:
        print(f"Error bytes: {e}")
        return None