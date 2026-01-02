import os, json
import numpy as np
from utils.face_utils import get_embedding_from_image_path

DATASET_DIR = "dataset"
OUT_FILE = "embeddings.json"

db = {}

for name in os.listdir(DATASET_DIR):
    user_dir = os.path.join(DATASET_DIR, name)
    if not os.path.isdir(user_dir):
        continue

    embs = []
    for img in os.listdir(user_dir):
        path = os.path.join(user_dir, img)
        emb = get_embedding_from_image_path(path)
        if emb is not None:
            embs.append(emb)

    if embs:
        db[name] = np.mean(embs, axis=0).tolist()

with open(OUT_FILE, "w") as f:
    json.dump(db, f)

print("DONE → embeddings.json")
