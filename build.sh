#!/usr/bin/env bash
# Exit on error
set -o errexit

# 1. Install semua library RINGAN dulu (termasuk dlib-bin)
pip install -r requirements.txt

# 2. Install face_recognition TANPA install ulang dlib (JURUS RAHASIA)
# Kita paksa dia percaya kalau dlib sudah ada (dari dlib-bin)
pip install face_recognition --no-deps