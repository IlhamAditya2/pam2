import cv2
import requests
import time

# URL API lokal kamu
API_URL = "http://127.0.0.1:8000/recognize"

def test_live_camera():
    # Buka kamera (0 biasanya ID webcam laptop)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Gak bisa buka kamera bang!")
        return

    print("---------------------------------------")
    print("Tekan tombol 'S' buat Scan wajah")
    print("Tekan tombol 'Q' buat Keluar")
    print("---------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Tampilkan video live
        cv2.imshow("Test Kamera - Tekan S untuk Scan", frame)

        key = cv2.waitKey(1) & 0xFF

        # Kalau tekan 'S', kirim foto ke API
        if key == ord('s'):
            print("📸 Mengirim foto ke API...")
            
            # Encode gambar jadi format JPG buat dikirim
            _, img_encoded = cv2.imencode('.jpg', frame)
            files = {'file': ('image.jpg', img_encoded.tobytes(), 'image/jpeg')}
            
            try:
                # Tembak ke API
                response = requests.post(API_URL, files=files)
                result = response.json()
                
                print("\n=== HASIL SCAN ===")
                if result['status'] == 'success':
                    print(f"✅ Halo, {result['user']}!")
                    print(f"📊 Jarak Kemiripan: {result['distance']}")
                else:
                    print(f"❌ Wajah tidak dikenali / Unknown")
                    print(f"📊 Jarak: {result.get('distance', '-')}")
                print("==================\n")
                
            except Exception as e:
                print(f"Error koneksi ke API: {e}")

        # Kalau tekan 'Q', keluar
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_live_camera()