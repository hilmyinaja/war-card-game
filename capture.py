import cv2 as cv
import numpy as np
import os

# Konfigurasi
save_dir = "img/cards"
suits = ["Hearts", "Spades", "Diamonds", "Clubs"]
values = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]

# Pilih kartu yang akan di-capture
print("=== Capture Dataset Kartu ===")
print("\nDaftar Suit:")
for i, suit in enumerate(suits, 1):
    print(f"{i}. {suit}")

suit_choice = int(input("\nPilih suit (1-4): ")) - 1
if suit_choice < 0 or suit_choice >= len(suits):
    raise SystemExit("Pilihan suit tidak valid.")

suit_name = suits[suit_choice]

print("\nDaftar Value:")
for i, value in enumerate(values, 1):
    print(f"{i}. {value}")

value_choice = int(input("\nPilih value (1-13): ")) - 1
if value_choice < 0 or value_choice >= len(values):
    raise SystemExit("Pilihan value tidak valid.")

value_name = values[value_choice]

# Hitung nomor kartu (1-52)
card_number = suit_choice * 13 + value_choice + 1
card_folder_name = f"{card_number:02d}_{suit_name}_{value_name}"
card_folder_path = os.path.join(save_dir, card_folder_name)

# Buat folder jika belum ada
os.makedirs(card_folder_path, exist_ok=True)

# Hitung jumlah dataset yang sudah ada
existing_files = [f for f in os.listdir(card_folder_path) if f.endswith('.png')]
next_number = len(existing_files) + 1

print(f"\n=== Capturing: {value_name} of {suit_name} ===")
print(f"Folder: {card_folder_path}")
print(f"Dataset ke-{next_number} dan seterusnya")
print("\nInstruksi:")
print("- Tekan 'S' untuk save corner yang terdeteksi")
print("- Tekan 'ESC' untuk keluar")
print("\nMembuka kamera...")

cap = cv.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Kamera tidak bisa dibuka.")

saved_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv.resize(frame, (960, 540))
    display_frame = frame.copy()
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (11, 11), 0)

    # Adaptive threshold
    thresh = cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 3)

    # Canny edge detection
    v = np.median(blur) #type: ignore
    lower = int(max(0, 0.66 * v))
    upper = int(min(255, 1.33 * v))
    edges = cv.Canny(blur, lower, upper)

    # Kombinasi edges dan threshold
    edges = cv.bitwise_or(edges, thresh)

    # Cari contours dari edges
    contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    detected_corner = None
    detected_warp = None

    if len(contours) > 0:
        # Ambil contour dengan area terbesar
        contours = sorted(contours, key=cv.contourArea, reverse=True)
        for cnt in contours[:3]:
            area = cv.contourArea(cnt)
            if area > 5000:
                # Approx 4 titik sudut
                peri = cv.arcLength(cnt, True)
                approx = cv.approxPolyDP(cnt, 0.02 * peri, True)

                if len(approx) == 4:
                    pts = approx.reshape(4, 2)

                    # Urutkan titik sudut
                    rect = np.zeros((4, 2), dtype="float32")
                    s = pts.sum(axis=1)
                    rect[0] = pts[np.argmin(s)]  # top-left
                    rect[2] = pts[np.argmax(s)]  # bottom-right
                    diff = np.diff(pts, axis=1)
                    rect[1] = pts[np.argmin(diff)]  # top-right
                    rect[3] = pts[np.argmax(diff)]  # bottom-left

                    # Warp kartu
                    width, height = 250, 350
                    
                    # Cek orientasi kartu
                    card_width = np.linalg.norm(rect[0] - rect[1])
                    card_height = np.linalg.norm(rect[1] - rect[2])
                    
                    if card_width > card_height:
                        width, height = height, width
                    
                    dst = np.array([
                        [0, 0],
                        [width - 1, 0],
                        [width - 1, height - 1],
                        [0, height - 1]
                    ], dtype="float32")

                    M = cv.getPerspectiveTransform(rect, dst)
                    warp = cv.warpPerspective(frame, M, (width, height))
                    
                    # Pastikan kartu vertikal
                    if warp.shape[1] > warp.shape[0]:
                        warp = cv.rotate(warp, cv.ROTATE_90_CLOCKWISE)
                    
                    # Crop hanya top-left corner (angka dan simbol)
                    corner_h = int(warp.shape[0] * 0.30)
                    corner_w = int(warp.shape[1] * 0.35)
                    top_left_corner = warp[0:corner_h, 0:corner_w]
                    
                    detected_corner = top_left_corner
                    detected_warp = warp
                    cv.drawContours(display_frame, [cnt], -1, (0, 255, 0), 2)
                    break

    # Tampilkan info di frame
    cv.putText(display_frame, f"Capturing: {value_name} of {suit_name}", (10, 30),
               cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv.putText(display_frame, f"Saved: {saved_count} images", (10, 60),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv.putText(display_frame, "Press 'S' to save | ESC to exit", (10, 90),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Tampilkan corner jika terdeteksi
    if detected_corner is not None:
        cv.imshow("Corner Preview", detected_corner)
        cv.imshow("Card Preview", detected_warp) #type: ignore

    cv.imshow("Capture - Kamera", display_frame)
    cv.imshow("Edges", edges)

    key = cv.waitKey(1)
    
    # Tekan 'S' atau 's' untuk save
    if key == ord('s') or key == ord('S'):
        if detected_corner is not None:
            filename = f"{next_number}.png"
            save_path = os.path.join(card_folder_path, filename)
            cv.imwrite(save_path, detected_corner)
            print(f"✓ Saved: {filename}")
            saved_count += 1
            next_number += 1
        else:
            print("✗ Tidak ada kartu terdeteksi!")
    
    # Tekan ESC untuk keluar
    elif key == 27:
        break

cap.release()
cv.destroyAllWindows()

print(f"\n=== Selesai ===")
print(f"Total dataset tersimpan: {saved_count}")
print(f"Lokasi: {card_folder_path}")
