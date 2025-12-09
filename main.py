import cv2 as cv
import numpy as np
import os
import random
import time

# Sum of Absolute Differences
def sad(img, template):
    h, w = template.shape[:2]
    img_resized = cv.resize(img, (w, h))
    
    if len(img_resized.shape) == 3:
        img_resized = cv.cvtColor(img_resized, cv.COLOR_BGR2GRAY)
    if len(template.shape) == 3:
        template = cv.cvtColor(template, cv.COLOR_BGR2GRAY)
    
    diff = np.sum(np.abs(img_resized.astype("float") - template.astype("float")))
    diff /= float(template.shape[0] * template.shape[1])
    return diff

# Value setiap kartu
def get_card_value(value):
    value_map = {
        'A': 14, 'K': 13, 'Q': 12, 'J': 11,
        '10': 10, '9': 9, '8': 8, '7': 7,
        '6': 6, '5': 5, '4': 4, '3': 3, '2': 2
    }
    return value_map.get(value, 0)

# Load templates
templates = {}
template_dir = "img/cards"

if not os.path.exists(template_dir):
    raise SystemExit("Folder img/cards tidak ditemukan. Jalankan capture.py terlebih dahulu.")

for card_folder in os.listdir(template_dir):
    card_folder_path = os.path.join(template_dir, card_folder)
    
    if os.path.isdir(card_folder_path):
        card_templates = []
        
        for filename in os.listdir(card_folder_path):
            if filename.endswith(".png") or filename.endswith(".jpg"):
                img_path = os.path.join(card_folder_path, filename)
                img = cv.imread(img_path)
                if img is not None:
                    card_templates.append(img)
        
        if card_templates:
            templates[card_folder] = card_templates

print(f"{len(templates)} kartu template berhasil dimuat dengan total {sum(len(v) for v in templates.values())} variasi.")

# Game state
game_state = {
    'player1_score': 0,
    'player2_score': 0,
    'player1_card': None,
    'player2_card': None,
    'player1_warp': None,
    'player2_warp': None,
    'waiting_for': 'player1',  # 'player1' or 'player2'
    'round': 0,
    'message': 'Player 1: Letakkan kartu Anda',
    'war_mode': False,
    'war_cards': []
}

cap = cv.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Kamera tidak bisa dibuka.")

print("\n=== WAR CARD GAME ===")
print("Aturan:")
print("1. Player 1 letakkan kartu, tekan SPACE untuk konfirmasi")
print("2. Player 2 letakkan kartu, tekan SPACE untuk konfirmasi")
print("3. Kartu dengan nilai tertinggi menang!")
print("4. Jika sama (WAR!), masing-masing letakkan 3 kartu tertutup + 1 kartu terbuka")
print("5. Tekan ESC untuk keluar\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv.resize(frame, (960, 540))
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

    detected_cards = []

    if len(contours) > 0:
        contours = sorted(contours, key=cv.contourArea, reverse=True)
        
        for cnt in contours[:10]:  # Cek hingga 10 contour untuk multi-card
            area = cv.contourArea(cnt)
            if area > 5000:
                peri = cv.arcLength(cnt, True)
                approx = cv.approxPolyDP(cnt, 0.02 * peri, True)

                if len(approx) == 4:
                    pts = approx.reshape(4, 2)

                    rect = np.zeros((4, 2), dtype="float32")
                    s = pts.sum(axis=1)
                    rect[0] = pts[np.argmin(s)]
                    rect[2] = pts[np.argmax(s)]
                    diff = np.diff(pts, axis=1)
                    rect[1] = pts[np.argmin(diff)]
                    rect[3] = pts[np.argmax(diff)]

                    width, height = 250, 350
                    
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
                    
                    # Auto-rotate horizontal card
                    if warp.shape[1] > warp.shape[0]:
                        warp = cv.rotate(warp, cv.ROTATE_90_CLOCKWISE)
                    
                    corner_h = int(warp.shape[0] * 0.30)
                    corner_w = int(warp.shape[1] * 0.35)
                    top_left_corner = warp[0:corner_h, 0:corner_w]
                    
                    # Matching dengan template
                    best_match = None
                    best_score = float("inf")
                    
                    for card_name, card_templates in templates.items():
                        for tmpl in card_templates:
                            score = sad(top_left_corner, tmpl)
                            if score < best_score:
                                best_score = score
                                best_match = card_name
                    
                    if best_match and best_score < 50:
                        parts = best_match.split("_")
                        if len(parts) >= 3:
                            detected_cards.append({
                                'suit': parts[1],
                                'value': parts[2],
                                'warp': warp,
                                'name': best_match,
                                'score': best_score
                            })
                        cv.drawContours(frame, [cnt], -1, (0, 255, 0), 2)

    # Background scoreboard
    cv.rectangle(frame, (0, 0), (960, 120), (50, 50, 50), -1)
    
    # Score
    cv.putText(frame, f"Player 1: {game_state['player1_score']}", (20, 40),
               cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv.putText(frame, f"Player 2: {game_state['player2_score']}", (680, 40),
               cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv.putText(frame, f"Round: {game_state['round']}", (400, 40),
               cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Message
    cv.putText(frame, game_state['message'], (200, 90),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    
    # Instruksi
    cv.putText(frame, "SPACE: Confirm | ESC: Exit", (20, 520),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # kartu Player 1 (kiri bawah)
    if game_state['player1_warp'] is not None and game_state['player1_card'] is not None:
        card_h = 200
        card_w = int(game_state['player1_warp'].shape[1] * (card_h / game_state['player1_warp'].shape[0]))
        card_resized = cv.resize(game_state['player1_warp'], (card_w, card_h))
        
        y_offset = frame.shape[0] - card_h - 10
        x_offset = 10
        
        card_with_border = cv.copyMakeBorder(card_resized, 3, 3, 3, 3, 
                                              cv.BORDER_CONSTANT, value=[255, 0, 0])
        
        card_bh, card_bw = card_with_border.shape[:2]
        if y_offset >= 0 and x_offset >= 0:
            frame[y_offset:y_offset+card_bh, x_offset:x_offset+card_bw] = card_with_border
            
            cv.putText(frame, "Player 1", (x_offset, y_offset - 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv.putText(frame, f"{game_state['player1_card']['value']} of {game_state['player1_card']['suit']}", 
                       (x_offset, y_offset - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # kartu Player 2 (kanan bawah)
    if game_state['player2_warp'] is not None and game_state['player2_card'] is not None:
        card_h = 200
        card_w = int(game_state['player2_warp'].shape[1] * (card_h / game_state['player2_warp'].shape[0]))
        card_resized = cv.resize(game_state['player2_warp'], (card_w, card_h))
        
        y_offset = frame.shape[0] - card_h - 10
        x_offset = frame.shape[1] - card_w - 10
        
        card_with_border = cv.copyMakeBorder(card_resized, 3, 3, 3, 3, 
                                              cv.BORDER_CONSTANT, value=[0, 0, 255])
        
        card_bh, card_bw = card_with_border.shape[:2]
        if y_offset >= 0 and x_offset >= 0:
            frame[y_offset:y_offset+card_bh, x_offset:x_offset+card_bw] = card_with_border
            
            cv.putText(frame, "Player 2", (x_offset, y_offset - 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv.putText(frame, f"{game_state['player2_card']['value']} of {game_state['player2_card']['suit']}", 
                       (x_offset, y_offset - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # Menampilkan detected cards
    if len(detected_cards) > 0:
        preview_y_start = 130
        preview_card_h = 150
        preview_spacing = 10
        
        total_width = 0
        card_previews = []
        
        for card in detected_cards[:3]:  # Max 3 kartu
            preview_w = int(card['warp'].shape[1] * (preview_card_h / card['warp'].shape[0]))
            card_resized = cv.resize(card['warp'], (preview_w, preview_card_h))
            card_previews.append((card_resized, card['value'], card['suit']))
            total_width += preview_w + preview_spacing
        
        x_start = (frame.shape[1] - total_width) // 2
        x_current = x_start
        
        for idx, (card_img, value, suit) in enumerate(card_previews):
            card_with_border = cv.copyMakeBorder(card_img, 3, 3, 3, 3, 
                                                  cv.BORDER_CONSTANT, value=[0, 255, 0])
            
            border_h, border_w = card_with_border.shape[:2]
            y_offset = preview_y_start
            
            if y_offset + border_h <= frame.shape[0] and x_current + border_w <= frame.shape[1]:
                frame[y_offset:y_offset+border_h, x_current:x_current+border_w] = card_with_border
                
                label = f"{value} of {suit}"
                cv.putText(frame, label, (x_current, y_offset - 5),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            x_current += border_w + preview_spacing

    cv.imshow("WAR - Card Game", frame)

    key = cv.waitKey(1)
    
    # Konfirmasi kartu
    if key == 32:  # SPACE
        if len(detected_cards) > 0:
            card = detected_cards[0]
            suit = card['suit']
            value = card['value']
            
            if game_state['waiting_for'] == 'player1':
                game_state['player1_card'] = {'suit': suit, 'value': value, 'name': card['name']}
                game_state['player1_warp'] = card['warp'].copy()
                game_state['waiting_for'] = 'player2'
                game_state['message'] = f"Player 1: {value} of {suit} | Player 2: Letakkan kartu"
                print(f"Player 1 played: {value} of {suit}")
            
            elif game_state['waiting_for'] == 'player2':
                game_state['player2_card'] = {'suit': suit, 'value': value, 'name': card['name']}
                game_state['player2_warp'] = card['warp'].copy()
                game_state['round'] += 1
                print(f"Player 2 played: {value} of {suit}")
                
                # Compare kartu
                p1_val = get_card_value(game_state['player1_card']['value']) #type: ignore
                p2_val = get_card_value(game_state['player2_card']['value'])
                
                if p1_val > p2_val:
                    game_state['player1_score'] += 1
                    game_state['message'] = f"Player 1 WINS! ({game_state['player1_card']['value']} > {game_state['player2_card']['value']})" #type: ignore
                    print(f">>> Player 1 wins this round! Score: {game_state['player1_score']}-{game_state['player2_score']}")
                elif p2_val > p1_val:
                    game_state['player2_score'] += 1
                    game_state['message'] = f"Player 2 WINS! ({game_state['player2_card']['value']} > {game_state['player1_card']['value']})" #type: ignore
                    print(f">>> Player 2 wins this round! Score: {game_state['player1_score']}-{game_state['player2_score']}")
                else:
                    game_state['message'] = f"WAR! Both played {game_state['player1_card']['value']}!" #type: ignore
                    print(f">>> WAR! Both played {game_state['player1_card']['value']}") #type: ignore
                
                temp_frame = frame.copy()
                cv.putText(temp_frame, game_state['message'], (20, 270),
                           cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                cv.imshow("WAR - Card Game", temp_frame)
                cv.waitKey(2000)
                
                # Reset untuk next round
                game_state['player1_card'] = None
                game_state['player2_card'] = None
                game_state['player1_warp'] = None
                game_state['player2_warp'] = None
                game_state['waiting_for'] = 'player1'
                game_state['message'] = 'Player 1: Letakkan kartu'
        else:
            game_state['message'] = 'Tidak ada kartu terdeteksi. Coba lagi.'
    
    elif key == 27: # ESC
        break

cap.release()
cv.destroyAllWindows()

print("\n=== GAME OVER ===")
print(f"Final Score:")
print(f"Player 1: {game_state['player1_score']}")
print(f"Player 2: {game_state['player2_score']}")

if game_state['player1_score'] > game_state['player2_score']:
    print("\n PLAYER 1 MENANG!")
elif game_state['player2_score'] > game_state['player1_score']:
    print("\n PLAYER 2 MENANG!")
else:
    print("\nSERI!")
