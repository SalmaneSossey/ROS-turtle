#!/usr/bin/env python3
"""
Task 3.1 – Data Collection Script
Opens the webcam and lets you capture frames into labelled directories.

Key bindings:
  u  – save frame to dataset/up
  d  – save frame to dataset/down
  l  – save frame to dataset/left
  r  – save frame to dataset/right
  q  – quit
"""

import os
import time
import cv2

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset')
CLASSES = ['up', 'down', 'left', 'right']
KEY_MAP = {
    ord('u'): 'up',
    ord('d'): 'down',
    ord('l'): 'left',
    ord('r'): 'right',
}
FRAME_SIZE = (640, 480)   # webcam resolution (width x height)

# ──────────────────────────────────────────────────────────────
# Create directories
# ──────────────────────────────────────────────────────────────
for cls in CLASSES:
    os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)
print(f'[INFO] Dataset directory: {DATASET_DIR}')

# Count existing images per class
counters = {}
for cls in CLASSES:
    existing = len([
        f for f in os.listdir(os.path.join(DATASET_DIR, cls))
        if f.lower().endswith(('.jpg', '.png'))
    ])
    counters[cls] = existing
    print(f'  {cls}: {existing} images already saved')

# ──────────────────────────────────────────────────────────────
# Webcam capture loop
# ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])

if not cap.isOpened():
    print('[ERREUR] Impossible d\'ouvrir la webcam.')
    exit(1)

print('\n[INFO] Touches: U=haut, D=bas, L=gauche, R=droite, Q=quitter')

while True:
    ret, frame = cap.read()
    if not ret:
        print('[WARN] Frame manquant.')
        continue

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)

    # Overlay instructions
    instructions = [
        'U=haut | D=bas | L=gauche | R=droite | Q=quitter',
    ]
    for cls in CLASSES:
        instructions.append(f'  {cls}: {counters[cls]} images')

    y = 30
    for line in instructions:
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        y += 25

    cv2.imshow('Collecte de données — Gestes', frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key in KEY_MAP:
        label = KEY_MAP[key]
        filename = os.path.join(DATASET_DIR, label, f'{label}_{int(time.time() * 1000)}.jpg')
        # Optionally crop to a square ROI in the centre for cleaner images
        h, w = frame.shape[:2]
        side = min(h, w)
        cx, cy = w // 2, h // 2
        roi = frame[cy - side // 2: cy + side // 2, cx - side // 2: cx + side // 2]
        cv2.imwrite(filename, roi)
        counters[label] += 1
        print(f'[SAUVEGARDÉ] {filename}  (total {label}: {counters[label]})')

cap.release()
cv2.destroyAllWindows()
print('\n[INFO] Collecte terminée.')
for cls in CLASSES:
    print(f'  {cls}: {counters[cls]} images')
