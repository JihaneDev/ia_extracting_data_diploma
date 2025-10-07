import cv2
import numpy as np
import os
from pdf2image import convert_from_path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # Désactive la limite de sécurité

# === 1. PDF to High-Res JPG ===
def pdf_to_png(input_folder, temp_folder, dpi=400):
    os.makedirs(temp_folder, exist_ok=True)
    for file in os.listdir(input_folder):
        if file.lower().endswith(".pdf"):
            pdf_path = os.path.join(input_folder, file)
            pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=POPPLER_PATH)
            for i, page in enumerate(pages):
                out_name = f"{os.path.splitext(file)[0]}.png"
                page.save(os.path.join(temp_folder, out_name), "PNG")
                print(f"Converted {file} → {out_name}")
# === 2. Gentle Deskew (only if angle < 5°) ===
def gentle_deskew(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(bw > 0))
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) > 0.5 and abs(angle) < 5:
        (h, w) = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    return img

# === 3. Safe Preprocessing ===
def safe_preprocess(img):
    img = gentle_deskew(img)  # Only minor deskew
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Light denoise without losing details
    gray = cv2.fastNlMeansDenoising(gray, h=15)
    # Slight contrast boost
    gray = cv2.convertScaleAbs(gray, alpha=1.2, beta=10)
    
    _, bw = cv2.threshold(gray, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return bw

# === 4. Main Runner ===
POPPLER_PATH = r"C:\poppler-24.08.0\Library\bin" 
input_folder = r"C:\Projet_Diplome\dataset\val\pdfs"
temp_folder = "temp_images_2"
output_folder = "diplome_training_2"
os.makedirs(output_folder, exist_ok=True)

pdf_to_png(input_folder, temp_folder)

for folder in [input_folder, temp_folder]:
    for file in os.listdir(folder):
        if file.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')):
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            processed = safe_preprocess(img)
            save_path = os.path.join(output_folder, file)
            cv2.imwrite(save_path, processed)
            print(f"Processed {file} → {save_path}")
