import pytesseract
from PIL import Image
import spacy

# Path to your trained model
MODEL_PATH = "ner_diplome_model"

# Path to your diploma image
IMAGE_PATH = r"C:\Projet_Diplome\processed_diplomas_val\250136844_DIPLOME.png"

# Set Tesseract executable path (update if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# === Step 1: OCR the diploma ===
img = Image.open(IMAGE_PATH)
text = pytesseract.image_to_string(img, lang="fra")  # OCR in French
print("=== OCR Extracted Text ===")
print(text)

# === Step 2: Load trained NER model ===
nlp = spacy.load(MODEL_PATH)

# Process the OCR text
doc = nlp(text)

# === Step 3: Show extracted entities ===
print("\n=== NER Results ===")
for ent in doc.ents:
    print(f"{ent.text} -> {ent.label_}")
