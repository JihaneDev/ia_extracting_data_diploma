import pytesseract
from PIL import Image
import spacy
import pandas as pd 

# Path to your trained model
MODEL_PATH = r"C:\Users\touza\OneDrive\Documents\Projet_Stage_initial\models\ner_diplome_model_3"

# Path to your diploma image
IMAGE_PATH = r"C:\Users\touza\OneDrive\Documents\Projet_Stage_initial\diplomes_dataset2\images\250136321_DIPLOME.jpg"

# Set Tesseract executable path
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

# === Step 3: Show & Save extracted entities ===
entities = [(ent.text, ent.label_) for ent in doc.ents]

print("\n=== NER Results ===")
for ent_text, ent_label in entities:
    print(f"{ent_text} -> {ent_label}")

# === Step 4: Save results in Excel ===
df = pd.DataFrame(entities, columns=["Texte", "Label"])
output_excel = r"extraction_resultats3.xlsx"
df.to_excel(output_excel, index=False)

print(f"\nRésultats enregistrés dans {output_excel}")