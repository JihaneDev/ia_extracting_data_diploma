📘 Overview

This project was developed as part of an engineering internship at the Ministry of Economy and Finance (MEF), Morocco.
It aims to automate the extraction and verification of diploma data submitted by candidates through the MEF recruitment platform.

The system leverages Image Processing, Optical Character Recognition (OCR), and Natural Language Processing (NLP) to extract key information such as:

Candidate’s Name and Surname

Type of Diploma

Specialization

Graduation Year

Issuing Institution

Extracted information is then stored and verified against data in a SQL Server database.

🧠 Project Objectives

Image Preprocessing — Enhance diploma images using OpenCV:

Binarization, denoising, contrast adjustment, and rotation correction.

Text Extraction — Apply PyTesseract (OCR) to extract raw text from processed images.

Entity Recognition (NER) — Use SpaCy to identify key entities within the extracted text.

Data Verification — Compare the extracted information with data stored in the recruitment database.

Automation — Eliminate manual verification errors and accelerate the recruitment process.

🏗️ System Architecture
PDF Diplomas
     │
     ▼
[PDF2Image + OpenCV]  →  Image Preprocessing
     │
     ▼
[PyTesseract OCR]     →  Text Extraction
     │
     ▼
[Regex + RapidFuzz]   →  Text Cleaning & Matching
     │
     ▼
[SpaCy NER Model]     →  Entity Recognition
     │
     ▼
[PyODBC + SQL Server] →  Verification & Storage

⚙️ Technologies Used
Category	Technology / Library	Purpose
Language	Python 3	Core implementation
IDE	Visual Studio Code	Development environment
Image Processing	OpenCV, Pillow, pdf2image, NumPy	Preprocessing and image manipulation
OCR	PyTesseract	Text extraction from diploma images
NLP / ML	SpaCy	Named Entity Recognition (NER)
Text Matching	Regex, Unicodedata, RapidFuzz	Cleaning and fuzzy matching
Database	SQL Server (via PyODBC)	Data storage and verification
Data Format	JSON	Model training and structured outputs
🧩 Implementation Steps
1. Image Preprocessing

Convert PDF diplomas into high-resolution PNG images.

Apply gentle deskewing, grayscale conversion, denoising, and contrast enhancement.

2. OCR and Data Cleaning

Extract text from preprocessed images.

Normalize and clean text (remove accents, unwanted characters, fix OCR errors).

3. Training the NER Model

Annotate data (JSON format) for entities like NOM, PRENOM, TYPEDIPLOME, SPECIALITE, ANNEEDIPLOME.

Train a SpaCy model (blank French pipeline) with 80/20 train-validation split.

4. Model Validation

Evaluate performance with Precision, Recall, and F1-score metrics.

Save the final trained model for deployment.

5. Integration

Connect the model to a local SQL Server database.

