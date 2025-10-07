import spacy
from spacy.tokens import DocBin
import random
import spacy
from spacy.training.example import Example
LABELS = ["NOM", "PRENOM", "DIPLOME", "SPECIALITE", "ANNEE"]


TRAIN_DATA=[]


nlp = spacy.blank("fr")
ner = nlp.add_pipe("ner")

# Add labels
for label in LABELS:
    ner.add_label(label)

# Prepare training
optimizer = nlp.begin_training()
for itn in range(30):
    random.shuffle(TRAIN_DATA)
    losses = {}
    for text, annotations in TRAIN_DATA:
        doc = nlp.make_doc(text)
        example = Example.from_dict(doc, annotations)
        nlp.update([example], drop=0.2, losses=losses)
    print(f"Iteration {itn}, Losses: {losses}")

# Save model
nlp.to_disk("ner_diplome_model")
