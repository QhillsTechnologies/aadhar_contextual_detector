# Aadhaar Classification and Masking System

A two-stage machine learning system for detecting and masking Aadhaar numbers in text.

## Files Overview

- `app.py` - Stage 2 Model (Sensitive vs Non-Sensitive)
- `app3.py` - Stage 1 Model (Aadhaar vs Non-Aadhaar)  
- `app4.py` - Combined Two-Stage System

## Datasets Required

### For app3.py: `data/dataset (1).csv`
```csv
context,sequence,label
"My Aadhaar is 1234 5678 9012","1234 5678 9012",aadhar
"Call me at 9876543210","9876543210",non_aadhar
```

### For app.py: `data/core_context.csv`
```csv
context,label
"Provide Aadhaar for verification",SENSITIVE
"Training document about formats",NON_SENSITIVE
```

## Training Steps

### 1. Train Stage 1 Model
```bash
python app3.py
```
Creates: `./sensitive_data_model/`

### 2. Train Stage 2 Model

**Before training app.py, UNCOMMENT these lines:**
```python
# Training phase
dataset_path = "data/core_context.csv"
train_model(dataset_path, epochs=7)
```

**COMMENT these lines:**
```python
# sample_texts = [...]
# for text in sample_texts:
#     result = load_model_and_process(...)
```

Run training:
```bash
python app.py
```
Creates: `./distilbert_aadhaar_model/` and `label_encoder_classes.npy`

## Usage (After Training)

### For app.py testing, reverse the comments:

**COMMENT training lines:**
```python
# dataset_path = "data/core_context.csv"
# train_model(dataset_path, epochs=7)
```

**UNCOMMENT testing lines:**
```python
sample_texts = [...]
for text in sample_texts:
    result = load_model_and_process(...)
```

### Run combined system:
```bash
python app4.py
```
----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Aadhaar NER Model

Named Entity Recognition model to detect and mask Aadhaar numbers in text.


## Dataset

Place your CSV file: `data/aadhaar_context_label_dataset (1).csv`

CSV columns:
- `context`: Original text with Aadhaar numbers
- `label`: Text with Aadhaar numbers replaced by `[Aadhar Masked]`

## Usage

### Training Mode

Uncomment in `NER_ML.py`:
```python
# Option 1: Train a new model
print("Training model...")
classifier.train('data/aadhaar_context_label_dataset (1).csv', epochs=10) 
classifier.save_model('./aadhaar_model')
```

Comment out:
```python
# Option 2: Load previously trained model
# classifier.load_model('./aadhaar_model')
```

### Inference Mode

Comment out:
```python
# Option 1: Train a new model
# print("Training model...")
# classifier.train('data/aadhaar_context_label_dataset (1).csv', epochs=10) 
# classifier.save_model('./aadhaar_model')
```

Uncomment:
```python
# Option 2: Load previously trained model
classifier.load_model('./aadhaar_model')
```

## Run

```bash
python NER_ML.py
```