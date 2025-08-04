Using the Aadhaar Classification Script



# 1. Training the Model
To train a new model (only if needed):

Ensure your dataset (core_context.csv) is in the project directory with context and label columns (labels: SENSITIVE or NON_SENSITIVE).

Run the script:python app.py

# 2. After Training (Make sure to comment this section)
To classify and mask Aadhaar numbers in new text using a pre-trained model:

#dataset_path = "core_context.csv"

#train_model(dataset_path, epochs=7)

Run the script: python app.py


The script will output the original text, classification, processed text, and whether masking was applied.


-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Aadhaar Number Masking
To run the NER_ML.py script for Aadhaar number detection and masking:
First-Time Run (Training)
If running for the first time, ensure aadhaar_context_label_dataset (1).csv (with context and label columns) is in the project directory. Keep the script's main section as:
# Option 1: Train a new model
print("Training model...")
classifier.train('aadhaar_context_label_dataset (1).csv', epochs=10)
classifier.save_model('./aadhaar_model')

# Option 2: Load previously trained model
# Uncomment this line if you have a saved model
#classifier.load_model('./aadhaar_model')

Run:
python NER_ML.py

After Training (Using Pre-Trained Model)
Once training is complete and the model is saved in ./aadhaar_model, modify the script's main section to:
# Option 1: Train a new model
#print("Training model...")
#classifier.train('aadhaar_context_label_dataset (1).csv', epochs=10)
#classifier.save_model('./aadhaar_model')

# Option 2: Load previously trained model
# Uncomment this line if you have a saved model
classifier.load_model('./aadhaar_model')

Run:
python NER_ML.py
