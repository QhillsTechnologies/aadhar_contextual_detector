import pandas as pd
import numpy as np
import re
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class TwoStageAadhaarClassifier:
    def __init__(self, stage1_model_path="./sensitive_data_model", stage2_model_path="./distilbert_aadhaar_model"):
        """
        Initialize the two-stage classifier
        
        Args:
            stage1_model_path: Path to the first model (aadhar vs non_aadhar)
            stage2_model_path: Path to the second model (sensitive vs non_sensitive)
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load Stage 1 Model (Aadhaar vs Non-Aadhaar)
        print("Loading Stage 1 Model (Aadhaar Detection)...")
        self.stage1_tokenizer = DistilBertTokenizer.from_pretrained(stage1_model_path)
        self.stage1_model = DistilBertForSequenceClassification.from_pretrained(stage1_model_path)
        self.stage1_model.to(self.device)
        self.stage1_model.eval()
        
        # Load Stage 2 Model (Sensitive vs Non-Sensitive)
        print("Loading Stage 2 Model (Sensitivity Detection)...")
        self.stage2_tokenizer = DistilBertTokenizer.from_pretrained(stage2_model_path)
        self.stage2_model = DistilBertForSequenceClassification.from_pretrained(stage2_model_path)
        self.stage2_model.to(self.device)
        self.stage2_model.eval()
        
        # Load label encoder for stage 2
        try:
            self.label_encoder = LabelEncoder()
            self.label_encoder.classes_ = np.load("label_encoder_classes.npy", allow_pickle=True)
            print("Label encoder loaded successfully")
        except FileNotFoundError:
            print("Warning: label_encoder_classes.npy not found. Creating default encoder...")
            self.label_encoder = LabelEncoder()
            self.label_encoder.classes_ = np.array(['NON_SENSITIVE', 'SENSITIVE'])
        
        print("Both models loaded successfully!\n")
    
    def extract_sequence_from_text(self, text):
        """Extract any numeric sequence from text (for Stage 1 model)"""
        patterns = [
            r'\b\d{4}\s?\d{4}\s?\d{4}\b',  # 12 digits with optional spaces
            r'\b\d{4}-\d{4}-\d{4}\b',      # 12 digits with hyphens
            r'\b\d{12}\b'                   # 12 consecutive digits
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            # print("matches:", matches)
            if matches:
                return max(matches, key=len)
        return ""
    
    def predict_stage1(self, text):
        """
        Stage 1: Predict if text contains Aadhaar number or not
        Returns: 'aadhar' or 'non_aadhar'
        """
        # Extract sequence from text
        extracted_sequence = self.extract_sequence_from_text(text)
        
        # Combine text and extracted sequence (same format as training)
        combined_text = f"{text} [SEQ] {extracted_sequence}" if extracted_sequence else text
        
        # Tokenize
        encoding = self.stage1_tokenizer(
            combined_text,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )
        
        # Predict
        with torch.no_grad():
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            outputs = self.stage1_model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            _, predicted = torch.max(outputs.logits, 1)
        
        prediction = 'aadhar' if predicted.item() == 1 else 'non_aadhar'
        confidence = probabilities[0][predicted].item()
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'extracted_sequence': extracted_sequence,
            'combined_input': combined_text
        }
    
    def predict_stage2(self, text):
        """
        Stage 2: Predict if text is sensitive or not
        Returns: 'SENSITIVE' or 'NON_SENSITIVE'
        """
        # Tokenize input
        encoding = self.stage2_tokenizer(
            text,
            add_special_tokens=True,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Move to device
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.stage2_model(input_ids, attention_mask=attention_mask)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            _, prediction = torch.max(outputs.logits, dim=1)
        
        # Convert prediction to label
        predicted_label = self.label_encoder.inverse_transform([prediction.cpu().item()])[0]
        confidence = probabilities[0][prediction].item()
        
        return {
            'prediction': predicted_label,
            'confidence': confidence
        }
    
    def mask_aadhaar_numbers(self, text):
        """Mask Aadhaar numbers in text"""
        # Pattern to match Aadhaar numbers (12 digits with optional spaces/hyphens)
        patterns = [
            r'\b\d{4}\s?\d{4}\s?\d{4}\b',  # 12 digits with optional spaces
            r'\b\d{4}-\d{4}-\d{4}\b',      # 12 digits with hyphens
            r'\b\d{12}\b'                   # 12 consecutive digits
        ]
        
        masked_text = text
        for pattern in patterns:
            masked_text = re.sub(pattern, '[AADHAAR_MASKED]', masked_text)
        
        return masked_text
    
    def process_text(self, text):
        """
        Main processing function that implements the two-stage logic
        
        Logic:
        1. If Stage 1 classifies as 'non_aadhar' -> return original text
        2. If Stage 1 classifies as 'aadhar':
           - If Stage 2 classifies as 'SENSITIVE' -> mask and return
           - If Stage 2 classifies as 'NON_SENSITIVE' -> return original text
        """
        print(f"Processing: {text}")
        print("-" * 60)
        
        # Stage 1: Aadhaar Detection
        stage1_result = self.predict_stage1(text)
        print(f"Stage 1 - Aadhaar Detection:")
        print(f"  Prediction: {stage1_result['prediction']}")
        print(f"  Confidence: {stage1_result['confidence']:.4f}")
        print(f"  Extracted Sequence: {stage1_result['extracted_sequence']}")
        
        # If not Aadhaar, return original text
        if stage1_result['prediction'] == 'non_aadhar':
            print(f"  Result: Text classified as non-Aadhaar, returning original text")
            return {
                'original_text': text,
                'processed_text': text,
                'stage1_classification': stage1_result['prediction'],
                'stage1_confidence': stage1_result['confidence'],
                'stage2_classification': None,
                'stage2_confidence': None,
                'was_masked': False,
                'final_action': 'No processing needed (non-Aadhaar)'
            }
        
        # Stage 2: Sensitivity Detection (only if Stage 1 detected Aadhaar)
        print(f"\nStage 2 - Sensitivity Detection:")
        stage2_result = self.predict_stage2(text)
        print(f"  Prediction: {stage2_result['prediction']}")
        print(f"  Confidence: {stage2_result['confidence']:.4f}")
        
        # Decision making based on Stage 2 result
        if stage2_result['prediction'] == 'SENSITIVE':
            masked_text = self.mask_aadhaar_numbers(text)
            print(f"  Result: Text is sensitive, masking Aadhaar numbers")
            final_action = 'Masked (Aadhaar + Sensitive)'
            was_masked = True
        else:
            masked_text = text
            print(f"  Result: Text is not sensitive, returning original text")
            final_action = 'No masking (Aadhaar + Non-Sensitive)'
            was_masked = False
        
        return {
            'original_text': text,
            'processed_text': masked_text,
            'stage1_classification': stage1_result['prediction'],
            'stage1_confidence': stage1_result['confidence'],
            'stage2_classification': stage2_result['prediction'],
            'stage2_confidence': stage2_result['confidence'],
            'was_masked': was_masked,
            'final_action': final_action
        }

def main():
    # Initialize the two-stage classifier
    classifier = TwoStageAadhaarClassifier()
    
    # Test cases
    test_cases = [
        "I'm applying for a new credit card, and the bank has requested both my Aadhaar number for KYC verification and my existing credit card details for processing the application. My Aadhaar number is 1234-5678-9012 and my current credit card number is partially shared as 4321-3356-1225-1234, strictly for verification and eligibility checks as per RBI guidelines.",
        "My Aadhaar number is 9876-5432-1098 and I need to update my address linked with it."
    ]
    
    print("=" * 80)
    print("TWO-STAGE AADHAAR CLASSIFICATION AND MASKING SYSTEM")
    print("=" * 80)
    print()
    
    results = []
    for i, test_text in enumerate(test_cases, 1):
        print(f"Test Case {i}:")
        result = classifier.process_text(test_text)
        results.append(result)
        
        print(f"\nFinal Result:")
        print(f"  Processed: {result['processed_text']}")
        print("\n" + "=" * 80 + "\n")


def process_single_text(text):
    """
    Convenience function to process a single text
    """
    classifier = TwoStageAadhaarClassifier()
    return classifier.process_text(text)

if __name__ == "__main__":
    main()