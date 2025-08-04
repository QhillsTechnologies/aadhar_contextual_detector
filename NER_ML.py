import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast, 
    DistilBertForTokenClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
import numpy as np
from tqdm import tqdm
import re
from seqeval.metrics import accuracy_score

# Label mapping
label_to_id = {'O': 0, 'B-AADHAAR': 1, 'I-AADHAAR': 2}
id_to_label = {v: k for k, v in label_to_id.items()}

class AadhaarTokenDataset(Dataset):
    def __init__(self, tokenized_inputs, labels):
        self.tokenized_inputs = tokenized_inputs
        self.labels = labels

    def __len__(self):
        return len(self.tokenized_inputs['input_ids'])

    def __getitem__(self, idx):
        return {
            'input_ids': torch.tensor(self.tokenized_inputs['input_ids'][idx], dtype=torch.long),
            'attention_mask': torch.tensor(self.tokenized_inputs['attention_mask'][idx], dtype=torch.long),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def extract_aadhaar_positions(original_text, masked_text):
    """
    Find positions where Aadhaar numbers were masked by comparing original and masked text
    """
    # Find what was replaced with [Aadhar Masked]
    masked_pattern = r'\[Aadhar Masked\]'
    
    # Split both texts to find differences
    original_words = original_text.split()
    masked_words = masked_text.split()
    
    aadhaar_positions = []
    
    # Simple approach: find Aadhaar number patterns in original text
    # Aadhaar format: XXXX-XXXX-XXXX or XXXX XXXX XXXX or XXXXXXXXXXXX
    aadhaar_pattern = r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b'
    
    matches = list(re.finditer(aadhaar_pattern, original_text))
    
    for match in matches:
        start_pos = match.start()
        end_pos = match.end()
        aadhaar_positions.append((start_pos, end_pos))
    
    return aadhaar_positions

def create_bio_labels(text, aadhaar_positions, tokenizer):
    """
    Create BIO labels for tokens based on Aadhaar positions
    """
    # Tokenize the text
    tokenized = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=512)
    tokens = tokenized.tokens()
    offset_mapping = tokenized['offset_mapping']
    
    # Initialize all labels as 'O'
    labels = ['O'] * len(tokens)
    
    # Mark Aadhaar tokens
    for start_pos, end_pos in aadhaar_positions:
        first_token = True
        for i, (token_start, token_end) in enumerate(offset_mapping):
            # Skip special tokens
            if token_start == token_end == 0:
                continue
                
            # Check if token overlaps with Aadhaar span
            if token_start >= start_pos and token_end <= end_pos:
                if first_token:
                    labels[i] = 'B-AADHAAR'
                    first_token = False
                else:
                    labels[i] = 'I-AADHAAR'
    
    return labels, tokens

def preprocess_data(csv_file_path, tokenizer, max_length=512):
    """
    Load CSV data and convert to token classification format
    """
    df = pd.read_csv(csv_file_path)
    
    all_tokens = []
    all_labels = []
    
    for idx, row in df.iterrows():
        original_text = row['context']
        masked_text = row['label']
        
        # Find Aadhaar positions
        aadhaar_positions = extract_aadhaar_positions(original_text, masked_text)
        
        # Create BIO labels
        labels, tokens = create_bio_labels(original_text, aadhaar_positions, tokenizer)
        
        # Convert string labels to IDs
        label_ids = [label_to_id[label] for label in labels]
        
        all_tokens.append(tokens)
        all_labels.append(label_ids)
    
    # Tokenize all texts
    texts = df['context'].tolist()
    tokenized_inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors=None
    )
    
    # Align labels with tokenized inputs
    aligned_labels = []
    for i, labels in enumerate(all_labels):
        # Pad or truncate labels to match tokenized length
        input_ids_length = len(tokenized_inputs['input_ids'][i])
        
        if len(labels) < input_ids_length:
            # Pad with 'O' labels
            labels.extend([label_to_id['O']] * (input_ids_length - len(labels)))
        elif len(labels) > input_ids_length:
            # Truncate labels
            labels = labels[:input_ids_length]
        
        aligned_labels.append(labels)
    
    return tokenized_inputs, aligned_labels

class AadhaarTokenClassifier:
    def __init__(self, model_name='distilbert-base-uncased'):
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
        self.model = DistilBertForTokenClassification.from_pretrained(
            model_name, 
            num_labels=len(label_to_id)
        )
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
    def train(self, csv_file_path, epochs=7, batch_size=16, learning_rate=5e-5):
        """Train the model"""
        print("Preprocessing data...")
        tokenized_inputs, labels = preprocess_data(csv_file_path, self.tokenizer)
        
        # Split data
        train_inputs, val_inputs, train_labels, val_labels = train_test_split(
            tokenized_inputs['input_ids'], labels, test_size=0.2, random_state=42
        )
        train_masks, val_masks = train_test_split(
            tokenized_inputs['attention_mask'], test_size=0.2, random_state=42
        )
        
        # Create datasets
        train_tokenized = {
            'input_ids': train_inputs,
            'attention_mask': train_masks
        }
        val_tokenized = {
            'input_ids': val_inputs,
            'attention_mask': val_masks
        }
        
        train_dataset = AadhaarTokenDataset(train_tokenized, train_labels)
        val_dataset = AadhaarTokenDataset(val_tokenized, val_labels)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        # Optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            total_loss = 0
            
            for batch in tqdm(train_loader, desc="Training"):
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(train_loader)
            print(f"Average training loss: {avg_loss:.4f}")
            
            # Validation
            self.evaluate(val_loader)
    
    def evaluate(self, val_loader):
        """Evaluate the model"""
        self.model.eval()
        predictions, true_labels = [], []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
                # Get predictions
                preds = torch.argmax(outputs.logits, dim=2)
                
                # Convert to list and filter out ignored tokens
                for i in range(len(preds)):
                    pred_list = []
                    true_list = []
                    for j in range(len(preds[i])):
                        if attention_mask[i][j] == 1:  # Only consider non-padded tokens
                            pred_list.append(id_to_label[preds[i][j].item()])
                            true_list.append(id_to_label[labels[i][j].item()])
                    
                    predictions.append(pred_list)
                    true_labels.append(true_list)
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, predictions)
        print(f"Validation Accuracy: {accuracy:.4f}")
        
        self.model.train()
    
    def predict_and_mask(self, text):
        """Predict Aadhaar tokens and return masked text"""
        # Tokenize input
        tokenized = self.tokenizer(
            text, 
            return_offsets_mapping=True, 
            truncation=True, 
            max_length=512,
            return_tensors='pt'
        )
        
        input_ids = tokenized['input_ids'].to(self.device)
        attention_mask = tokenized['attention_mask'].to(self.device)
        offset_mapping = tokenized['offset_mapping'][0]
        
        # Get predictions
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=2)[0]
        
        # Find Aadhaar spans
        aadhaar_spans = []
        current_span = None
        
        for i, pred in enumerate(predictions):
            pred_label = id_to_label[pred.item()]
            token_start, token_end = offset_mapping[i]
            
            if pred_label == 'B-AADHAAR':
                if current_span:
                    aadhaar_spans.append(current_span)
                current_span = [token_start.item(), token_end.item()]
            elif pred_label == 'I-AADHAAR' and current_span:
                current_span[1] = token_end.item()
            elif pred_label == 'O' and current_span:
                aadhaar_spans.append(current_span)
                current_span = None
        
        if current_span:
            aadhaar_spans.append(current_span)
        
        # Replace Aadhaar numbers with mask
        masked_text = text
        for start, end in reversed(aadhaar_spans):  # Reverse to maintain positions
            masked_text = masked_text[:start] + '[Aadhar Masked]' + masked_text[end:]
        
        return masked_text
    
    def save_model(self, path):
        """Save the trained model"""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load a trained model"""
        self.model = DistilBertForTokenClassification.from_pretrained(path)
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(path)
        self.model.to(self.device)
        print(f"Model loaded from {path}")

# Usage example
if __name__ == "__main__":
    # Initialize classifier
    classifier = AadhaarTokenClassifier()
   
    # Option 1: Train a new model
    # print("Training model...")
    # classifier.train('data/aadhaar_context_label_dataset (1).csv', epochs=10) 
    # classifier.save_model('./aadhaar_model')
    
    # Option 2: Load previously trained model
    # Uncomment this line if you have a saved model
    classifier.load_model('./aadhaar_model')
    
    # Test prediction
    test_text = "I have an Aadhaar number 1234 5678 9012 and my mobile number is 9876543298 also my credit card number is 4321-3356-1225-1234."
    masked_text = classifier.predict_and_mask(test_text)
    print(f"Original: {test_text}")
    print(f"Masked: {masked_text}")
