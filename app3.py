import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizer, 
    DistilBertForSequenceClassification
)
from torch.optim import AdamW
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Regex patterns for extracting sequences during testing
PATTERNS = {
    'numbers': [
        r'\b\d+(?:[-.\s]?\d+)*\b',  # Any sequence of digits with optional separators
        r'\b\d+\b'  # Simple consecutive digits
    ]
}

def extract_sequence_from_text(text):
    """Extract any numeric sequence from text"""
    # Use the general number patterns
    for pattern in PATTERNS['numbers']:
        matches = re.findall(pattern, text)
        if matches:
            # Return the longest match (most likely to be the important number)
            return max(matches, key=len)
    
    return ""

# Dataset Class
class SensitiveDataDataset(Dataset):
    def __init__(self, texts, sequences, labels, tokenizer, max_length=128):
        self.texts = texts
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        sequence = str(self.sequences[idx]) if self.sequences[idx] else ""
        label = self.labels[idx]
        
        # Combine text and sequence with special separator
        combined_text = f"{text} [SEQ] {sequence}" if sequence else text
        
        encoding = self.tokenizer(
            combined_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# Training function
def train_epoch(model, data_loader, optimizer, device):
    model.train()
    total_loss = 0
    correct_predictions = 0
    total_predictions = 0
    
    for batch in tqdm(data_loader, desc='Training'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        _, predicted = torch.max(outputs.logits, 1)
        correct_predictions += (predicted == labels).sum().item()
        total_predictions += labels.size(0)
    
    return total_loss / len(data_loader), correct_predictions / total_predictions

# Evaluation function
def evaluate_model(model, data_loader, device):
    model.eval()
    predictions = []
    actual_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            _, predicted = torch.max(outputs.logits, 1)
            predictions.extend(predicted.cpu().numpy())
            actual_labels.extend(labels.cpu().numpy())
    
    return predictions, actual_labels

# Prediction function for new text (only context provided)
def predict_from_context(model, tokenizer, context_text, device):
    """
    Predict from context text only - extracts sequence automatically
    """
    # Extract sequence from context using regex
    extracted_sequence = extract_sequence_from_text(context_text)
    
    # Combine context and extracted sequence
    combined_text = f"{context_text} [SEQ] {extracted_sequence}" if extracted_sequence else context_text
    
    # Tokenize
    encoding = tokenizer(
        combined_text,
        truncation=True,
        padding='max_length',
        max_length=128,
        return_tensors='pt'
    )
    
    model.eval()
    with torch.no_grad():
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        _, predicted = torch.max(outputs.logits, 1)
    
    return {
        'prediction': 'aadhar' if predicted.item() == 1 else 'non_aadhar',
        'confidence': probabilities[0][predicted].item(),
        'extracted_sequence': extracted_sequence,
        'input_used': combined_text
    }

# Main training code
def main():
    # Load data (assuming you already have context, sequence, and label columns)
    df = pd.read_csv('dataset (1).csv')
    
    # Prepare data
    df['context'] = df['context'].astype(str).str.strip()
    df['sequence'] = df['sequence'].astype(str).fillna('')  # Handle missing sequences
    df['label'] = df['label'].apply(lambda x: 1 if x == 'aadhar' else 0)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    print(f"Sequences available: {(df['sequence'] != '').sum()}")
    
    # Show some examples
    print("\nSample data:")
    print(df[['context', 'sequence', 'label']].head())
    
    # Split data
    train_texts, test_texts, train_sequences, test_sequences, train_labels, test_labels = train_test_split(
        df['context'].tolist(),
        df['sequence'].tolist(),
        df['label'].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df['label']
    )
    
    train_texts, val_texts, train_sequences, val_sequences, train_labels, val_labels = train_test_split(
        train_texts,
        train_sequences,
        train_labels,
        test_size=0.2,
        random_state=42,
        stratify=train_labels
    )
    
    print(f"Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")
    
    # Initialize tokenizer and model
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=2
    )
    model.to(device)
    
    # Create datasets and dataloaders
    train_dataset = SensitiveDataDataset(train_texts, train_sequences, train_labels, tokenizer)
    val_dataset = SensitiveDataDataset(val_texts, val_sequences, val_labels, tokenizer)
    test_dataset = SensitiveDataDataset(test_texts, test_sequences, test_labels, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)
    test_loader = DataLoader(test_dataset, batch_size=16)
    
    # Training setup
    optimizer = AdamW(model.parameters(), lr=2e-5)
    epochs = 8
    

    
    # Training loop
    for epoch in range(epochs):
        print(f'\nEpoch {epoch + 1}/{epochs}')
        print('-' * 50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)
        
        # Validate
        val_predictions, val_actual = evaluate_model(model, val_loader, device)
        val_accuracy = accuracy_score(val_actual, val_predictions)
        
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}')
        print(f'Val Accuracy: {val_accuracy:.4f}')
    
    # Test evaluation
    test_predictions, test_actual = evaluate_model(model, test_loader, device)
    test_accuracy = accuracy_score(test_actual, test_predictions)
    
    print(f'\nTest Accuracy: {test_accuracy:.4f}')
    print('\nClassification Report:')
    print(classification_report(test_actual, test_predictions, 
                               target_names=['non_aadhar', 'aadhar']))
    
    # Save model
    model.save_pretrained('./sensitive_data_model')
    tokenizer.save_pretrained('./sensitive_data_model')
    print('\nModel saved to ./sensitive_data_model')
    
    # Test prediction on new examples (only context provided)
    print('\n' + '='*60)
    print('TESTING: Predicting from context only (like real usage)')
    print('='*60)
    
    test_examples = [
        "this is my aadhar number 4125 8534 5236",
        "my credit card is 4532-1234-5678-9012", 
        "call me at 9876543210",
        "please provide your id number 1234 5678 9012"
    ]
    
    for text in test_examples:
        result = predict_from_context(model, tokenizer, text, device)
        print(f"Input: {text}")
        print(f"Extracted: {result['extracted_sequence']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Model input: {result['input_used']}")
        print("-" * 50)

if __name__ == "__main__":
    main()