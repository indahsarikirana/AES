"""
Model Comparison Script for AES Models
Evaluates multiple trained models on the same test set and finds the best one.
"""

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import mean_squared_error
from tqdm import tqdm
import os

# ============================================
# Dataset Class (same as training)
# ============================================
class EssayDataset(Dataset):
    def __init__(self, path, tokenizer, max_seq_len=512, lowercase=True):
        self.data = pd.read_csv(path)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.lowercase = lowercase
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        row = self.data.iloc[index]
        
        soal = str(row['Soal'])
        jawaban = str(row['Jawaban'])
        skor = float(row['label'])
        
        normalized_label = skor / 10.0
        
        if self.lowercase:
            soal = soal.lower()
            jawaban = jawaban.lower()
        
        text_combined = f"{soal} {jawaban}"
        
        encoded_inputs = self.tokenizer(
            text_combined,
            max_length=self.max_seq_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=True
        )
        
        return {
            'input_ids': torch.tensor(encoded_inputs['input_ids'], dtype=torch.long),
            'token_type_ids': torch.tensor(encoded_inputs['token_type_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(encoded_inputs['attention_mask'], dtype=torch.long),
            'labels': torch.tensor(normalized_label, dtype=torch.float),
            'raw_score': skor
        }

def collate_fn(batch):
    input_ids = torch.stack([item['input_ids'] for item in batch])
    token_type_ids = torch.stack([item['token_type_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    raw_scores = [item['raw_score'] for item in batch]
    
    return input_ids, token_type_ids, attention_mask, labels, raw_scores

# ============================================
# Evaluation Function
# ============================================
def evaluate_model(model_path, test_loader, device):
    """Evaluate a single model on test set"""
    print(f"\n{'='*60}")
    print(f"Evaluating: {os.path.basename(model_path)}")
    print(f"{'='*60}")
    
    # Load tokenizer and model
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model = model.to(device)
    model.eval()
    
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for input_ids, token_type_ids, attention_mask, labels, _ in tqdm(test_loader, desc="Testing"):
            input_ids = input_ids.to(device)
            token_type_ids = token_type_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            outputs = model(
                input_ids=input_ids,
                token_type_ids=token_type_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            logits = outputs.logits
            
            total_loss += loss.item()
            
            all_preds.extend(logits.squeeze(-1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    avg_loss = total_loss / len(test_loader)
    
    # Denormalize predictions and labels
    all_preds_denorm = np.array(all_preds) * 10.0
    all_labels_denorm = np.array(all_labels) * 10.0
    
    # Clip predictions to valid range
    all_preds_denorm = np.clip(all_preds_denorm, 0, 10)
    
    # Calculate RMSE
    mse = mean_squared_error(all_labels_denorm, all_preds_denorm)
    rmse = np.sqrt(mse)
    
    print(f"Test Loss: {avg_loss:.4f}")
    print(f"Test RMSE: {rmse:.4f}")
    
    return {
        'model_name': os.path.basename(model_path),
        'model_path': model_path,
        'loss': avg_loss,
        'rmse': rmse,
        'predictions': all_preds_denorm,
        'labels': all_labels_denorm
    }

# ============================================
# Main Comparison
# ============================================
def main():
    # Configuration
    TEST_DATA_PATH = "D:/KULIAH/TA/AES/aes/data/processed/test.csv"
    BATCH_SIZE = 16
    
    # List of models to compare
    MODEL_PATHS = [
        "D:/KULIAH/TA/AES/aes/models/model_aes_lr_1e-5_batch_8",
        "D:/KULIAH/TA/AES/aes/models/model_aes_lr_1e-5_batch_16",
        "D:/KULIAH/TA/AES/aes/models/model_aes_lr_1e-5_batch_32",
        "D:/KULIAH/TA/AES/aes/models/model_aes_lr_2e-5_batch_8",
        "D:/KULIAH/TA/AES/aes/models/model_aes_lr_2e-5_batch_16",
        "D:/KULIAH/TA/AES/aes/models/model_aes_lr_2e-5_batch_32",
        "D:/KULIAH/TA/AES/aes/models/model_aes_lr_3e-5_batch_8",
        "D:/KULIAH/TA/AES/aes/models/model_aes_lr_3e-5_batch_16",
        "D:/KULIAH/TA/AES/aes/models/model_aes_lr_3e-5_batch_32",
    ]
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🔧 Using device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Load test data (using first model's tokenizer for dataset creation)
    print(f"\n📊 Loading test data from: {TEST_DATA_PATH}")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATHS[0])
    test_dataset = EssayDataset(TEST_DATA_PATH, tokenizer)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        collate_fn=collate_fn
    )
    print(f"   Test samples: {len(test_dataset)}")
    
    # Evaluate all models
    results = []
    for model_path in MODEL_PATHS:
        if not os.path.exists(model_path):
            print(f"\n⚠️  Model not found: {model_path} - SKIPPING")
            continue
        
        result = evaluate_model(model_path, test_loader, device)
        results.append(result)
    
    # ============================================
    # Summary and Best Model
    # ============================================
    print(f"\n\n{'='*80}")
    print(f"{'COMPARISON SUMMARY':^80}")
    print(f"{'='*80}\n")
    
    # Sort by RMSE (lower is better)
    results_sorted = sorted(results, key=lambda x: x['rmse'])
    
    # Print table
    print(f"{'Rank':<6} {'Model Name':<35} {'Test Loss':<12} {'Test RMSE':<12}")
    print(f"{'-'*80}")
    
    for rank, result in enumerate(results_sorted, 1):
        marker = "🏆" if rank == 1 else "  "
        print(f"{marker} {rank:<4} {result['model_name']:<35} {result['loss']:<12.4f} {result['rmse']:<12.4f}")
    
    # Best model
    best_model = results_sorted[0]
    print(f"\n{'='*80}")
    print(f"{'🏆 BEST MODEL':^80}")
    print(f"{'='*80}")
    print(f"Model: {best_model['model_name']}")
    print(f"Path:  {best_model['model_path']}")
    print(f"RMSE:  {best_model['rmse']:.4f}")
    print(f"Loss:  {best_model['loss']:.4f}")
    print(f"{'='*80}\n")
    
    # Save results to CSV
    results_df = pd.DataFrame([
        {
            'rank': i+1,
            'model_name': r['model_name'],
            'model_path': r['model_path'],
            'test_loss': r['loss'],
            'test_rmse': r['rmse']
        }
        for i, r in enumerate(results_sorted)
    ])
    
    output_file = "model_comparison_results.csv"
    results_df.to_csv(output_file, index=False)
    print(f"📁 Results saved to: {output_file}\n")

if __name__ == "__main__":
    main()
