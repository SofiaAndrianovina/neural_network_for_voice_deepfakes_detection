
!pip install -q librosa transformers scikit-learn scipy matplotlib

import torch
import torch.nn as nn
import numpy as np
import librosa
import os
import random
import json
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
from sklearn.metrics import roc_curve, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, random_split
import warnings
warnings.filterwarnings('ignore')

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

def compute_eer(labels, scores):
    n = len(labels)
    if n == 0:
        return 1.0
    
    indices = np.argsort(scores)
    labels_sorted = np.array(labels)[indices]
    
    total_pos = np.sum(labels)
    total_neg = n - total_pos
    
    if total_pos == 0 or total_neg == 0:
        return 1.0
    
    far = np.zeros(n + 1)
    frr = np.zeros(n + 1)
    
    for i in range(n + 1):
        fp = np.sum(labels_sorted[i:] == 0)
        fn = np.sum(labels_sorted[:i] == 1)
        far[i] = fp / total_neg
        frr[i] = fn / total_pos
    
    diff = np.abs(far - frr)
    idx = np.argmin(diff)
    return (far[idx] + frr[idx]) / 2.0

class AudioDatasetXLSR:
    def __init__(self, data_dir="/content/train", seed=42):
        self.data = []

        real_files = []
        real_dir = os.path.join(data_dir, "real")
        if os.path.exists(real_dir):
            for file in os.listdir(real_dir):
                if file.endswith(('.wav', '.mp3', '.flac')):
                    real_files.append((os.path.join(real_dir, file), 1))

        fake_files = []
        fake_dir = os.path.join(data_dir, "fake")
        if os.path.exists(fake_dir):
            for file in os.listdir(fake_dir):
                if file.endswith(('.wav', '.mp3', '.flac')):
                    fake_files.append((os.path.join(fake_dir, file), 0))

        self.data = real_files + fake_files
        rng = random.Random(seed)
        rng.shuffle(self.data)

        print(f"   Data: {len(self.data)} files")
        print(f"   Real: {len(real_files)}, Fake: {len(fake_files)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path, label = self.data[idx]
        try:
            audio, _ = librosa.load(path, sr=16000, duration=4.0)
            if len(audio) > 64000:
                audio = audio[:64000]
            else:
                audio = np.pad(audio, (0, 64000 - len(audio)))
            return audio.astype(np.float32), label
        except:
            return np.zeros(64000, dtype=np.float32), label

class AttentionHead(nn.Module):
    def __init__(self, input_dim=1024, num_classes=2, hidden_dim=256, dropout=0.5):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        weights = torch.softmax(self.attention(x), dim=1)
        pooled = torch.sum(weights * x, dim=1)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)

class LSTMHead(nn.Module):
    def __init__(self, input_dim=1024, num_classes=2, hidden_dim=128, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True, num_layers=2, dropout=dropout)
        self.attention = AttentionHead(hidden_dim * 2, num_classes, hidden_dim=64, dropout=dropout)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.attention(lstm_out)

class AASISTLightHead(nn.Module):
    def __init__(self, input_dim=1024, num_classes=2, hidden_dim=64, dropout=0.5):
        super().__init__()
        self.spectral_conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        self.temporal_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True, num_layers=1)
        self.graph_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim * 3,
            num_heads=4,
            batch_first=True,
            dropout=dropout
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        spec = x.permute(0, 2, 1)
        spec = self.spectral_conv(spec)
        spec = spec.permute(0, 2, 1)
        temp, _ = self.temporal_lstm(x)
        combined = torch.cat([spec, temp], dim=-1)
        attn_out, _ = self.graph_attn(combined, combined, combined)
        pooled = attn_out.mean(dim=1)
        return self.classifier(pooled)

class XLSRWithHead(nn.Module):
    def __init__(self, head_type="attention", input_dim=1024, num_classes=2, class_weights=None):
        super().__init__()
        
        print(f"   Loading XLS-R backbone...")
        self.backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")
        
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        if head_type == "attention":
            self.head = AttentionHead(input_dim, num_classes)
        elif head_type == "lstm":
            self.head = LSTMHead(input_dim, num_classes)
        elif head_type == "aasist_light":
            self.head = AASISTLightHead(input_dim, num_classes)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")
        
        self.head_type = head_type
        self.class_weights = class_weights
        
        trainable = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"   Trainable parameters (head): {trainable:,}")
        print(f"   Total parameters: {total:,}")
        print(f"   Trainable: {trainable/total*100:.2f}%")
    
    def forward(self, input_values, attention_mask=None, labels=None):
        outputs = self.backbone(input_values, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state
        logits = self.head(embeddings)
        
        loss = None
        if labels is not None:
            if self.class_weights is not None:
                loss = nn.CrossEntropyLoss(weight=self.class_weights)(logits, labels)
            else:
                loss = nn.CrossEntropyLoss()(logits, labels)
        
        return loss, logits

def train_head(head_type, num_epochs=5, batch_size=8, data_dir="/content/train", train_ratio=0.7, patience=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'#'*60}")
    print(f"# EXPERIMENT: {head_type.upper()}")
    print(f"# Batch size: {batch_size}, Patience: {patience}")
    
    print("Loading data...")
    dataset = AudioDatasetXLSR(data_dir=data_dir, seed=42)
    
    all_labels = [label for _, label in dataset.data]
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(all_labels),
        y=all_labels
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    
    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"   Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    print("Creating model...")
    model = XLSRWithHead(head_type=head_type, class_weights=class_weights)
    model.to(device)
    
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")
    
    def prepare_batch(audio_batch, label_batch):
        inputs = feature_extractor(
            audio_batch,
            sampling_rate=16000,
            padding=True,
            return_tensors="pt",
            max_length=64000,
            truncation=True
        )
        return {
            "input_values": inputs.input_values.squeeze(1).to(device),
            "attention_mask": inputs.attention_mask.to(device),
            "labels": torch.tensor(label_batch, dtype=torch.long).to(device)
        }
    
    optimizer = torch.optim.AdamW(
        model.head.parameters(),
        lr=1e-4,
        weight_decay=0.05
    )
    
    print(f"Starting training ({num_epochs} epochs)")
    
    results = {
        'head_type': head_type,
        'train_losses': [],
        'val_accuracies': [],
        'val_eers': [],
        'metrics_per_epoch': [],
        'best_acc': 0,
        'best_eer': 1.0,
        'best_epoch': 0
    }
    
    best_model_state = None
    wait = 0
    
    for epoch in range(num_epochs):
        print(f"\n{'='*50}")
        print(f"EPOCH {epoch+1}/{num_epochs}")
        print(f"{'='*50}")
        
        model.train()
        epoch_loss = 0
        batch_accs = []
        
        for batch_idx, (audios, labels) in enumerate(train_loader):
            batch = prepare_batch(audios.numpy(), labels.numpy())
            loss, logits = model(**batch)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            acc = (preds == batch["labels"]).float().mean().item()
            batch_accs.append(acc)
            
            if batch_idx % 20 == 0:
                print(f"  Batch {batch_idx:3d}: Loss={loss.item():.4f}, Acc={acc:.2%}")
        
        avg_loss = epoch_loss / len(train_loader)
        avg_acc = np.mean(batch_accs) * 100
        results['train_losses'].append(avg_loss)
        print(f"  Average Loss: {avg_loss:.4f}")
        print(f"  Average Train Acc: {avg_acc:.1f}%")
        
        model.eval()
        all_scores = []
        all_preds = []
        all_labels_val = []
        
        with torch.no_grad():
            for audios, labels in val_loader:
                batch = prepare_batch(audios.numpy(), labels.numpy())
                loss, logits = model(**batch)
                probs = torch.softmax(logits, dim=-1)[:, 1]
                preds = torch.argmax(logits, dim=-1)
                
                all_scores.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels_val.extend(batch["labels"].cpu().numpy())
        
        fpr, tpr, thresholds = roc_curve(all_labels_val, all_scores, pos_label=1)
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx] if len(thresholds) > 0 else 0.5
        
        preds_optimal = (np.array(all_scores) >= optimal_threshold).astype(int)
        
        all_metrics = calculate_all_metrics(all_labels_val, preds_optimal, all_scores)
        
        results['metrics_per_epoch'].append(all_metrics)
        results['val_accuracies'].append(all_metrics['accuracy'])
        results['val_eers'].append(all_metrics['eer'])
        
        print(f"  Accuracy (opt threshold): {all_metrics['accuracy']:.1f}%")
        print(f"  Precision: {all_metrics['precision']:.3f}")
        print(f"  Recall: {all_metrics['recall']:.3f}")
        print(f"  F1-Score: {all_metrics['f1']:.3f}")
        print(f"  Specificity: {all_metrics['specificity']:.3f}")
        print(f"  AUC-ROC: {all_metrics['auc_roc']:.3f}")
        print(f"  EER: {all_metrics['eer']:.2f}%")
        print(f"  Optimal threshold: {optimal_threshold:.4f}")
        
        if all_metrics['accuracy'] > results['best_acc']:
            results['best_acc'] = all_metrics['accuracy']
            results['best_eer'] = all_metrics['eer']
            results['best_epoch'] = epoch + 1
            best_model_state = model.state_dict().copy()
            wait = 0
            print(f"  NEW BEST RESULT")
        else:
            wait += 1
            print(f"  Waiting: {wait}/{patience}")
        
        if wait >= patience:
            print(f"\nEarly stopping on epoch {epoch+1}")
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\nRestored best model from epoch {results['best_epoch']}")
    
    return results, model

def calculate_all_metrics(y_true, y_pred, y_scores):
    metrics = {}
    metrics['accuracy'] = accuracy_score(y_true, y_pred) * 100
    metrics['precision'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['auc_roc'] = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else 0.5
    metrics['eer'] = compute_eer(y_true, y_scores)
    
    return metrics

def run_all_experiments(data_dir="/content/train", num_epochs=5, batch_size=8):
    head_types = ['attention', 'lstm', 'aasist_light']
    all_results = {}
    
    for head_type in head_types:
        results, model = train_head(
            head_type=head_type,
            num_epochs=num_epochs,
            batch_size=batch_size,
            data_dir=data_dir,
            patience=2
        )
        
        all_results[head_type] = results
        torch.save(model.state_dict(), f"model_{head_type}_best.pth")
        print(f"Model saved: model_{head_type}_best.pth")
        
        with open(f"results_{head_type}.json", 'w') as f:
            json.dump(results, f, indent=2)
    
    print("\n" + "="*70)
    print(" CLASSIFIER ARCHITECTURES COMPARISON")
    print("="*70)
    print(f"{'Architecture':<20} {'Best Acc':>15} {'Best EER':>15} {'Epoch':>10}")
    print("-"*70)
    
    for head_type, res in all_results.items():
        print(f"{head_type:<20} {res['best_acc']:>14.1f}% {res['best_eer']:>14.2f}% {res['best_epoch']:>10}")
    
    print("="*70)
    
    best_type = min(all_results.keys(), key=lambda x: all_results[x]['best_eer'])
    print(f"\nBEST ARCHITECTURE: {best_type.upper()}")
    print(f"   Best EER: {all_results[best_type]['best_eer']:.2f}%")
    print(f"   Best Accuracy: {all_results[best_type]['best_acc']:.1f}%")
    print(f"   Epoch: {all_results[best_type]['best_epoch']}")
    
    return all_results, best_type

print("="*60)
print(" STAGE 2, TASK 1: CLASSIFIER COMPARISON (FIXED)")
print("="*60)

DATA_DIR = "/content/train"

if not os.path.exists(DATA_DIR):
    print(f"Folder {DATA_DIR} not found")
else:
    print(f"Data found in: {DATA_DIR}")

all_results, best_type = run_all_experiments(
    data_dir=DATA_DIR,
    num_epochs=5,
    batch_size=8
)

print("\n" + "="*60)
print(" EXPERIMENT COMPLETED")
print("="*60)
print(f"BEST ARCHITECTURE: {best_type.upper()}")