
!pip install -q librosa transformers scikit-learn scipy matplotlib

import copy
import torch
import torch.nn as nn
import numpy as np
import librosa
import os
import random
import json
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
from sklearn.metrics import (
    roc_curve, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, random_split, Dataset
import warnings
warnings.filterwarnings('ignore')

SEED = 42
VAL_AUG_SEED = 20000
CAL_AUG_SEED = 10000

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed()

def compute_eer(labels, scores, n_thresholds=1000):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    
    if len(labels) == 0:
        return 1.0
    if len(np.unique(labels)) < 2:
        return 1.0
    if len(np.unique(scores)) < 2:
        return 0.5
    
    thresholds = np.linspace(0, 1, n_thresholds)
    min_diff = float('inf')
    eer = 0.5
    
    for thr in thresholds:
        preds = (scores >= thr).astype(int)
        
        tn = np.sum((labels == 0) & (preds == 0))
        fp = np.sum((labels == 0) & (preds == 1))
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        fn = np.sum((labels == 1) & (preds == 0))
        tp = np.sum((labels == 1) & (preds == 1))
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 1
        
        diff = abs(fpr - fnr)
        if diff < min_diff:
            min_diff = diff
            eer = (fpr + fnr) / 2.0
    
    return float(eer)

TARGET_LEN = 64000

def _add_noise(audio, snr_db, np_rng):
    signal_power = np.mean(audio ** 2)
    if signal_power < 1e-10:
        return audio
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np_rng.normal(0, np.sqrt(noise_power), audio.shape)
    return audio + noise

def _change_speed(audio, speed_factor):
    try:
        stretched = librosa.effects.time_stretch(audio, rate=speed_factor)
        
        if len(stretched) > TARGET_LEN:
            start = (len(stretched) - TARGET_LEN) // 2
            return stretched[start:start + TARGET_LEN]
        
        if len(stretched) < TARGET_LEN:
            stretched = np.pad(stretched, (0, TARGET_LEN - len(stretched)), mode='reflect')
            return stretched[:TARGET_LEN]
        
        return stretched
    except Exception:
        return audio

def _change_volume(audio, gain_db):
    return audio * (10 ** (gain_db / 20))

def _apply_lowpass(audio, cutoff_hz, sr=16000, order=5):
    try:
        nyquist = sr / 2
        normal_cutoff = cutoff_hz / nyquist
        if normal_cutoff >= 1.0:
            return audio
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        filtered = filtfilt(b, a, audio)
        return filtered.astype(np.float32)
    except Exception:
        return audio

def apply_augment(audio, rng, np_rng):
    aug_type = rng.choice(['noise', 'speed', 'volume', 'lowpass'])
    if aug_type == 'noise':
        return _add_noise(audio, rng.randint(10, 30), np_rng)
    if aug_type == 'speed':
        return _change_speed(audio, rng.uniform(0.8, 1.2))
    if aug_type == 'volume':
        return _change_volume(audio, rng.uniform(-10, 5))
    if aug_type == 'lowpass':
        return _apply_lowpass(audio, rng.randint(2000, 6000))
    return audio

class AudioDatasetXLSR(Dataset):
    def __init__(self, data_dir="/content/train", seed=42):
        self.data = []
        
        real_dir = os.path.join(data_dir, "real")
        fake_dir = os.path.join(data_dir, "fake")
        
        if not os.path.exists(real_dir):
            raise ValueError(f"Folder {real_dir} not found")
        if not os.path.exists(fake_dir):
            raise ValueError(f"Folder {fake_dir} not found")
        
        real_files = []
        for file in sorted(os.listdir(real_dir)):
            if file.endswith(('.wav', '.mp3', '.flac')):
                real_files.append((os.path.join(real_dir, file), 1))
        
        fake_files = []
        for file in sorted(os.listdir(fake_dir)):
            if file.endswith(('.wav', '.mp3', '.flac')):
                fake_files.append((os.path.join(fake_dir, file), 0))
        
        if len(real_files) == 0:
            raise ValueError(f"No audio files in {real_dir}")
        if len(fake_files) == 0:
            raise ValueError(f"No audio files in {fake_dir}")
        
        self.data = real_files + fake_files
        
        rng = random.Random(seed)
        rng.shuffle(self.data)
        
        print(f"   Data: {len(self.data)} files")
        print(f"   Real: {len(real_files)}, Fake: {len(fake_files)}")
        
        if len(real_files) != len(fake_files):
            ratio = max(len(real_files), len(fake_files)) / min(len(real_files), len(fake_files))
            print(f"   Warning: class imbalance (ratio {ratio:.2f}:1)")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        path, label = self.data[idx]
        try:
            audio, _ = librosa.load(path, sr=16000, duration=4.0)
            if len(audio) > TARGET_LEN:
                audio = audio[:TARGET_LEN]
            else:
                audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
            return audio.astype(np.float32), label
        except Exception:
            return np.zeros(TARGET_LEN, dtype=np.float32), label

class AugmentedWrapper(Dataset):
    def __init__(self, dataset, prob=1.0, deterministic=False, base_seed=0):
        self.dataset = dataset
        self.prob = prob
        self.deterministic = deterministic
        self.base_seed = base_seed
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        audio, label = self.dataset[idx]
        if self.deterministic:
            rng = random.Random(self.base_seed + idx)
            np_rng = np.random.RandomState((self.base_seed + idx) % (2**32 - 1))
            if rng.random() < self.prob:
                audio = apply_augment(audio, rng, np_rng)
        else:
            if random.random() < self.prob:
                audio = apply_augment(audio, random, np.random)
        return audio.astype(np.float32), label

class AASISTLightHead(nn.Module):
    def __init__(self, input_dim=1024, num_classes=2, hidden_dim=64, dropout=0.5):
        super().__init__()
        self.spectral_conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        self.temporal_lstm = nn.LSTM(
            input_dim, hidden_dim,
            batch_first=True, bidirectional=True, num_layers=1
        )
        self.graph_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim * 3, num_heads=4,
            batch_first=True, dropout=dropout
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
    def __init__(self, input_dim=1024, num_classes=2, class_weights=None):
        super().__init__()
        print(f"   Loading XLS-R backbone...")
        self.backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.head = AASISTLightHead(input_dim, num_classes)
        self.class_weights = class_weights
        
        trainable = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"   Trainable parameters (head): {trainable:,}")
        print(f"   Total parameters: {total:,}")
        print(f"   Trainable: {trainable/total*100:.2f}%")
    
    def forward(self, input_values, attention_mask=None, labels=None):
        with torch.no_grad():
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

def calculate_all_metrics(y_true, y_pred, y_scores):
    metrics = {}
    metrics['accuracy'] = accuracy_score(y_true, y_pred) * 100
    metrics['precision'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    else:
        metrics['specificity'] = 0
    metrics['auc_roc'] = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else 0.5
    metrics['eer'] = compute_eer(y_true, y_scores) * 100
    return metrics

def json_default(obj):
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)

def run_augmentation_experiments(data_dir="/content/train", num_epochs=5,
                                  batch_size=8, patience=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    print("\nLoading base dataset (without augmentation)...")
    base_dataset = AudioDatasetXLSR(data_dir=data_dir, seed=SEED)
    
    n = len(base_dataset)
    train_size = int(0.60 * n)
    cal_size = int(0.10 * n)
    val_size = n - train_size - cal_size
    train_subset, cal_subset, val_subset = random_split(
        base_dataset, [train_size, cal_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )
    print(f"   Train: {len(train_subset)}, Calibration: {len(cal_subset)}, Val: {len(val_subset)}")
    
    train_labels = [base_dataset.data[idx][1] for idx in train_subset.indices]
    class_weights_np = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    print(f"   Class weights (train): {class_weights_np}")
    
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        "facebook/wav2vec2-xls-r-300m"
    )
    
    def prepare_batch(audio_batch, label_batch):
        inputs = feature_extractor(
            audio_batch, sampling_rate=16000, padding=True,
            return_tensors="pt", max_length=TARGET_LEN, truncation=True
        )
        return {
            "input_values": inputs.input_values.squeeze(1).to(device),
            "attention_mask": inputs.attention_mask.to(device),
            "labels": torch.tensor(label_batch, dtype=torch.long).to(device)
        }
    
    @torch.no_grad()
    def collect_scores(model, loader):
        model.eval()
        scores, labels_out = [], []
        for audios, labels in loader:
            batch = prepare_batch(audios.numpy(), labels.numpy())
            _, logits = model(**batch)
            probs = torch.softmax(logits, dim=-1)[:, 1]
            scores.extend(probs.cpu().numpy())
            labels_out.extend(batch["labels"].cpu().numpy())
        return np.array(scores), np.array(labels_out)
    
    def youden_threshold(labels, scores):
        if len(np.unique(labels)) < 2:
            return 0.5
        fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
        return float(thr[np.argmax(tpr - fpr)])
    
    scenarios = [
        {'name': 'Baseline',    'augment_train': False, 'augment_val': False},
        {'name': 'Aug Only',    'augment_train': True,  'augment_val': False},
        {'name': 'Noisy Only',  'augment_train': False, 'augment_val': True},
        {'name': 'Aug + Noisy', 'augment_train': True,  'augment_val': True},
    ]
    
    all_results = {}
    
    for scenario in scenarios:
        print(f"\n{'#'*70}")
        print(f"# SCENARIO: {scenario['name']}")
        print(f"# Train augmentation: {'ON' if scenario['augment_train'] else 'OFF'}")
        print(f"# Val distortion:     {'ON' if scenario['augment_val'] else 'OFF'}")
        print(f"# Cal distortion:     {'ON' if scenario['augment_val'] else 'OFF'}")
        print(f"{'#'*70}")
        
        set_seed(SEED)
        
        train_data = (AugmentedWrapper(train_subset, prob=0.5, deterministic=False)
                      if scenario['augment_train'] else train_subset)
        
        if scenario['augment_val']:
            val_data = AugmentedWrapper(val_subset, prob=1.0,
                                        deterministic=True, base_seed=VAL_AUG_SEED)
            cal_data = AugmentedWrapper(cal_subset, prob=1.0,
                                        deterministic=True, base_seed=CAL_AUG_SEED)
        else:
            val_data = val_subset
            cal_data = cal_subset
        
        train_loader = DataLoader(train_data, batch_size=batch_size,
                                  shuffle=True, drop_last=True)
        cal_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
        
        class_weights = torch.tensor(class_weights_np, dtype=torch.float).to(device)
        
        print("Creating model...")
        model = XLSRWithHead(class_weights=class_weights)
        model.to(device)
        
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-4, weight_decay=0.05)
        
        print(f"Starting training ({num_epochs} epochs, patience={patience})")
        
        results = {
            'scenario': scenario['name'],
            'train_losses': [],
            'val_accuracies': [],
            'val_eers': [],
            'val_f1s': [],
            'val_losses': [],
            'metrics_per_epoch': [],
            'best_acc': 0,
            'best_eer': 1.0,
            'best_f1': 0,
            'best_epoch': 0,
            'best_val_loss': float('inf')
        }
        best_model_state = None
        wait = 0
        
        for epoch in range(num_epochs):
            print(f"\n{'='*50}")
            print(f"EPOCH {epoch+1}/{num_epochs}")
            print(f"{'='*50}")
            
            model.train()
            epoch_loss, num_batches = 0, 0
            batch_accs = []
            for batch_idx, (audios, labels) in enumerate(train_loader):
                batch = prepare_batch(audios.numpy(), labels.numpy())
                loss, logits = model(**batch)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.head.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()
                num_batches += 1
                preds = torch.argmax(logits, dim=-1)
                batch_accs.append((preds == batch["labels"]).float().mean().item())
                if batch_idx % 20 == 0:
                    print(f"  Batch {batch_idx:3d}: Loss={loss.item():.4f}, "
                          f"Acc={batch_accs[-1]:.2%}")
            
            avg_loss = epoch_loss / max(num_batches, 1)
            results['train_losses'].append(avg_loss)
            print(f"  Average Train Loss: {avg_loss:.4f}")
            print(f"  Average Train Acc: {np.mean(batch_accs)*100:.1f}%")
            
            cal_scores, cal_labels = collect_scores(model, cal_loader)
            threshold = youden_threshold(cal_labels, cal_scores)
            
            val_scores, val_labels = collect_scores(model, val_loader)
            val_preds = (val_scores >= threshold).astype(int)
            all_metrics = calculate_all_metrics(val_labels, val_preds, val_scores)
            all_metrics['threshold'] = threshold
            
            val_loss = 0
            model.eval()
            with torch.no_grad():
                for audios, labels in val_loader:
                    batch = prepare_batch(audios.numpy(), labels.numpy())
                    loss, _ = model(**batch)
                    val_loss += loss.item()
            val_loss /= len(val_loader)
            results['val_losses'].append(val_loss)
            
            results['metrics_per_epoch'].append(all_metrics)
            results['val_accuracies'].append(all_metrics['accuracy'])
            results['val_eers'].append(all_metrics['eer'])
            results['val_f1s'].append(all_metrics['f1'])
            
            print(f"  Threshold (calibration): {threshold:.4f}")
            print(f"  Accuracy (val): {all_metrics['accuracy']:.1f}%")
            print(f"  F1-Score:   {all_metrics['f1']:.3f}")
            print(f"  Precision:  {all_metrics['precision']:.3f}")
            print(f"  Recall:     {all_metrics['recall']:.3f}")
            print(f"  Specificity:{all_metrics['specificity']:.3f}")
            print(f"  AUC-ROC:    {all_metrics['auc_roc']:.3f}")
            print(f"  EER:        {all_metrics['eer']:.2f}%")
            print(f"  Val Loss:   {val_loss:.4f}")
            
            if all_metrics['f1'] > results['best_f1']:
                results['best_f1'] = all_metrics['f1']
                results['best_acc'] = all_metrics['accuracy']
                results['best_eer'] = all_metrics['eer']
                results['best_epoch'] = epoch + 1
                results['best_val_loss'] = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                wait = 0
                print(f"  NEW BEST F1: {all_metrics['f1']:.3f}")
            else:
                wait += 1
                print(f"  Waiting: {wait}/{patience} (best F1: {results['best_f1']:.3f})")
            
            if wait >= patience:
                print(f"\nEarly stopping on epoch {epoch+1}")
                break
        
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print(f"\nRestored best model from epoch {results['best_epoch']}")
            print(f"   Best F1: {results['best_f1']:.3f}, EER: {results['best_eer']:.2f}%")
        
        all_results[scenario['name']] = results
        
        safe_name = scenario['name'].replace(' ', '_').replace('+', 'plus')
        torch.save(model.state_dict(), f"model_aug_{safe_name}.pth")
        print(f"Model saved: model_aug_{safe_name}.pth")
        with open(f"results_aug_{safe_name}.json", 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=json_default)
    
    return all_results

def plot_augmentation_results(all_results):
    scenarios = ['Baseline', 'Aug Only', 'Noisy Only', 'Aug + Noisy']
    
    data = []
    for s in scenarios:
        if s in all_results and all_results[s]:
            data.append({
                'name': s,
                'accuracy': all_results[s]['best_acc'],
                'eer': all_results[s]['best_eer'],
                'f1': all_results[s].get('best_f1', 0),
                'epoch': all_results[s]['best_epoch']
            })
    
    if not data:
        print("No data for visualization")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    names = [d['name'] for d in data]
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728'][:len(data)]
    
    ax = axes[0, 0]
    accuracies = [d['accuracy'] for d in data]
    bars = ax.bar(names, accuracies, color=colors)
    ax.set_xlabel('Scenario')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy by Scenario')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    ax = axes[0, 1]
    eers = [d['eer'] for d in data]
    bars = ax.bar(names, eers, color=colors)
    ax.set_xlabel('Scenario')
    ax.set_ylabel('EER (%)')
    ax.set_title('EER by Scenario (LOWER IS BETTER)')
    ax.set_ylim(0, max(max(eers) * 1.2, 10))
    ax.grid(True, alpha=0.3)
    for bar, eer in zip(bars, eers):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{eer:.2f}%', ha='center', va='bottom', fontsize=10)
    
    ax = axes[1, 0]
    f1s = [d['f1'] for d in data]
    bars = ax.bar(names, f1s, color=colors)
    ax.set_xlabel('Scenario')
    ax.set_ylabel('F1-Score')
    ax.set_title('F1-Score by Scenario')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    for bar, f1 in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{f1:.3f}', ha='center', va='bottom', fontsize=10)
    
    ax = axes[1, 1]
    for d in data:
        hist = all_results[d['name']]['val_eers']
        ax.plot(range(1, len(hist) + 1), hist, marker='o', label=d['name'])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('EER (%)')
    ax.set_title('EER Dynamics by Epoch (LOWER IS BETTER)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('augmentation_results_summary.png', dpi=300)
    plt.show()
    print("Plot saved: augmentation_results_summary.png")
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()
    
    x = np.arange(len(data))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, [d['f1'] for d in data], width, 
                    label='F1-Score', color='blue', alpha=0.7)
    bars2 = ax2.bar(x + width/2, [d['eer'] for d in data], width,
                    label='EER (%)', color='red', alpha=0.7)
    
    ax1.set_xlabel('Scenario')
    ax1.set_ylabel('F1-Score', color='blue')
    ax2.set_ylabel('EER (%)', color='red')
    ax1.set_xticks(x)
    ax1.set_xticklabels([d['name'] for d in data])
    ax1.set_title('F1-Score vs EER Comparison')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    for i, (f1, eer) in enumerate(zip([d['f1'] for d in data], [d['eer'] for d in data])):
        ax1.text(i - width/2, f1 + 0.02, f'{f1:.3f}', ha='center', va='bottom', fontsize=9)
        ax2.text(i + width/2, eer + 0.5, f'{eer:.2f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('augmentation_f1_eer_comparison.png', dpi=300)
    plt.show()
    print("Plot saved: augmentation_f1_eer_comparison.png")

if __name__ == "__main__":
    print("="*60)
    print(" STAGE 2, TASK 2: AUGMENTATION IMPACT STUDY")
    print(" (fixed version v4 - final)")
    print("="*60)
    
    DATA_DIR = "/content/train"
    
    if not os.path.exists(DATA_DIR):
        print(f"Folder {DATA_DIR} not found")
        os.makedirs(DATA_DIR)
        print(f"Created folder {DATA_DIR}")
        print("Place files in subfolders real/ and fake/")
    else:
        print(f"Data found in: {DATA_DIR}")
        all_results = run_augmentation_experiments(
            data_dir=DATA_DIR, num_epochs=5, batch_size=8, patience=2
        )
        plot_augmentation_results(all_results)
        
        print("\n" + "="*70)
        print(" FINAL SUMMARY (main metric - EER)")
        print("="*70)
        print(f"{'Scenario':<15}{'Train-aug':<12}{'Val-aug':<10}"
              f"{'Best EER':>10}{'Best F1':>10}{'Best Acc':>10}{'Epoch':>8}")
        print("-"*70)
        cfg = {'Baseline': ('off', 'off'), 'Aug Only': ('on', 'off'),
               'Noisy Only': ('off', 'on'), 'Aug + Noisy': ('on', 'on')}
        for name in ['Baseline', 'Aug Only', 'Noisy Only', 'Aug + Noisy']:
            if name in all_results:
                r = all_results[name]
                ta, va = cfg[name]
                print(f"{name:<15}{ta:<12}{va:<10}"
                      f"{r['best_eer']:>9.2f}%{r['best_f1']:>9.3f}{r['best_acc']:>9.1f}%{r['best_epoch']:>8}")
        print("="*70)
        
        print("\nFAIR COMPARISONS (same validation conditions):")
        print("  Clean val:    Baseline   vs Aug Only")
        print("  Noisy val:    Noisy Only vs Aug + Noisy")
        print("\nCONCLUSIONS:")
        
        if 'Baseline' in all_results and 'Aug Only' in all_results:
            baseline_eer = all_results['Baseline']['best_eer']
            aug_eer = all_results['Aug Only']['best_eer']
            improvement = (baseline_eer - aug_eer) / baseline_eer * 100
            print(f"  On clean data: EER improved from {baseline_eer:.2f}% to {aug_eer:.2f}% "
                  f"(improvement: {improvement:.1f}%)")
        
        if 'Noisy Only' in all_results and 'Aug + Noisy' in all_results:
            noisy_eer = all_results['Noisy Only']['best_eer']
            aug_noisy_eer = all_results['Aug + Noisy']['best_eer']
            improvement = (noisy_eer - aug_noisy_eer) / noisy_eer * 100
            print(f"  On noisy data: EER improved from {noisy_eer:.2f}% to {aug_noisy_eer:.2f}% "
                  f"(improvement: {improvement:.1f}%)")
        
        print("\nResults saved: results_aug_*.json")
        print("Models saved:   model_aug_*.pth")
        print("Plots saved:    augmentation_results_summary.png, augmentation_f1_eer_comparison.png")