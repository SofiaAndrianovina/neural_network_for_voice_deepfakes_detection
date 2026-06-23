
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
TEST_AUG_SEED = 30000
TARGET_LEN = 64000

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed()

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
    def __init__(self, dataset, prob=0.5, deterministic=False, base_seed=0):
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
    def __init__(self, input_dim=1024, num_classes=2, class_weights=None, unfreeze_layers=4):
        super().__init__()
        print(f"   Loading XLS-R backbone...")
        self.backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")

        for param in self.backbone.parameters():
            param.requires_grad = False

        print(f"   Unfreezing last {unfreeze_layers} encoder layers")
        for param in self.backbone.encoder.layers[-unfreeze_layers:].parameters():
            param.requires_grad = True

        self.head = AASISTLightHead(input_dim, num_classes)
        self.class_weights = class_weights

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"   Trainable parameters: {trainable:,} of {total:,} ({trainable/total*100:.2f}%)")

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

def compute_eer(labels, scores, n_thresholds=1000):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(labels) == 0 or len(np.unique(labels)) < 2 or len(np.unique(scores)) < 2:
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

def youden_threshold(labels, scores):
    if len(np.unique(labels)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    return float(thr[np.argmax(tpr - fpr)])

def json_default(obj):
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)

def train_final_model(data_dir="/content/train", num_epochs=5, batch_size=8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("="*60)
    print(" FINE-TUNING ON EXTENDED DATASET")
    print(" WITH TRAIN / VAL / TEST SPLIT")
    print("="*60)

    LR = 1e-5
    WEIGHT_DECAY = 0.05
    AUG_PROB_TRAIN = 0.3
    AUG_PROB_EVAL = 0.5
    UNFREEZE_LAYERS = 4

    print(f"Hyperparameters:")
    print(f"   Learning rate:     {LR:.0e}")
    print(f"   Weight decay:      {WEIGHT_DECAY}")
    print(f"   Aug (train):       {AUG_PROB_TRAIN}")
    print(f"   Aug (val/test):    {AUG_PROB_EVAL}")
    print(f"   Unfreezed layers:  {UNFREEZE_LAYERS}")

    print("\nLoading extended dataset...")
    base_dataset = AudioDatasetXLSR(data_dir=data_dir, seed=SEED)

    n = len(base_dataset)
    train_size = int(0.60 * n)
    val_size = int(0.20 * n)
    test_size = n - train_size - val_size

    train_subset, val_subset, test_subset = random_split(
        base_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(SEED)
    )
    print(f"   Train: {len(train_subset)} ({60:.0f}%)")
    print(f"   Val:   {len(val_subset)} ({20:.0f}%)")
    print(f"   Test:  {len(test_subset)} ({20:.0f}%)")

    train_labels = [base_dataset.data[idx][1] for idx in train_subset.indices]
    class_weights_np = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weights = torch.tensor(class_weights_np, dtype=torch.float).to(device)
    print(f"   Class weights: {class_weights_np}")

    train_data = AugmentedWrapper(train_subset, prob=AUG_PROB_TRAIN, deterministic=False)
    val_data = AugmentedWrapper(val_subset, prob=AUG_PROB_EVAL, deterministic=True, base_seed=VAL_AUG_SEED)
    test_data = AugmentedWrapper(test_subset, prob=AUG_PROB_EVAL, deterministic=True, base_seed=TEST_AUG_SEED)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    print("Creating model...")
    model = XLSRWithHead(class_weights=class_weights, unfreeze_layers=UNFREEZE_LAYERS)
    model.to(device)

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

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    print(f"Starting training ({num_epochs} epochs)")

    results = {
        'train_losses': [],
        'val_accuracies': [],
        'val_eers': [],
        'val_f1s': [],
        'metrics_per_epoch': [],
        'best_acc': 0,
        'best_eer': 1.0,
        'best_f1': 0,
        'best_epoch': 0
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1
            preds = torch.argmax(logits, dim=-1)
            batch_accs.append((preds == batch["labels"]).float().mean().item())
            if batch_idx % 20 == 0:
                print(f"  Batch {batch_idx:3d}: Loss={loss.item():.4f}, Acc={batch_accs[-1]:.2%}")

        avg_loss = epoch_loss / max(num_batches, 1)
        results['train_losses'].append(avg_loss)
        print(f"  Average Train Loss: {avg_loss:.4f}")
        print(f"  Average Train Acc: {np.mean(batch_accs)*100:.1f}%")

        val_scores, val_labels = collect_scores(model, val_loader)
        threshold = youden_threshold(val_labels, val_scores)

        val_preds = (val_scores >= threshold).astype(int)
        all_metrics = calculate_all_metrics(val_labels, val_preds, val_scores)

        results['metrics_per_epoch'].append(all_metrics)
        results['val_accuracies'].append(all_metrics['accuracy'])
        results['val_eers'].append(all_metrics['eer'])
        results['val_f1s'].append(all_metrics['f1'])

        print(f"  Threshold (calibration on val): {threshold:.4f}")
        print(f"  Accuracy (val): {all_metrics['accuracy']:.1f}%")
        print(f"  F1-Score:   {all_metrics['f1']:.3f}")
        print(f"  Precision:  {all_metrics['precision']:.3f}")
        print(f"  Recall:     {all_metrics['recall']:.3f}")
        print(f"  Specificity:{all_metrics['specificity']:.3f}")
        print(f"  AUC-ROC:    {all_metrics['auc_roc']:.3f}")
        print(f"  EER:        {all_metrics['eer']:.2f}%")

        if all_metrics['f1'] > results['best_f1']:
            results['best_f1'] = all_metrics['f1']
            results['best_acc'] = all_metrics['accuracy']
            results['best_eer'] = all_metrics['eer']
            results['best_epoch'] = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())
            wait = 0
            print(f"  NEW BEST F1: {all_metrics['f1']:.3f}")
        else:
            wait += 1
            print(f"  Waiting: {wait}/3 (best F1: {results['best_f1']:.3f})")

        if wait >= 3:
            print(f"\nEarly stopping on epoch {epoch+1}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\nRestored best model from epoch {results['best_epoch']}")
        print(f"   Best F1: {results['best_f1']:.3f}, EER: {results['best_eer']:.2f}%")

    print("\n" + "="*50)
    print(" FINAL EVALUATION ON TEST SET")
    print("="*50)

    test_scores, test_labels = collect_scores(model, test_loader)
    test_preds = (test_scores >= threshold).astype(int)
    test_metrics = calculate_all_metrics(test_labels, test_preds, test_scores)

    print(f"  Threshold (from validation): {threshold:.4f}")
    print(f"  Accuracy (test): {test_metrics['accuracy']:.1f}%")
    print(f"  F1-Score:   {test_metrics['f1']:.3f}")
    print(f"  Precision:  {test_metrics['precision']:.3f}")
    print(f"  Recall:     {test_metrics['recall']:.3f}")
    print(f"  Specificity:{test_metrics['specificity']:.3f}")
    print(f"  AUC-ROC:    {test_metrics['auc_roc']:.3f}")
    print(f"  EER:        {test_metrics['eer']:.2f}%")

    torch.save(model.state_dict(), "model_final_best.pth")
    print(f"Model saved: model_final_best.pth")

    final_results = {
        'best_val_metrics': {
            'accuracy': results['best_acc'],
            'eer': results['best_eer'],
            'f1': results['best_f1'],
            'epoch': results['best_epoch']
        },
        'test_metrics': test_metrics,
        'hyperparameters': {
            'lr': LR,
            'weight_decay': WEIGHT_DECAY,
            'aug_prob_train': AUG_PROB_TRAIN,
            'aug_prob_eval': AUG_PROB_EVAL,
            'unfreeze_layers': UNFREEZE_LAYERS,
            'train_size': len(train_subset),
            'val_size': len(val_subset),
            'test_size': len(test_subset)
        }
    }

    with open("results_final.json", 'w') as f:
        json.dump(final_results, f, indent=2, default=json_default)

    return results, test_metrics, model

if __name__ == "__main__":
    print("="*60)
    print(" STAGE 2, TASK 3: FINE-TUNING ON EXTENDED DATASET")
    print(" WITH TRAIN / VAL / TEST SPLIT")
    print("="*60)

    DATA_DIR = "/content/train"

    if not os.path.exists(DATA_DIR):
        print(f"Folder {DATA_DIR} not found")
        os.makedirs(DATA_DIR)
        print(f"Created folder {DATA_DIR}")
        print("Place files in subfolders real/ and fake/")
    else:
        print(f"Data found in: {DATA_DIR}")

        results, test_metrics, model = train_final_model(
            data_dir=DATA_DIR,
            num_epochs=8,
            batch_size=8
        )

        print("\n" + "="*60)
        print(" FINE-TUNING COMPLETED")
        print("="*60)
        print(f"Best EER (val): {results['best_eer']:.2f}%")
        print(f"Best F1 (val):  {results['best_f1']:.3f}")
        print(f"Best Acc (val): {results['best_acc']:.1f}%")
        print(f"Epoch (val):    {results['best_epoch']}")
        print("-"*60)
        print(f"FINAL TEST RESULTS:")
        print(f"   Accuracy: {test_metrics['accuracy']:.1f}%")
        print(f"   F1-Score: {test_metrics['f1']:.3f}")
        print(f"   EER:      {test_metrics['eer']:.2f}%")
        print("="*60)
        print("Results saved: results_final.json")
        print("Model saved:   model_final_best.pth")