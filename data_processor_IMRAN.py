# imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm
import gc

# -----------------------------
# Dataset Class
# -----------------------------
class FiberOpticMultiSampleDataset(Dataset):
    def __init__(self, data_folder, sequence_length=500, samples_per_file=100, max_rows=10000):
        self.data_folder = data_folder
        self.sequence_length = sequence_length
        self.samples_per_file = samples_per_file
        self.max_rows = max_rows
        self.samples = []
        self.labels = []
        self.load_data()

    def load_data(self):
        print("Loading Excel files with multiple samples per file...")
        excel_files = [f for f in os.listdir(self.data_folder) if f.endswith('.xlsx') and not f.startswith('~$')]
        print(f"Found {len(excel_files)} Excel files")

        for filename in excel_files:
            file_path = os.path.join(self.data_folder, filename)
            try:
                print(f"Processing {filename}...")
                df = pd.read_excel(file_path, engine='openpyxl', nrows=self.max_rows)
                total_rows = len(df)
                label = df['Label'].iloc[0]
                sensor_data = df[['S1', 'S2', 'S3']].values

                num_possible_samples = total_rows - self.sequence_length + 1
                num_samples_to_take = min(self.samples_per_file, num_possible_samples)

                if num_samples_to_take > 0:
                    step_size = max(1, num_possible_samples // num_samples_to_take)
                    for i in range(0, num_possible_samples, step_size):
                        if len(self.samples) >= (len(excel_files) * self.samples_per_file):
                            break
                        start_idx = i
                        end_idx = start_idx + self.sequence_length
                        if end_idx <= total_rows:
                            sample = sensor_data[start_idx:end_idx]
                            self.samples.append(sample)
                            self.labels.append(label)

                print(f"Created {num_samples_to_take} samples from this file")
                del df
                gc.collect()

            except Exception as e:
                print(f"Error processing {filename}: {e}")

        print(f"\nTotal samples created: {len(self.samples)}")
        if self.labels:
            label_counts = pd.Series(self.labels).value_counts().sort_index()
            print(f"Label distribution: {label_counts.to_dict()}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sensor_data = self.samples[idx]
        label = self.labels[idx]
        for i in range(sensor_data.shape[1]):
            sensor_data[:, i] = (sensor_data[:, i] - np.mean(sensor_data[:, i])) / (np.std(sensor_data[:, i]) + 1e-8)
        sensor_data = torch.FloatTensor(sensor_data).transpose(0, 1)
        label = torch.tensor(label, dtype=torch.long)
        return sensor_data, label


# -----------------------------
# Model
# -----------------------------
class SimpleMultiSensorCNN(nn.Module):
    def __init__(self, input_channels=3, sequence_length=500, num_classes=8, dropout_rate=0.5):
        super(SimpleMultiSensorCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout_rate),

            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout_rate),

            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Dropout(dropout_rate)
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# -----------------------------
# Training Function
# -----------------------------
def train_model_regularized(model, train_loader, val_loader, num_epochs=50, patience=15):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []
    best_val_acc, patience_counter = 0.0, 0

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"Using device: {device}")

    for epoch in range(num_epochs):
        model.train()
        running_loss, train_correct, train_total = 0.0, 0, 0

        train_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Train]')
        for signals, labels in train_bar:
            signals, labels = signals.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(signals)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        avg_train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * train_correct / train_total

        # Validation
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for signals, labels in val_loader:
                signals, labels = signals.to(device), labels.to(device)
                outputs = model(signals)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = 100 * correct / total

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_accuracy)
        train_accuracies.append(train_accuracy)

        scheduler.step(avg_val_loss)
        print(f'\nEpoch {epoch + 1:3d}: Train Loss={avg_train_loss:.4f}, Train Acc={train_accuracy:.2f}%, '
              f'Val Loss={avg_val_loss:.4f}, Val Acc={val_accuracy:.2f}%')

        if val_accuracy > best_val_acc:
            best_val_acc, patience_counter = val_accuracy, 0
            torch.save(model.state_dict(), 'best_regularized_cnn.pth')
            print(f"   ↳ Saved new best model (Val Acc={val_accuracy:.2f}%)")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping.")
            break

    return train_losses, val_losses, train_accuracies, val_accuracies


# -----------------------------
# Evaluation Function
# -----------------------------
def evaluate_model(model, test_loader):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    all_predictions, all_labels = [], []
    with torch.no_grad():
        for signals, labels in test_loader:
            signals, labels = signals.to(device), labels.to(device)
            outputs = model(signals)
            _, predicted = torch.max(outputs.data, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    if not all_labels:
        print("No test samples.")
        return 0, [], []

    acc = accuracy_score(all_labels, all_predictions)
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions, zero_division=0))

    cm = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    plt.show()

    return acc, all_predictions, all_labels
