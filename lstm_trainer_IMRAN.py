# Imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm
import gc

# -----------------------------
# Dataset
# -----------------------------
class FiberOpticMultiSampleDataset(torch.utils.data.Dataset):
    def __init__(self, data_folder, sequence_length=500, samples_per_file=100, max_rows=10000):
        self.data_folder = data_folder
        self.sequence_length = sequence_length
        self.samples_per_file = samples_per_file
        self.max_rows = max_rows
        self.samples, self.labels = [], []
        self.load_data()

    def load_data(self):
        excel_files = [f for f in os.listdir(self.data_folder) if f.endswith('.xlsx') and not f.startswith('~$')]
        for filename in excel_files:
            file_path = os.path.join(self.data_folder, filename)
            try:
                df = pd.read_excel(file_path, engine='openpyxl', nrows=self.max_rows)
                total_rows = len(df)
                label = df['Label'].iloc[0]
                sensor_data = df[['S1', 'S2', 'S3']].values
                num_possible_samples = total_rows - self.sequence_length + 1
                num_samples_to_take = min(self.samples_per_file, num_possible_samples)
                if num_samples_to_take > 0:
                    step_size = max(1, num_possible_samples // num_samples_to_take)
                    for i in range(0, num_possible_samples, step_size):
                        start_idx = i
                        end_idx = start_idx + self.sequence_length
                        if end_idx <= total_rows:
                            self.samples.append(sensor_data[start_idx:end_idx])
                            self.labels.append(label)
                del df
                gc.collect()
            except Exception as e:
                print(f"Error processing {filename}: {e}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sensor_data = self.samples[idx]
        label = self.labels[idx]
        # Normalize channels
        for i in range(sensor_data.shape[1]):
            sensor_data[:, i] = (sensor_data[:, i] - np.mean(sensor_data[:, i])) / (np.std(sensor_data[:, i]) + 1e-8)
        sensor_data = torch.FloatTensor(sensor_data).transpose(0, 1)  # (channels, seq_len)
        label = torch.tensor(label, dtype=torch.long)
        return sensor_data, label

# -----------------------------
# LSTM Model
# -----------------------------
class SimpleMultiSensorLSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=512, num_layers=3, num_classes=8, dropout=0.3):
        super(SimpleMultiSensorLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: (batch, channels, seq_len) -> LSTM wants (batch, seq_len, features)
        x = x.transpose(1, 2)
        out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]  # use last layer's hidden state
        out = self.classifier(last_hidden)
        return out

# -----------------------------
# Training Function
# -----------------------------
def train_model_lstm(model, train_loader, val_loader, num_epochs=50, patience=15):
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
        for signals, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
            signals, labels = signals.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(signals)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)

        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1:3d}: Train Loss={avg_train_loss:.4f}, Train Acc={train_accuracy:.2f}%, "
              f"Val Loss={avg_val_loss:.4f}, Val Acc={val_accuracy:.2f}%")

        if val_accuracy > best_val_acc:
            best_val_acc, patience_counter = val_accuracy, 0
            torch.save(model.state_dict(), "best_lstm_model.pth")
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

    all_preds, all_labels = [], []
    with torch.no_grad():
        for signals, labels in test_loader:
            signals, labels = signals.to(device), labels.to(device)
            outputs = model(signals)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, zero_division=0))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig("lstm_confusion_matrix.png")
    plt.show()

    return acc

# -----------------------------
# Main
# -----------------------------
def main():
    DATA_FOLDER = "/content/data/data"  # set your dataset folder in Colab
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    SEQUENCE_LENGTH = 500
    SAMPLES_PER_FILE = 200
    MAX_ROWS = 10000

    print("Loading dataset...")
    dataset = FiberOpticMultiSampleDataset(DATA_FOLDER, SEQUENCE_LENGTH, SAMPLES_PER_FILE, MAX_ROWS)

    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(np.unique(dataset.labels))
    model = SimpleMultiSensorLSTM(input_size=3, hidden_size=128, num_layers=2,
                                  num_classes=num_classes, dropout=0.5)

    print(f"Training LSTM model with {sum(p.numel() for p in model.parameters()):,} parameters")
    train_losses, val_losses, train_acc, val_acc = train_model_lstm(model, train_loader, val_loader, NUM_EPOCHS)

    # Plot curves
    plt.figure(figsize=(15,5))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend(), plt.title("Losses per Epoch")
    
    plt.subplot(1,2,2)
    plt.plot(train_acc, label="Train Acc")
    plt.plot(val_acc, label="Val Acc")
    plt.legend(), plt.title("Accuracies per Epoch")
    
    plt.savefig("lstm_training_curves.png")
    plt.show()

    # Load best model for test evaluation
    model.load_state_dict(torch.load("best_lstm_model.pth"))
    print("\nEvaluating on test set...")
    evaluate_model(model, test_loader)

if __name__ == "__main__":
    main()
