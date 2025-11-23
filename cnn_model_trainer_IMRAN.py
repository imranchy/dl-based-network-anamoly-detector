# train_fiber_optic.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split

from data_processor import (
    FiberOpticMultiSampleDataset,
    SimpleMultiSensorCNN,
    train_model_regularized,
    evaluate_model
)

def main():
    DATA_FOLDER = "/content/data/data"
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    SEQUENCE_LENGTH = 500
    SAMPLES_PER_FILE = 200
    MAX_ROWS = 10000

    print("Loading dataset...")
    dataset = FiberOpticMultiSampleDataset(DATA_FOLDER, SEQUENCE_LENGTH, SAMPLES_PER_FILE, MAX_ROWS)

    if len(dataset) == 0:
        print("No data loaded!")
        return

    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(np.unique(dataset.labels))
    model = SimpleMultiSensorCNN(3, SEQUENCE_LENGTH, num_classes, dropout_rate=0.5)

    print(f"Training model with {sum(p.numel() for p in model.parameters()):,} parameters")
    train_losses, val_losses, train_accuracies, val_accuracies = train_model_regularized(model, train_loader, val_loader, NUM_EPOCHS)
    
    # Loss Curves
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend(), plt.title('Models Loss values per Epoch')
    
    # Accuracy curves
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train Accuracy')
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.legend(), plt.title('Model Accuracies per Epoch')
    
    # Saving the plots
    plt.savefig("training_curves.png")
    plt.show()

    print("\nEvaluating best model...")
    model.load_state_dict(torch.load('best_regularized_cnn.pth'))
    evaluate_model(model, test_loader)


if __name__ == "__main__":
    main()

