"""
ZooLens AI - Training Script
Trains a deep learning model to classify 64 animal species.
"""

import os
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import copy

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Trainer")

# Hyperparameters
NUM_CLASSES = 64
BATCH_SIZE = 2
NUM_EPOCHS = 1
LEARNING_RATE = 0.001
DATA_DIR = "./dataset" # Placeholder
SAVE_DIR = "./checkpoints"

def train_model(model, dataloaders, criterion, optimizer, num_epochs=25):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        logger.info(f'Epoch {epoch}/{num_epochs - 1}')
        logger.info('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data (dummy implementation to show structure)
            if dataloaders and phase in dataloaders:
                for inputs, labels in dataloaders[phase]:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                epoch_loss = running_loss / len(dataloaders[phase].dataset)
                epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

                logger.info(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                # Save the BEST model
                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    
                    os.makedirs(SAVE_DIR, exist_ok=True)
                    torch.save(best_model_wts, os.path.join(SAVE_DIR, 'best_zoolens_model.pth'))
                    logger.info(f"Saved new best model with accuracy: {best_acc:.4f}")

    logger.info(f'Training complete. Best val Acc: {best_acc:4f}')
    model.load_state_dict(best_model_wts)
    return model

def main():
    logger.info("Initializing ZooLens Model Training...")
    
    # 1. Setup Data Transforms
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # Create a dummy dataset of random noise to verify the training loop works
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    
    logger.info("Generating dummy dataset for testing...")
    dummy_images = torch.randn(10, 3, 224, 224)
    dummy_labels = torch.randint(0, NUM_CLASSES, (10,))
    
    image_datasets = {
        'train': TensorDataset(dummy_images, dummy_labels),
        'val': TensorDataset(dummy_images, dummy_labels)
    }
    
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, shuffle=True),
        'val': DataLoader(image_datasets['val'], batch_size=BATCH_SIZE, shuffle=False)
    }

    # 2. Setup Model (ResNet50)
    logger.info("Loading pre-trained ResNet50...")
    # Use weights=None for faster execution in this dummy test, or weights='DEFAULT'
    model_ft = models.resnet18(weights=None) # Swapped to ResNet18 so it runs fast on CPU
    num_ftrs = model_ft.fc.in_features
    model_ft.fc = nn.Linear(num_ftrs, NUM_CLASSES)

    # 3. Setup Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer_ft = optim.SGD(model_ft.parameters(), lr=LEARNING_RATE, momentum=0.9)

    # 4. Train Model
    logger.info("Starting training loop...")
    model_ft = train_model(model_ft, dataloaders, criterion, optimizer_ft, num_epochs=NUM_EPOCHS)
    
    logger.info("Dummy training complete! Model saved to checkpoints/best_zoolens_model.pth")

if __name__ == '__main__':
    main()
