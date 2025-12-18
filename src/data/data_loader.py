import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np

class GarbageDataset(Dataset):
    def __init__(self, data_dir, transform=None, train=True, split_ratio=0.8):
        self.data_dir = data_dir
        self.transform = transform
        self.train = train
        self.split_ratio = split_ratio
        self.classes = sorted(os.listdir(data_dir))
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        self.samples = []
        self._load_samples()
    
    def _load_samples(self):
        for cls_name in self.classes:
            cls_dir = os.path.join(self.data_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            
            img_files = [f for f in os.listdir(cls_dir) if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            img_files.sort()
            
            split_idx = int(len(img_files) * self.split_ratio)
            if self.train:
                selected_files = img_files[:split_idx]
            else:
                selected_files = img_files[split_idx:]
            
            for img_file in selected_files:
                img_path = os.path.join(cls_dir, img_file)
                self.samples.append((img_path, self.class_to_idx[cls_name]))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image and label if there's an error
            dummy_image = torch.zeros(3, 224, 224)
            return dummy_image, label

def get_data_transforms(img_size=224, train=True):
    """Get data transforms for training or validation"""
    if train:
        transform = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    return transform

def get_data_loaders(data_dir, img_size=224, batch_size=32, num_workers=4, split_ratio=0.8):
    """Get training and validation data loaders"""
    train_transform = get_data_transforms(img_size, train=True)
    val_transform = get_data_transforms(img_size, train=False)
    
    train_dataset = GarbageDataset(data_dir, transform=train_transform, train=True, split_ratio=split_ratio)
    val_dataset = GarbageDataset(data_dir, transform=val_transform, train=False, split_ratio=split_ratio)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, train_dataset.classes

def get_class_distribution(dataset):
    """Get class distribution of the dataset"""
    class_counts = {}
    for _, label in dataset.samples:
        if label not in class_counts:
            class_counts[label] = 0
        class_counts[label] += 1
    return class_counts
