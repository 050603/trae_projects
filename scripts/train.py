import os
import sys
import yaml
import argparse
import torch

# Add the project root directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_loader import get_data_loaders
from src.models.model import get_model
from src.training.training import Trainer

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train a garbage classification model")
    parser.add_argument('--config', type=str, default='./configs/default.yaml',
                        help='Path to the configuration file')
    return parser.parse_args()

def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    """Main training function"""
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create necessary directories
    os.makedirs(config['checkpoint']['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['logging']['log_dir'], exist_ok=True)
    
    # Print configuration
    print("Training Configuration:")
    for section, params in config.items():
        print(f"\n{section.capitalize()}:")
        for key, value in params.items():
            print(f"  {key}: {value}")
    
    # Get data loaders
    print("\nLoading data...")
    train_loader, val_loader, classes = get_data_loaders(
        data_dir=config['data']['data_dir'],
        img_size=config['data']['img_size'],
        batch_size=config['data']['batch_size'],
        num_workers=config['data']['num_workers'],
        split_ratio=config['data']['split_ratio']
    )
    
    print(f"\nDataset loaded successfully!")
    print(f"Number of classes: {len(classes)}")
    print(f"Classes: {classes}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Update number of classes in config if not specified
    if config['model']['num_classes'] != len(classes):
        print(f"Updating number of classes from {config['model']['num_classes']} to {len(classes)}")
        config['model']['num_classes'] = len(classes)
    
    # Get the model
    print("\nInitializing model...")
    model = get_model(
        model_name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained'],
        freeze_backbone=config['model']['freeze_backbone']
    )
    
    print(f"Model {config['model']['name']} initialized successfully!")
    
    # Prepare trainer configuration
    trainer_config = {
        'model_name': config['model']['name'],
        'loss_function': config['training']['loss_function'],
        'optimizer': config['training']['optimizer'],
        'learning_rate': config['training']['learning_rate'],
        'weight_decay': config['training']['weight_decay'],
        'momentum': config['training']['momentum'],
        'scheduler': config['training']['scheduler'],
        'step_size': config['training']['step_size'],
        'gamma': config['training']['gamma'],
        'patience': config['training']['patience'],
        'factor': config['training']['factor'],
        'T_max': config['training']['T_max'],
        'T_0': config['training']['T_0'],
        'T_mult': config['training']['T_mult'],
        'class_weights': config['data']['class_weights'],
        'checkpoint_dir': config['checkpoint']['checkpoint_dir'],
        'gradient_accumulation_steps': config['training'].get('gradient_accumulation_steps', 1),
        'early_stopping': config['training'].get('early_stopping', False),
        'early_stopping_patience': config['training'].get('early_stopping_patience', 10),
        'gradient_clipping': config['training'].get('gradient_clipping', 0.0),
        'label_smoothing': config['training'].get('label_smoothing', 0.0),
        'mixup_alpha': config['data'].get('mixup_alpha', 0.0),
        'cutmix_alpha': config['data'].get('cutmix_alpha', 0.0),
        'use_mixup': config['data'].get('use_mixup', False),
        'use_cutmix': config['data'].get('use_cutmix', False)
    }
    
    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=trainer_config
    )
    
    # Start training
    print("\nStarting training...")
    trainer.train(config['training']['num_epochs'])
    
    print("\nTraining completed successfully!")

if __name__ == "__main__":
    main()
