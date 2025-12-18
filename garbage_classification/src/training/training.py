import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import (StepLR, ReduceLROnPlateau, 
                                      CosineAnnealingLR, CosineAnnealingWarmRestarts)
import os
import time
from datetime import datetime

class Trainer:
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Loss function
        self.criterion = self._get_loss_function()
        
        # Optimizer
        self.optimizer = self._get_optimizer()
        
        # Learning rate scheduler
        self.scheduler = self._get_scheduler()
        
        # Training history
        self.train_loss_history = []
        self.val_loss_history = []
        self.train_acc_history = []
        self.val_acc_history = []
        
        # Best validation accuracy for model checkpointing
        self.best_val_acc = 0.0
        
        # Training start time
        self.start_time = datetime.now()
    
    def _get_loss_function(self):
        """Get the loss function based on configuration"""
        loss_fn = self.config.get('loss_function', 'cross_entropy')
        
        if loss_fn == 'cross_entropy':
            return nn.CrossEntropyLoss()
        elif loss_fn == 'weighted_cross_entropy':
            # Implement weighted cross entropy if class weights are provided
            class_weights = self.config.get('class_weights', None)
            if class_weights:
                class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
                return nn.CrossEntropyLoss(weight=class_weights)
            else:
                return nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported loss function: {loss_fn}")
    
    def _get_optimizer(self):
        """Get the optimizer based on configuration"""
        optimizer_name = self.config.get('optimizer', 'adam')
        learning_rate = self.config.get('learning_rate', 0.001)
        weight_decay = self.config.get('weight_decay', 0.0)
        
        if optimizer_name == 'sgd':
            momentum = self.config.get('momentum', 0.9)
            return optim.SGD(
                self.model.parameters(),
                lr=learning_rate,
                momentum=momentum,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'rmsprop':
            return optim.RMSprop(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    
    def _get_scheduler(self):
        """Get the learning rate scheduler based on configuration"""
        scheduler_name = self.config.get('scheduler', 'step')
        
        if scheduler_name == 'step':
            step_size = self.config.get('step_size', 30)
            gamma = self.config.get('gamma', 0.1)
            return StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_name == 'plateau':
            patience = self.config.get('patience', 10)
            factor = self.config.get('factor', 0.1)
            return ReduceLROnPlateau(self.optimizer, mode='max', patience=patience, factor=factor)
        elif scheduler_name == 'cosine':
            T_max = self.config.get('T_max', 100)
            return CosineAnnealingLR(self.optimizer, T_max=T_max)
        elif scheduler_name == 'cosine_warm_restarts':
            T_0 = self.config.get('T_0', 10)
            T_mult = self.config.get('T_mult', 2)
            return CosineAnnealingWarmRestarts(self.optimizer, T_0=T_0, T_mult=T_mult)
        elif scheduler_name == 'none':
            return None
        else:
            raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update running loss
            running_loss += loss.item() * images.size(0)
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self):
        """Validate for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Update running loss
                running_loss += loss.item() * images.size(0)
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs):
        """Train the model for the specified number of epochs"""
        print(f"Starting training on {self.device}...")
        print(f"Training start time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        for epoch in range(num_epochs):
            # Train for one epoch
            train_loss, train_acc = self.train_epoch()
            
            # Validate for one epoch
            val_loss, val_acc = self.validate_epoch()
            
            # Update learning rate scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()
            
            # Update training history
            self.train_loss_history.append(train_loss)
            self.val_loss_history.append(val_loss)
            self.train_acc_history.append(train_acc)
            self.val_acc_history.append(val_acc)
            
            # Print epoch results
            current_lr = self.optimizer.param_groups[0]['lr']
            epoch_time = datetime.now() - self.start_time
            
            print(f"Epoch [{epoch+1}/{num_epochs}], "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                  f"LR: {current_lr:.6f}, "
                  f"Time: {epoch_time}")
            
            # Save best model checkpoint
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self._save_checkpoint(epoch+1, val_acc)
        
        # Print training summary
        print(f"\nTraining completed!")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
        print(f"Total training time: {datetime.now() - self.start_time}")
        
        # Return training history
        return {
            'train_loss': self.train_loss_history,
            'val_loss': self.val_loss_history,
            'train_acc': self.train_acc_history,
            'val_acc': self.val_acc_history
        }
    
    def _save_checkpoint(self, epoch, val_acc):
        """Save model checkpoint"""
        checkpoint_dir = self.config.get('checkpoint_dir', './models')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Get model name from config
        model_name = self.config.get('model_name', 'garbage_classifier')
        
        # Create checkpoint filename
        checkpoint_filename = f"{model_name}_epoch_{epoch}_acc_{val_acc:.4f}.pth"
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_filename)
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'val_acc': val_acc,
            'train_loss_history': self.train_loss_history,
            'val_loss_history': self.val_loss_history,
            'train_acc_history': self.train_acc_history,
            'val_acc_history': self.val_acc_history,
            'config': self.config
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
        
        # Also save the best model as 'best_model.pth'
        best_model_path = os.path.join(checkpoint_dir, f"{model_name}_best.pth")
        torch.save(checkpoint, best_model_path)
