import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
from PIL import Image
import torch
import os

def plot_training_curves(history, save_path=None, figsize=(12, 5)):
    """
    Plot training and validation loss and accuracy curves.
    
    Args:
        history (dict): Dictionary containing training history with keys:
            - 'train_loss': List of training losses
            - 'val_loss': List of validation losses
            - 'train_acc': List of training accuracies
            - 'val_acc': List of validation accuracies
        save_path (str, optional): Path to save the figure. Defaults to None.
        figsize (tuple, optional): Figure size. Defaults to (12, 5).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Plot loss curves
    epochs = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # Plot accuracy curves
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy')
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    plt.close()

def plot_confusion_matrix(y_true, y_pred, classes, save_path=None, figsize=(10, 8), 
                          cmap='Blues', normalize=False):
    """
    Plot confusion matrix.
    
    Args:
        y_true (list): True labels.
        y_pred (list): Predicted labels.
        classes (list): List of class names.
        save_path (str, optional): Path to save the figure. Defaults to None.
        figsize (tuple, optional): Figure size. Defaults to (10, 8).
        cmap (str, optional): Colormap. Defaults to 'Blues'.
        normalize (bool, optional): Whether to normalize the confusion matrix. Defaults to False.
    """
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize if specified
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=figsize)
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', 
                cmap=cmap, xticklabels=classes, yticklabels=classes,
                square=True, linewidths=0.5, linecolor='white',
                cbar_kws={'shrink': 0.8})
    
    # Set labels and title
    plt.xlabel('Predicted Class', fontsize=12, fontweight='bold')
    plt.ylabel('True Class', fontsize=12, fontweight='bold')
    plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''), 
              fontsize=14, fontweight='bold')
    
    # Rotate x-axis labels for better visibility
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.close()

def plot_metrics_comparison(metrics_list, model_names, metric_name='accuracy', 
                             save_path=None, figsize=(10, 6)):
    """
    Plot comparison of metrics across different models.
    
    Args:
        metrics_list (list): List of metrics dictionaries for each model.
        model_names (list): List of model names.
        metric_name (str, optional): Metric to compare. Defaults to 'accuracy'.
        save_path (str, optional): Path to save the figure. Defaults to None.
        figsize (tuple, optional): Figure size. Defaults to (10, 6).
    """
    plt.figure(figsize=figsize)
    
    if metric_name == 'accuracy':
        # Plot accuracy comparison
        accuracies = [metrics['metrics']['accuracy'] for metrics in metrics_list]
        plt.bar(model_names, accuracies, color=['blue', 'green', 'red', 'purple', 'orange'][:len(model_names)])
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        
        # Add accuracy values on top of bars
        for i, acc in enumerate(accuracies):
            plt.text(i, acc + 0.01, f'{acc:.4f}', ha='center', fontweight='bold')
    
    elif metric_name == 'f1_score':
        # Plot F1 score comparison (macro, weighted, and micro)
        macro_f1 = [metrics['metrics']['f1_score']['macro'] for metrics in metrics_list]
        weighted_f1 = [metrics['metrics']['f1_score']['weighted'] for metrics in metrics_list]
        micro_f1 = [metrics['metrics']['f1_score']['micro'] for metrics in metrics_list]
        
        x = np.arange(len(model_names))
        width = 0.25
        
        plt.bar(x - width, macro_f1, width, label='Macro F1')
        plt.bar(x, weighted_f1, width, label='Weighted F1')
        plt.bar(x + width, micro_f1, width, label='Micro F1')
        
        plt.ylabel('F1 Score', fontsize=12)
        plt.title('Model F1 Score Comparison', fontsize=14, fontweight='bold')
        plt.xticks(x, model_names)
        plt.legend()
    
    plt.grid(True, linestyle='--', alpha=0.7, axis='y')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics comparison plot saved to {save_path}")
    
    plt.close()

def visualize_sample_predictions(dataset, results, indices, classes, save_path=None, 
                                  figsize=(15, 10), ncols=5):
    """
    Visualize sample predictions with their true and predicted labels.
    
    Args:
        dataset (Dataset): The dataset object.
        results (dict): Evaluation results containing labels, predictions, and probabilities.
        indices (list): List of indices to visualize.
        classes (list): List of class names.
        save_path (str, optional): Path to save the figure. Defaults to None.
        figsize (tuple, optional): Figure size. Defaults to (15, 10).
        ncols (int, optional): Number of columns in the figure. Defaults to 5.
    """
    nrows = (len(indices) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten() if nrows > 1 else [axes]
    
    for i, idx in enumerate(indices):
        # Get sample from dataset
        image, true_label = dataset[idx]
        
        # Get prediction and probability
        pred_label = results['predictions'][idx]
        prob = results['probabilities'][idx][pred_label]
        
        # Convert image tensor to PIL image for display
        if isinstance(image, torch.Tensor):
            # Unnormalize the image if it was normalized
            image = image.permute(1, 2, 0).numpy()
            image = (image * 0.229 + 0.485) * 255  # Assuming ImageNet normalization
            image = image.astype(np.uint8)
            image = Image.fromarray(image)
        
        # Display image
        axes[i].imshow(image)
        
        # Set title with true and predicted labels
        color = 'green' if true_label == pred_label else 'red'
        title = f"True: {classes[true_label]}\nPred: {classes[pred_label]}\nProb: {prob:.2f}"
        axes[i].set_title(title, color=color, fontsize=10, fontweight='bold')
        
        # Remove axes ticks
        axes[i].set_xticks([])
        axes[i].set_yticks([])
    
    # Remove any unused subplots
    for i in range(len(indices), len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sample predictions saved to {save_path}")
    
    plt.close()

def plot_class_distribution(dataset, classes, save_path=None, figsize=(12, 6)):
    """
    Plot class distribution of the dataset.
    
    Args:
        dataset (Dataset): The dataset object.
        classes (list): List of class names.
        save_path (str, optional): Path to save the figure. Defaults to None.
        figsize (tuple, optional): Figure size. Defaults to (12, 6).
    """
    # Get class counts
    class_counts = np.zeros(len(classes))
    for _, label in dataset.samples:
        class_counts[label] += 1
    
    plt.figure(figsize=figsize)
    
    # Create bar plot
    bars = plt.bar(classes, class_counts, color=plt.cm.Set3(np.arange(len(classes))))
    plt.title('Class Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Classes', fontsize=12, fontweight='bold')
    plt.ylabel('Number of Samples', fontsize=12, fontweight='bold')
    
    # Rotate x-axis labels for better visibility
    plt.xticks(rotation=45, ha='right', fontsize=10)
    
    # Add count values on top of bars
    for bar, count in zip(bars, class_counts):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 5, 
                 f'{int(count)}', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(True, linestyle='--', alpha=0.7, axis='y')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution plot saved to {save_path}")
    
    plt.close()

def plot_learning_rate_schedule(optimizer, scheduler, num_epochs, save_path=None, figsize=(10, 6)):
    """
    Plot learning rate schedule.
    
    Args:
        optimizer (torch.optim.Optimizer): The optimizer object.
        scheduler (torch.optim.lr_scheduler._LRScheduler): The scheduler object.
        num_epochs (int): Number of epochs.
        save_path (str, optional): Path to save the figure. Defaults to None.
        figsize (tuple, optional): Figure size. Defaults to (10, 6).
    """
    lrs = []
    for epoch in range(num_epochs):
        lr = optimizer.param_groups[0]['lr']
        lrs.append(lr)
        
        # Step the scheduler
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            # For ReduceLROnPlateau, we need validation loss which we don't have here
            # So we'll just plot a constant LR for this scheduler type
            lrs = [lr] * num_epochs
            break
        else:
            scheduler.step()
    
    plt.figure(figsize=figsize)
    plt.plot(range(1, num_epochs + 1), lrs, 'b-', linewidth=2)
    plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12, fontweight='bold')
    plt.ylabel('Learning Rate', fontsize=12, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Learning rate schedule plot saved to {save_path}")
    
    plt.close()
