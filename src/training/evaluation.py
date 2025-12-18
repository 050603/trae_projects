import torch
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

class Evaluator:
    def __init__(self, model, test_loader, classes, device=None):
        self.model = model
        self.test_loader = test_loader
        self.classes = classes
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def evaluate(self):
        """Evaluate the model on the test set"""
        all_labels = []
        all_predictions = []
        all_probabilities = []
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
                
                # Collect labels, predictions, and probabilities
                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate evaluation metrics
        metrics = self._calculate_metrics(all_labels, all_predictions)
        
        # Generate confusion matrix
        conf_matrix = confusion_matrix(all_labels, all_predictions)
        
        # Generate classification report
        class_report = classification_report(all_labels, all_predictions, target_names=self.classes, digits=4)
        
        return {
            'labels': all_labels,
            'predictions': all_predictions,
            'probabilities': all_probabilities,
            'metrics': metrics,
            'confusion_matrix': conf_matrix,
            'classification_report': class_report
        }
    
    def _calculate_metrics(self, y_true, y_pred):
        """Calculate various evaluation metrics"""
        # Macro average (unweighted mean of per-class metrics)
        precision_macro = precision_score(y_true, y_pred, average='macro')
        recall_macro = recall_score(y_true, y_pred, average='macro')
        f1_macro = f1_score(y_true, y_pred, average='macro')
        
        # Weighted average (weighted by support)
        precision_weighted = precision_score(y_true, y_pred, average='weighted')
        recall_weighted = recall_score(y_true, y_pred, average='weighted')
        f1_weighted = f1_score(y_true, y_pred, average='weighted')
        
        # Micro average (globally computed across all samples)
        precision_micro = precision_score(y_true, y_pred, average='micro')
        recall_micro = recall_score(y_true, y_pred, average='micro')
        f1_micro = f1_score(y_true, y_pred, average='micro')
        
        # Accuracy
        accuracy = accuracy_score(y_true, y_pred)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None)
        recall_per_class = recall_score(y_true, y_pred, average=None)
        f1_per_class = f1_score(y_true, y_pred, average=None)
        
        return {
            'accuracy': accuracy,
            'precision': {
                'macro': precision_macro,
                'weighted': precision_weighted,
                'micro': precision_micro,
                'per_class': precision_per_class.tolist()
            },
            'recall': {
                'macro': recall_macro,
                'weighted': recall_weighted,
                'micro': recall_micro,
                'per_class': recall_per_class.tolist()
            },
            'f1_score': {
                'macro': f1_macro,
                'weighted': f1_weighted,
                'micro': f1_micro,
                'per_class': f1_per_class.tolist()
            }
        }
    
    def print_evaluation_results(self, results):
        """Print the evaluation results"""
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        
        # Print overall accuracy
        print(f"\nOverall Accuracy: {results['metrics']['accuracy']:.4f}")
        
        # Print macro metrics
        print("\nMacro Averages:")
        print(f"  Precision: {results['metrics']['precision']['macro']:.4f}")
        print(f"  Recall:    {results['metrics']['recall']['macro']:.4f}")
        print(f"  F1 Score:  {results['metrics']['f1_score']['macro']:.4f}")
        
        # Print weighted metrics
        print("\nWeighted Averages:")
        print(f"  Precision: {results['metrics']['precision']['weighted']:.4f}")
        print(f"  Recall:    {results['metrics']['recall']['weighted']:.4f}")
        print(f"  F1 Score:  {results['metrics']['f1_score']['weighted']:.4f}")
        
        # Print per-class metrics
        print("\nPer-Class Metrics:")
        for i, class_name in enumerate(self.classes):
            print(f"\n{class_name}:")
            print(f"  Precision: {results['metrics']['precision']['per_class'][i]:.4f}")
            print(f"  Recall:    {results['metrics']['recall']['per_class'][i]:.4f}")
            print(f"  F1 Score:  {results['metrics']['f1_score']['per_class'][i]:.4f}")
        
        # Print classification report
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(results['classification_report'])
        
        # Print confusion matrix
        print("\n" + "="*60)
        print("CONFUSION MATRIX")
        print("="*60)
        self._print_confusion_matrix(results['confusion_matrix'])
    
    def _print_confusion_matrix(self, conf_matrix):
        """Print confusion matrix in a readable format"""
        # Print class labels
        print("\nClass Labels:")
        for i, class_name in enumerate(self.classes):
            print(f"  {i}: {class_name}")
        
        # Print confusion matrix
        print("\nConfusion Matrix:")
        print("    " + "  ".join([str(i) for i in range(len(self.classes))]))
        print("  " + "-" * (len(self.classes) * 4))
        
        for i in range(len(self.classes)):
            row = f"{i} | "
            for j in range(len(self.classes)):
                row += f"{conf_matrix[i][j]:4d} "
            print(row)
    
    def get_misclassified_samples(self, results, k=10):
        """Get indices of misclassified samples"""
        misclassified_indices = []
        for i, (true_label, pred_label) in enumerate(zip(results['labels'], results['predictions'])):
            if true_label != pred_label:
                misclassified_indices.append(i)
        
        # Return the first k misclassified indices
        return misclassified_indices[:k]
    
    def get_class_wise_samples(self, results, class_idx, k=5):
        """Get indices of samples belonging to a specific class"""
        class_samples_indices = []
        for i, label in enumerate(results['labels']):
            if label == class_idx:
                class_samples_indices.append(i)
        
        # Return the first k indices
        return class_samples_indices[:k]

# Helper function to load a model from checkpoint
def load_model_from_checkpoint(checkpoint_path, model_name, num_classes, device=None):
    """Load a model from a checkpoint"""
    from src.models.model import get_model
    
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize the model
    model = get_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load model state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Set model to evaluation mode
    model.eval()
    
    return model
