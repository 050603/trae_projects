import torch
from PIL import Image
import os
from torchvision import transforms

class GarbageClassifier:
    def __init__(self, checkpoint_path, model_name, num_classes, classes, device=None):
        """
        Initialize the garbage classifier.
        
        Args:
            checkpoint_path (str): Path to the model checkpoint.
            model_name (str): Name of the model architecture.
            num_classes (int): Number of classes.
            classes (list): List of class names.
            device (torch.device, optional): Device to run inference on. Defaults to None.
        """
        self.checkpoint_path = checkpoint_path
        self.model_name = model_name
        self.num_classes = num_classes
        self.classes = classes
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load the model
        self.model = self._load_model()
        
        # Define the image transformation pipeline
        self.transform = self._get_transform()
    
    def _load_model(self):
        """
        Load the model from checkpoint.
        """
        from src.models.model import get_model
        
        # Initialize the model
        model = get_model(
            model_name=self.model_name,
            num_classes=self.num_classes,
            pretrained=False
        )
        
        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        
        # Load model state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Set model to evaluation mode
        model.eval()
        
        # Move model to device
        model.to(self.device)
        
        return model
    
    def _get_transform(self, img_size=224):
        """
        Get the image transformation pipeline for inference.
        
        Args:
            img_size (int, optional): Input image size. Defaults to 224.
        """
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def predict(self, image_path):
        """
        Make a prediction on a single image.
        
        Args:
            image_path (str): Path to the image.
        
        Returns:
            dict: Dictionary containing the prediction results.
        """
        # Load and preprocess the image
        image = self._load_and_preprocess_image(image_path)
        
        # Make prediction
        with torch.no_grad():
            # Add batch dimension
            image = image.unsqueeze(0).to(self.device)
            
            # Forward pass
            outputs = self.model(image)
            
            # Calculate probabilities and get predicted class
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted_idx = torch.max(outputs.data, 1)
            
            # Get the top 3 predictions
            top_probs, top_indices = torch.topk(probabilities, k=3, dim=1)
        
        # Prepare result
        result = {
            'predicted_class': self.classes[predicted_idx.item()],
            'predicted_class_idx': predicted_idx.item(),
            'probability': probabilities[0][predicted_idx.item()].item(),
            'top_3_predictions': [
                {
                    'class': self.classes[idx.item()],
                    'class_idx': idx.item(),
                    'probability': prob.item()
                }
                for prob, idx in zip(top_probs[0], top_indices[0])
            ],
            'all_probabilities': {
                self.classes[i]: prob.item()
                for i, prob in enumerate(probabilities[0])
            }
        }
        
        return result
    
    def _load_and_preprocess_image(self, image_path):
        """
        Load and preprocess an image.
        
        Args:
            image_path (str): Path to the image.
        
        Returns:
            torch.Tensor: Preprocessed image tensor.
        """
        # Check if image exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Apply transformation
        image = self.transform(image)
        
        return image
    
    def predict_batch(self, image_paths):
        """
        Make predictions on a batch of images.
        
        Args:
            image_paths (list): List of image paths.
        
        Returns:
            list: List of prediction results for each image.
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def visualize_prediction(self, image_path, save_path=None):
        """
        Visualize the prediction on an image.
        
        Args:
            image_path (str): Path to the image.
            save_path (str, optional): Path to save the visualization. Defaults to None.
        
        Returns:
            PIL.Image: Visualized image.
        """
        import matplotlib.pyplot as plt
        
        # Load the original image
        original_image = Image.open(image_path).convert('RGB')
        
        # Get prediction
        result = self.predict(image_path)
        
        # Create figure
        plt.figure(figsize=(10, 5))
        
        # Plot original image
        plt.subplot(1, 2, 1)
        plt.imshow(original_image)
        plt.title('Original Image', fontsize=12, fontweight='bold')
        plt.axis('off')
        
        # Plot prediction results
        plt.subplot(1, 2, 2)
        
        # Get probabilities for all classes
        class_names = list(result['all_probabilities'].keys())
        probabilities = list(result['all_probabilities'].values())
        
        # Create bar plot
        bars = plt.barh(class_names, probabilities, color='skyblue')
        
        # Highlight the predicted class
        for i, bar in enumerate(bars):
            if class_names[i] == result['predicted_class']:
                bar.set_color('green')
                bar.set_linewidth(2)
                bar.set_edgecolor('black')
        
        # Set plot properties
        plt.xlabel('Probability', fontsize=12, fontweight='bold')
        plt.ylabel('Class', fontsize=12, fontweight='bold')
        plt.title('Prediction Results', fontsize=14, fontweight='bold')
        plt.xlim([0, 1.0])
        plt.grid(True, linestyle='--', alpha=0.7, axis='x')
        
        # Add probability values to bars
        for bar, prob in zip(bars, probabilities):
            plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2., 
                     f'{prob:.3f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        
        # Save the visualization if save_path is provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Prediction visualization saved to {save_path}")
        
        plt.close()
        
        return original_image

# Helper function to create a classifier instance
def create_classifier(checkpoint_path, model_name, classes, device=None):
    """
    Create a garbage classifier instance.
    
    Args:
        checkpoint_path (str): Path to the model checkpoint.
        model_name (str): Name of the model architecture.
        classes (list): List of class names.
        device (torch.device, optional): Device to run inference on. Defaults to None.
    
    Returns:
        GarbageClassifier: Instance of the garbage classifier.
    """
    return GarbageClassifier(
        checkpoint_path=checkpoint_path,
        model_name=model_name,
        num_classes=len(classes),
        classes=classes,
        device=device
    )

# Helper function to load classes from a file
def load_classes(classes_file):
    """
    Load class names from a file.
    
    Args:
        classes_file (str): Path to the classes file.
    
    Returns:
        list: List of class names.
    """
    with open(classes_file, 'r') as f:
        classes = [line.strip() for line in f if line.strip()]
    return classes

# Helper function to save classes to a file
def save_classes(classes, classes_file):
    """
    Save class names to a file.
    
    Args:
        classes (list): List of class names.
        classes_file (str): Path to the classes file.
    """
    os.makedirs(os.path.dirname(classes_file), exist_ok=True)
    with open(classes_file, 'w') as f:
        for cls in classes:
            f.write(f"{cls}\n")
