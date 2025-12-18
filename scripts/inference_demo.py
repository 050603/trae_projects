import argparse
import os
import sys

# Add the project root directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.inference import GarbageClassifier, load_classes

def parse_args():
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(description="Garbage Classification Model - Inference Demo")
    
    # Model parameters
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to the model checkpoint')
    parser.add_argument('--model-name', type=str, required=True,
                        help='Name of the model architecture (e.g., resnet50, custom_cnn)')
    parser.add_argument('--classes-file', type=str, required=True,
                        help='Path to the classes file containing class names')
    
    # Inference parameters
    parser.add_argument('--image', type=str, required=True,
                        help='Path to the image file for prediction')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save the prediction visualization')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to run inference on (e.g., cpu, cuda:0)')
    
    return parser.parse_args()

def main():
    """
    Main function for the inference demo.
    """
    # Parse command line arguments
    args = parse_args()
    
    # Check if the image file exists
    if not os.path.exists(args.image):
        print(f"Error: Image file not found at {args.image}")
        return
    
    # Check if the checkpoint file exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file not found at {args.checkpoint}")
        return
    
    # Check if the classes file exists
    if not os.path.exists(args.classes_file):
        print(f"Error: Classes file not found at {args.classes_file}")
        return
    
    # Load classes
    print(f"Loading classes from {args.classes_file}...")
    classes = load_classes(args.classes_file)
    print(f"Loaded {len(classes)} classes: {', '.join(classes)}")
    
    # Create classifier instance
    print(f"\nLoading model from {args.checkpoint}...")
    classifier = GarbageClassifier(
        checkpoint_path=args.checkpoint,
        model_name=args.model_name,
        num_classes=len(classes),
        classes=classes,
        device=args.device
    )
    print(f"Model loaded successfully!")
    
    # Make prediction
    print(f"\nMaking prediction on {args.image}...")
    result = classifier.predict(args.image)
    
    # Print prediction results
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"Image: {args.image}")
    print(f"Predicted Class: {result['predicted_class']} (Class ID: {result['predicted_class_idx']})")
    print(f"Confidence: {result['probability']:.4f}")
    print("\nTop 3 Predictions:")
    for i, pred in enumerate(result['top_3_predictions'], 1):
        print(f"  {i}. {pred['class']}: {pred['probability']:.4f}")
    
    print("\nAll Class Probabilities:")
    for cls, prob in result['all_probabilities'].items():
        print(f"  {cls}: {prob:.4f}")
    print("="*60)
    
    # Visualize prediction if output path is provided
    if args.output:
        print(f"\nSaving prediction visualization to {args.output}...")
        classifier.visualize_prediction(args.image, save_path=args.output)
        print(f"Visualization saved successfully!")
    
    print("\nInference completed!")

if __name__ == "__main__":
    main()
