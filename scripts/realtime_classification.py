import cv2
import torch
from torchvision import transforms
from src.models.model import get_model
import time
import argparse

# Parse command line arguments
parser = argparse.ArgumentParser(description='Real-time Garbage Classification')
parser.add_argument('--checkpoint', type=str, default='./models/resnet50_best.pth', help='Path to model checkpoint')
parser.add_argument('--model-name', type=str, default='resnet50', help='Model name')
parser.add_argument('--num-classes', type=int, default=6, help='Number of classes')
parser.add_argument('--threshold', type=float, default=0.5, help='Classification threshold')
parser.add_argument('--camera-id', type=int, default=0, help='Camera ID')
parser.add_argument('--fps', type=int, default=30, help='Target FPS')
args = parser.parse_args()

# Classes for TrashNet dataset
CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
def load_model():
    print(f"Loading model from {args.checkpoint}...")
    model = get_model(
        model_name=args.model_name,
        num_classes=args.num_classes,
        pretrained=False
    )
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if isinstance(model, torch.nn.DataParallel):
        model.module.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    return model

# Image transformation
image_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Predict function
def predict(model, frame):
    # Preprocess image
    image_tensor = image_transform(frame)
    image_tensor = image_tensor.unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1).squeeze()
    
    # Get predicted class
    predicted_class_idx = torch.argmax(probabilities).item()
    predicted_class = CLASSES[predicted_class_idx]
    probability = probabilities[predicted_class_idx].item()
    
    return predicted_class, probability

# Main function
def main():
    # Load model
    model = load_model()
    
    # Initialize camera
    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        print(f"Error: Could not open camera with ID {args.camera_id}")
        return
    
    # Set camera resolution (width, height)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("Real-time garbage classification started. Press 'q' to quit.")
    
    # Variables for measuring FPS
    fps_start_time = time.time()
    fps_counter = 0
    
    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Make prediction
        start_time = time.time()
        predicted_class, probability = predict(model, frame)
        end_time = time.time()
        
        # Calculate inference time
        inference_time = (end_time - start_time) * 1000  # in milliseconds
        
        # Update FPS counter
        fps_counter += 1
        if time.time() - fps_start_time >= 1.0:
            current_fps = fps_counter
            fps_counter = 0
            fps_start_time = time.time()
        else:
            current_fps = fps_counter / (time.time() - fps_start_time)
        
        # Draw results on frame
        # Display class and probability
        cv2.putText(frame, f"Class: {predicted_class}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Probability: {probability:.2f}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Display inference time and FPS
        cv2.putText(frame, f"Inference Time: {inference_time:.1f} ms", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Check if inference time is below threshold
        if inference_time < 300:
            cv2.putText(frame, "LATENCY: LOW", (10, 450),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, "LATENCY: HIGH", (10, 450),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Display the resulting frame
        cv2.imshow('Real-time Garbage Classification', frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Real-time garbage classification stopped.")

if __name__ == '__main__':
    main()
