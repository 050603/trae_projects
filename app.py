from flask import Flask, request, render_template, jsonify
import os
import torch
from PIL import Image
from torchvision import transforms
from src.models.model import get_model

# Create Flask app
app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Set upload folder
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Model configuration
CHECKPOINT_PATH = './models/resnet50_best.pth'
MODEL_NAME = 'resnet50'
NUM_CLASSES = 6
CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
def load_model():
    print(f"Loading model from {CHECKPOINT_PATH}...")
    model = get_model(
        model_name=MODEL_NAME,
        num_classes=NUM_CLASSES,
        pretrained=False
    )
    
    # Load checkpoint
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    if isinstance(model, torch.nn.DataParallel):
        model.module.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    return model

# Initialize model
model = load_model()

# Image transformation
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Check if file extension is allowed
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Predict function
def predict(image_path):
    # Load image
    image = Image.open(image_path).convert('RGB')
    
    # Apply transformations
    image_tensor = image_transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(device)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1).squeeze()
        
    # Get top 3 predictions
    top_3_indices = torch.argsort(probabilities, descending=True)[:3]
    top_3_predictions = []
    
    for idx in top_3_indices:
        top_3_predictions.append({
            'class': CLASSES[idx.item()],
            'probability': probabilities[idx.item()].item()
        })
    
    # Get predicted class
    predicted_class_idx = torch.argmax(probabilities).item()
    predicted_class = CLASSES[predicted_class_idx]
    probability = probabilities[predicted_class_idx].item()
    
    return {
        'predicted_class': predicted_class,
        'predicted_class_idx': predicted_class_idx,
        'probability': probability,
        'top_3_predictions': top_3_predictions,
        'all_probabilities': {cls: probabilities[i].item() for i, cls in enumerate(CLASSES)}
    }

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload_file():
    # Check if the post request has the file part
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    # If user does not select file, browser also submits an empty part without filename
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    # Check if file is allowed
    if file and allowed_file(file.filename):
        # Save file
        filename = file.filename
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # Make prediction
        result = predict(file_path)
        
        # Return result with image path
        result['image_path'] = f'uploads/{filename}'
        
        return jsonify(result)
    
    return jsonify({'error': 'Invalid file format'}), 400

if __name__ == '__main__':
    print("Starting Flask app...")
    print(f"Model loaded: {MODEL_NAME}")
    print(f"Classes: {', '.join(CLASSES)}")
    print(f"Device: {device}")
    print("\nWeb interface running at http://0.0.0.0:5000")
    print("Press Ctrl+C to stop")
    app.run(host='0.0.0.0', port=5000, debug=True)