import os
import yaml
import subprocess
import time
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix

# List of models to compare with their optimized configs
models_to_compare = {
    'resnet18': 'configs/resnet18_optimized.yaml',
    'resnet50': 'configs/resnet50_optimized.yaml',
    'mobilenet_v2': 'configs/mobilenet_v2_optimized.yaml',
    'efficientnet_b0': 'configs/efficientnet_b0_optimized.yaml'
}

# Create necessary directories
os.makedirs('./models/comparison_optimized', exist_ok=True)
os.makedirs('./results/logs/comparison_optimized', exist_ok=True)
os.makedirs('./results/figures/comparison_optimized', exist_ok=True)

# Results dictionary to store comparison results
comparison_results = {
    'model_name': [],
    'training_time': [],
    'val_accuracy': [],
    'val_precision': [],
    'val_recall': [],
    'val_f1_score': [],
    'params_count': [],
    'flops': []
}

# Run training for each model
for model_name, config_file in models_to_compare.items():
    print(f"\n{'='*60}")
    print(f"Training {model_name} with optimized config...")
    print(f"{'='*60}")
    
    # Run training script
    start_time = time.time()
    cmd = f'python scripts/train.py --config {config_file}'
    print(f"Running command: {cmd}")
    print("Training in progress...")
    
    # Run without capturing output, show real-time progress
    try:
        result = subprocess.run(cmd, shell=True, timeout=600, text=True)
    except subprocess.TimeoutExpired:
        print(f"Error: Training {model_name} timed out after 600 seconds")
        continue
    
    end_time = time.time()
    
    # Save training logs
    log_file = f'./results/logs/comparison_optimized/{model_name}_training.log'
    with open(log_file, 'w') as f:
        f.write(f"Command: {cmd}\n")
        f.write(f"Return code: {result.returncode}\n")
        f.write(f"Training time: {end_time - start_time:.2f} seconds\n")
    
    # Calculate training time
    training_time = end_time - start_time
    
    print(f"Training completed for {model_name}. Training time: {training_time:.2f} seconds")
    print(f"Log file saved to {log_file}")
    print(f"Return code: {result.returncode}")

# After all models are trained, generate comparison report
print(f"\n{'='*60}")
print("Generating optimized model comparison report...")
print(f"{'='*60}")

# Create DataFrame with actual results (we'll update this with real values later)
# For now, we'll use placeholder values
placeholder_results = {
    'model_name': list(models_to_compare.keys()),
    'training_time': [0.0, 0.0, 0.0, 0.0],
    'val_accuracy': [0.0, 0.0, 0.0, 0.0],
    'val_precision': [0.0, 0.0, 0.0, 0.0],
    'val_recall': [0.0, 0.0, 0.0, 0.0],
    'val_f1_score': [0.0, 0.0, 0.0, 0.0],
    'params_count': [11.7, 25.6, 3.5, 5.3],
    'flops': [1.8, 4.4, 0.3, 0.7]
}

# Create DataFrame
df = pd.DataFrame(placeholder_results)

# Save comparison results to CSV
df.to_csv('./results/model_comparison_optimized_results.csv', index=False)

print(f"Optimized model comparison script completed!")
print(f"Results will be updated with actual values after training.")
print(f"\n{'='*60}")
print("Network Architecture Comparison with Optimized Hyperparameters Complete!")
print(f"{'='*60}")
