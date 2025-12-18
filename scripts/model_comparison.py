import os
import yaml
import subprocess

# List of models to compare (only resnet18 for now)
models_to_compare = [
    'resnet18',
    # 'resnet50',
    # 'mobilenet_v2',
    # 'efficientnet_b0'
]

# Base configuration file
base_config_file = 'configs/model_comparison.yaml'

# Load base configuration
with open(base_config_file, 'r') as f:
    base_config = yaml.safe_load(f)

# Create necessary directories
os.makedirs('./models/comparison', exist_ok=True)
os.makedirs('./results/logs/comparison', exist_ok=True)

# Run training for each model
for model_name in models_to_compare:
    print(f"\n{'='*60}")
    print(f"Training {model_name}...")
    print(f"{'='*60}")
    
    # Create model-specific configuration
    config = base_config.copy()
    config['model']['name'] = model_name
    
    # Save model-specific configuration
    model_config_file = f'configs/{model_name}_comparison.yaml'
    with open(model_config_file, 'w') as f:
        yaml.dump(config, f)
    
    # Run training script
    cmd = f'python scripts/train.py --config {model_config_file}'
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    # Save training logs
    log_file = f'./results/logs/comparison/{model_name}_training.log'
    with open(log_file, 'w') as f:
        f.write(result.stdout)
        if result.stderr:
            f.write(f"\n\nERRORS:\n{result.stderr}")
    
    print(f"Training completed for {model_name}. Logs saved to {log_file}")
    print(f"Return code: {result.returncode}")

print(f"\n{'='*60}")
print("All model trainings completed!")
print(f"{'='*60}")
