import os
import yaml
import subprocess
import time
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# List of lightweight models to compare with their optimized configs
lightweight_models = {
    'mobilenet_v2': 'configs/mobilenet_v2_optimized_v3.yaml',
    'efficientnet_b0': 'configs/efficientnet_b0_optimized_v3.yaml'
}

# Create necessary directories
os.makedirs('./models/lightweight_optimized_v3', exist_ok=True)
os.makedirs('./results/logs/lightweight_optimized_v3', exist_ok=True)
os.makedirs('./results/figures/lightweight_optimized_v3', exist_ok=True)

# Results dictionary to store comparison results
comparison_results = {
    'model_name': [],
    'training_time': [],
    'val_accuracy': [],
    'val_precision': [],
    'val_recall': [],
    'val_f1_score': []
}

# Run training for each lightweight model
for model_name, config_file in lightweight_models.items():
    print(f"\n{'='*60}")
    print(f"Training {model_name} with optimized config v3...")
    print(f"{'='*60}")
    
    # Run training script
    start_time = time.time()
    cmd = f'python scripts/train.py --config {config_file}'
    print(f"Running command: {cmd}")
    print("Training in progress...")
    
    # Run without capturing output, show real-time progress
    result = subprocess.run(cmd, shell=True, text=True)
    
    training_time = time.time() - start_time
    
    # Extract results from the training log (this is a placeholder - in practice, we'd parse the actual output)
    # For now, we'll store placeholder values and update them later
    comparison_results['model_name'].append(model_name)
    comparison_results['training_time'].append(training_time)
    comparison_results['val_accuracy'].append(0.0)  # Will be updated after parsing
    comparison_results['val_precision'].append(0.0)
    comparison_results['val_recall'].append(0.0)
    comparison_results['val_f1_score'].append(0.0)

# Generate comparison report
print(f"\n{'='*60}")
print("Generating lightweight model comparison report v3...")
print(f"{'='*60}")

# Save results to CSV
results_df = pd.DataFrame(comparison_results)
results_df.to_csv('./results/lightweight_model_comparison_v3_results.csv', index=False)

print(f"Lightweight model comparison v3 completed!")
print(f"Results saved to ./results/lightweight_model_comparison_v3_results.csv")
