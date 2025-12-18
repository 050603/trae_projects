# Garbage Classification System

A comprehensive end-to-end garbage classification system built with PyTorch, designed to accurately classify waste into different categories using deep learning techniques.

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
  - [Training](#training)
  - [Inference](#inference)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Advanced Features](#advanced-features)
- [Contributing](#contributing)
- [License](#license)

## Project Overview

This project implements a garbage classification system that can classify waste images into various categories, including:
- **Recyclable**: Plastic bottles, paper, glass, etc.
- **Kitchen Waste**: Food scraps, fruit peels, etc.
- **Harmful Waste**: Batteries, chemicals, etc.
- **Other Waste**: Items that don't fit into the above categories

The system leverages convolutional neural networks (CNNs) and transfer learning to achieve high classification accuracy, with support for various model architectures and training configurations.

## Features

- **Flexible Model Architecture**: Support for custom CNNs and pre-trained models (ResNet, MobileNet, EfficientNet, etc.)
- **Comprehensive Data Processing**: Image resizing, normalization, and augmentation (random crop, flip, rotation, color jitter)
- **Multiple Optimizers**: SGD, Adam, AdamW, RMSprop
- **Learning Rate Scheduling**: StepLR, ReduceLROnPlateau, CosineAnnealingLR, CosineAnnealingWarmRestarts
- **Detailed Evaluation Metrics**: Accuracy, precision, recall, F1 score, confusion matrix
- **Visualization Tools**: Training curves, confusion matrices, sample predictions
- **Easy-to-use Inference API**: Single image and batch prediction support
- **Command-line Interface**: Convenient scripts for training and inference

## Dataset

The system supports any dataset organized in the following directory structure:

```
dataset/
├── class_1/
│   ├── image_1.jpg
│   ├── image_2.jpg
│   └── ...
├── class_2/
│   ├── image_1.jpg
│   └── ...
└── ...
```

Recommended datasets:
- [TrashNet](https://github.com/garythung/trashnet)
- [Garbage Classification Dataset](https://www.kaggle.com/asdasdasasdas/garbage-classification)

## Model Architecture

The system supports the following model architectures:
- **Custom CNN**: A simple CNN architecture designed for garbage classification
- **ResNet**: ResNet18, ResNet34, ResNet50, ResNet101
- **MobileNet**: MobileNetV2, MobileNetV3 Small, MobileNetV3 Large
- **EfficientNet**: EfficientNet-B0, EfficientNet-B1, EfficientNet-B2, EfficientNet-B3
- **DenseNet**: DenseNet121, DenseNet169
- **VGG**: VGG16, VGG19

## Installation

### Prerequisites

- Python 3.7+ 
- PyTorch 1.8+ 
- TorchVision 0.9+ 
- Other dependencies listed in requirements.txt

### Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd garbage_classification
```

2. Create a virtual environment and install dependencies:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Unix or Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

To train the model, use the `scripts/train.py` script with a configuration file:

```bash
python scripts/train.py --config configs/default.yaml
```

The configuration file specifies all training parameters, including dataset path, model architecture, batch size, learning rate, etc.

### Inference

To run inference on a single image, use the `scripts/inference_demo.py` script:

```bash
python scripts/inference_demo.py \
    --checkpoint models/resnet50_best.pth \
    --model-name resnet50 \
    --classes-file data/classes.txt \
    --image test_image.jpg \
    --output prediction_result.jpg
```

## Project Structure

```
garbage_classification/
├── configs/              # Configuration files for training
├── data/                 # Dataset directory
│   ├── raw/              # Raw dataset files
│   ├── processed/        # Processed dataset files
│   └── splits/           # Train/validation/test splits
├── models/               # Saved model checkpoints
├── results/              # Results and outputs
│   ├── logs/             # Training logs
│   ├── figures/          # Visualization figures
│   └── reports/          # Evaluation reports
├── scripts/              # Command-line scripts
├── src/                  # Source code
│   ├── data/             # Data loading and processing
│   ├── models/           # Model definitions
│   ├── training/         # Training and evaluation logic
│   ├── utils/            # Utility functions
│   └── inference/        # Inference interface
└── README.md             # Project documentation
```

## Configuration

The training process is controlled by YAML configuration files in the `configs/` directory. Example configuration:

```yaml
model:
  name: "resnet50"
  pretrained: true
  freeze_backbone: false
  num_classes: 4

data:
  data_dir: "./data/raw"
  img_size: 224
  batch_size: 32
  num_workers: 4
  split_ratio: 0.8

training:
  num_epochs: 50
  loss_function: "cross_entropy"
  optimizer: "adam"
  learning_rate: 0.001
  scheduler: "reduce_lr_on_plateau"
```

## Evaluation

The evaluation module provides comprehensive metrics to assess model performance:

- **Accuracy**: Overall classification accuracy
- **Precision**: Ratio of true positives to predicted positives
- **Recall**: Ratio of true positives to actual positives
- **F1 Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of classification results

To evaluate a trained model, you can use the `Evaluator` class in `src/training/evaluation.py`.

## Visualization

The system includes various visualization tools:

- **Training Curves**: Plot loss and accuracy over epochs
- **Confusion Matrix**: Visualize classification results
- **Metrics Comparison**: Compare performance across different models
- **Sample Predictions**: Show images with their true and predicted labels
- **Class Distribution**: Display the distribution of classes in the dataset

## Advanced Features

### Class Imbalance Handling

The system supports weighted cross-entropy loss for handling class imbalance:

```yaml
training:
  loss_function: "weighted_cross_entropy"
data:
  class_weights: [1.0, 2.0, 3.0, 4.0]  # Class weights based on imbalance
```

### Transfer Learning

Leverage pre-trained models and fine-tune them for garbage classification:

```yaml
model:
  name: "resnet50"
  pretrained: true
  freeze_backbone: true  # Freeze backbone and train only the classifier
```

### Model Deployment

The trained models can be deployed in various ways:
- **Command-line Interface**: Use the provided inference script
- **Web Application**: Integrate with Flask/Django
- **Mobile App**: Convert to ONNX or TensorFlow Lite for mobile deployment

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a new branch for your feature
3. Implement your feature
4. Test your changes
5. Submit a pull request

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
