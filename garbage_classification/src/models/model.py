import torch
import torch.nn as nn
from torchvision import models

class CustomCNN(nn.Module):
    """Custom Convolutional Neural Network for garbage classification"""
    def __init__(self, num_classes=4):
        super(CustomCNN, self).__init__()
        
        # First convolutional block
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Second convolutional block
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Third convolutional block
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Fourth convolutional block
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Fifth convolutional block
        self.conv5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Fully connected layers
        self.fc1 = nn.Linear(512 * 7 * 7, 1024)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(1024, 512)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        
        # Flatten the output for fully connected layers
        x = torch.flatten(x, 1)
        
        x = self.fc1(x)
        x = nn.ReLU(inplace=True)(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = nn.ReLU(inplace=True)(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        return x

class PretrainedModel(nn.Module):
    """Wrapper for pretrained models with custom classifier"""
    def __init__(self, model_name='resnet50', num_classes=4, pretrained=True, freeze_backbone=False):
        super(PretrainedModel, self).__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        
        # Load the base model
        self.base_model = self._get_base_model()
        
        # Replace the classifier/fully connected layer
        self._replace_classifier()
        
        # Freeze backbone if required
        if freeze_backbone:
            self._freeze_backbone()
    
    def _get_base_model(self):
        """Load the base pretrained model"""
        if self.model_name == 'resnet18':
            return models.resnet18(pretrained=self.pretrained)
        elif self.model_name == 'resnet34':
            return models.resnet34(pretrained=self.pretrained)
        elif self.model_name == 'resnet50':
            return models.resnet50(pretrained=self.pretrained)
        elif self.model_name == 'resnet101':
            return models.resnet101(pretrained=self.pretrained)
        elif self.model_name == 'mobilenet_v2':
            return models.mobilenet_v2(pretrained=self.pretrained)
        elif self.model_name == 'mobilenet_v3_small':
            return models.mobilenet_v3_small(pretrained=self.pretrained)
        elif self.model_name == 'mobilenet_v3_large':
            return models.mobilenet_v3_large(pretrained=self.pretrained)
        elif self.model_name == 'efficientnet_b0':
            return models.efficientnet_b0(pretrained=self.pretrained)
        elif self.model_name == 'efficientnet_b1':
            return models.efficientnet_b1(pretrained=self.pretrained)
        elif self.model_name == 'efficientnet_b2':
            return models.efficientnet_b2(pretrained=self.pretrained)
        elif self.model_name == 'efficientnet_b3':
            return models.efficientnet_b3(pretrained=self.pretrained)
        elif self.model_name == 'densenet121':
            return models.densenet121(pretrained=self.pretrained)
        elif self.model_name == 'densenet169':
            return models.densenet169(pretrained=self.pretrained)
        elif self.model_name == 'vgg16':
            return models.vgg16(pretrained=self.pretrained)
        elif self.model_name == 'vgg19':
            return models.vgg19(pretrained=self.pretrained)
        else:
            raise ValueError(f"Unsupported model name: {self.model_name}")
    
    def _replace_classifier(self):
        """Replace the classifier/fully connected layer"""
        if self.model_name.startswith('resnet'):
            # For ResNet models
            in_features = self.base_model.fc.in_features
            self.base_model.fc = nn.Linear(in_features, self.num_classes)
        elif self.model_name.startswith('mobilenet'):
            # For MobileNet models
            if self.model_name == 'mobilenet_v2':
                in_features = self.base_model.classifier[1].in_features
                self.base_model.classifier[1] = nn.Linear(in_features, self.num_classes)
            else:  # mobilenet_v3_small or mobilenet_v3_large
                in_features = self.base_model.classifier[3].in_features
                self.base_model.classifier[3] = nn.Linear(in_features, self.num_classes)
        elif self.model_name.startswith('efficientnet'):
            # For EfficientNet models
            in_features = self.base_model.classifier[1].in_features
            self.base_model.classifier[1] = nn.Linear(in_features, self.num_classes)
        elif self.model_name.startswith('densenet'):
            # For DenseNet models
            in_features = self.base_model.classifier.in_features
            self.base_model.classifier = nn.Linear(in_features, self.num_classes)
        elif self.model_name.startswith('vgg'):
            # For VGG models
            in_features = self.base_model.classifier[6].in_features
            self.base_model.classifier[6] = nn.Linear(in_features, self.num_classes)
    
    def _freeze_backbone(self):
        """Freeze the backbone layers"""
        if self.model_name.startswith('resnet'):
            # Freeze all layers except the final fc layer
            for param in self.base_model.parameters():
                param.requires_grad = False
            for param in self.base_model.fc.parameters():
                param.requires_grad = True
        elif self.model_name.startswith('mobilenet'):
            # Freeze all layers except the classifier
            for param in self.base_model.parameters():
                param.requires_grad = False
            if self.model_name == 'mobilenet_v2':
                for param in self.base_model.classifier[1].parameters():
                    param.requires_grad = True
            else:
                for param in self.base_model.classifier[3].parameters():
                    param.requires_grad = True
        elif self.model_name.startswith('efficientnet'):
            # Freeze all layers except the classifier
            for param in self.base_model.parameters():
                param.requires_grad = False
            for param in self.base_model.classifier[1].parameters():
                param.requires_grad = True
        elif self.model_name.startswith('densenet'):
            # Freeze all layers except the classifier
            for param in self.base_model.parameters():
                param.requires_grad = False
            for param in self.base_model.classifier.parameters():
                param.requires_grad = True
        elif self.model_name.startswith('vgg'):
            # Freeze all layers except the final classifier layer
            for param in self.base_model.parameters():
                param.requires_grad = False
            for param in self.base_model.classifier[6].parameters():
                param.requires_grad = True
    
    def forward(self, x):
        return self.base_model(x)

def get_model(model_name, num_classes=4, pretrained=True, freeze_backbone=False):
    """Factory function to get the appropriate model"""
    if model_name == 'custom_cnn':
        return CustomCNN(num_classes=num_classes)
    else:
        return PretrainedModel(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone
        )
