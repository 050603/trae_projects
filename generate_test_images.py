from PIL import Image
import numpy as np
import os

# Create 4 test images for each class
for class_idx in range(1, 5):
    class_dir = f'data/raw/test_class_{class_idx}'
    for img_idx in range(1, 5):
        # Create a simple colored image
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Different color for each class
        if class_idx == 1:
            img[:, :, 0] = 255  # Red
        elif class_idx == 2:
            img[:, :, 1] = 255  # Green
        elif class_idx == 3:
            img[:, :, 2] = 255  # Blue
        else:
            img[:, :, :] = 255  # White
        
        # Add a simple pattern to make images distinct
        img[50:150, 50:150, :] = 0
        img[70:130, 70:130, :] = 255
        
        # Save the image
        img_path = os.path.join(class_dir, f'image_{img_idx}.jpg')
        Image.fromarray(img).save(img_path)

print('Test images generated successfully!')