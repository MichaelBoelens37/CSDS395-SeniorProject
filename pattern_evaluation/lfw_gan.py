"""
Adverserial Attacks Using Fast Gradient Sign Method

"""
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# 1. LOAD A PRE-TRAINED MODEL TO TEST WITH
# We will use ResNet50 pre-trained on ImageNet
weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)
model.eval()  # CRITICAL: Lock layers like BatchNorm for evaluation

# 2. MATCH PIPELINE TO THE PRE-TRAINED MODEL
# Instead of guessing image sizes, we grab the exact transforms used to train ResNet
preprocess = weights.transforms()

# 3. AUTOMATICALLY LOAD FOLDERS & LABELS
# ImageFolder automatically uses subfolder names as class labels
dataset = datasets.ImageFolder(root='path/to/your/dataset_folder', transform=preprocess)
dataloader = DataLoader(dataset, batch_size=1, shuffle=False) # 1-by-1 processing is easiest for testing FGSM

criterion = nn.CrossEntropyLoss()
epsilon = 0.1  # The scale of the malicious noise

# 4. RUN THE FGSM LOOP ACROSS YOUR BUNCH OF IMAGES
for image, label in dataloader:
    # Tell PyTorch we want to extract gradients directly from the image pixels
    image.requires_grad_()
    
    # Forward Pass
    output = model(image)
    loss = criterion(output, label)
    
    # Calculate Gradients
    model.zero_grad()
    loss.backward()
    
    # Extract the sign of the pixel gradients
    data_grad = image.grad.data
    sign_data_grad = data_grad.sign()
    
    # Generate the hacked image
    perturbed_image = image + epsilon * sign_data_grad
    
    # (Optional) Test the model on the perturbed image to see if it was fooled
    new_output = model(perturbed_image)
    _, final_prediction = torch.max(new_output, 1)
    
    print(True Label: {label.item()} -> Model Predicted: {final_prediction.item()})

