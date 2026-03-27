from PIL import Image
import torch
import torchvision.transforms as transforms
import torchvision.models as models

def load_image(image_path, max_size=400):
    img = Image.open(image_path).convert('RGB')
    img.thumbnail((max_size, max_size))
    img_tensor = transforms.ToTensor()(img)
    img_tensor = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(img_tensor)
    img_tensor = img_tensor.unsqueeze(0)
    return img_tensor


def get_model(device):
    model = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()
    return model

def get_features(model, image):
    d = {}
    curr = image
    for i, layer in enumerate(model):
        curr = layer(curr)
        if str(i) in ['0', '5','10','19','28','21']:
            d[str(i)] = curr
    return d
    

def gram_matrix(tensor: torch.Tensor):
    tensor = tensor.squeeze(0)
    c,h,w = tensor.size()
    f = tensor.view(c,h*w)
    res = f @ f.T
    return res/(c*h*w)
    
