import torch
import utils
import losses
import torchvision.transforms as transforms
from PIL import Image

device = 'cuda' if torch.cuda.is_available() else 'cpu'

import os
base_dir = os.path.dirname(__file__)  
content_path = os.path.join(base_dir, 'images/content/forest.jpg')     
style_path = os.path.join(base_dir, 'images/style/candy.jpg')     

content_image = utils.load_image(content_path).to(device)
style_image = utils.load_image(style_path).to(device)
generated_image = content_image.clone().requires_grad_(True).to(device)

model = utils.get_model(device)
with torch.no_grad():
    content_features = utils.get_features(model, content_image)
    style_features = utils.get_features(model, style_image)

optimizer = torch.optim.Adam([generated_image], lr=0.001)

steps = 10000
for i in range(steps):
    optimizer.zero_grad()
    generated_features = utils.get_features(model, generated_image)
    c_loss = losses.content_loss(generated_features,content_features)
    s_loss = losses.style_loss(generated_features,style_features)
    total_loss = c_loss + 1e10 * s_loss
    total_loss.backward()
    optimizer.step()

    if (i % 500 == 0):
        print(f"epoch number: {i}/{steps}. loss: {total_loss}")


generated_image = generated_image.squeeze(0)
# mean and std from utils.load_image()
mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1).to(device)
std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1).to(device)

generated_image = generated_image * std + mean

generated_image = torch.clamp(generated_image, 0, 1)
pil_image = transforms.ToPILImage()(generated_image)
pil_image.save('output3.jpg')




