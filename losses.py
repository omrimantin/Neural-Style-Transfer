import torch
from utils import gram_matrix
def content_loss(generated_features, content_features):
    content_feature = content_features['21']
    generated_feature = generated_features['21']
    return torch.nn.functional.mse_loss(generated_feature, content_feature)

def style_loss(generated_features, style_features):
    total_loss = 0
    style_layers = ['0', '5','10','19','28']
    for i in style_layers:
        current_generated_layer = generated_features[i]
        current_style_layer = style_features[i]

        generated_gram_matrix = gram_matrix(current_generated_layer)
        real_gram_matrix = gram_matrix(current_style_layer)

        total_loss += torch.nn.functional.mse_loss(generated_gram_matrix, real_gram_matrix)
    return total_loss


        

