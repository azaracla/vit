import torch
from model import MaskedAutoencoderViT # Assurez-vous d'importer la classe

# 1. Instancier le modèle avec la même configuration
model = MaskedAutoencoderViT(
    img_size=224, patch_size=16, embed_dim=192, depth=12, num_heads=3,
    decoder_embed_dim=128, decoder_depth=4, decoder_num_heads=4,
    mask_ratio=0.75 # Le mask_ratio n'a plus d'importance ici, mais on garde la config
)

# 2. Charger les poids pré-entraînés
checkpoint = torch.load("mae_starcitizen_epoch_100.pth", map_location='cpu')
model.load_state_dict(checkpoint)

# 3. Passer en mode évaluation
model.eval()

class ViTFeatureExtractor(torch.nn.Module):
    def __init__(self, mae_model):
        super().__init__()
        # Copier les couches pertinentes de l'encodeur MAE
        self.patch_embed = mae_model.patch_embed
        self.cls_token = mae_model.cls_token
        self.pos_embed = mae_model.pos_embed
        self.blocks = mae_model.blocks
        self.norm = mae_model.norm
        # IMPORTANT : Geler les poids (Freeze)
        for param in self.parameters():
            param.requires_grad = False
            
    def forward(self, x):
        # 1. Embed patches (pas de masquage)
        x = self.patch_embed(x) 
        
        # 2. Ajouter les Positional Embeddings
        x = x + self.pos_embed[:, 1:, :] 

        # 3. Ajouter le CLS token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # 4. Passage dans les blocs Transformer
        x = self.blocks(x)
        x = self.norm(x)
        
        # Retourner uniquement le vecteur CLS qui représente l'image entière
        # x[:, 0] est le vecteur CLS de dimension (Batch, embed_dim=192)
        return x[:, 0] 

    def visualize_attention(feature_extractor, image_tensor):
        # 1. Préparation des tokens
        x = feature_extractor.patch_embed(image_tensor)
        x = x + feature_extractor.pos_embed[:, 1:, :] 
        cls_token = feature_extractor.cls_token + feature_extractor.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        all_attentions = []

        # 2. Collecte des attentions
        # Itérer sur les blocs de l'encodeur
        for block in feature_extractor.blocks:
            x, attn_weights = block(x, return_attention=True)
            all_attentions.append(attn_weights.detach().cpu())

        # Utiliser la matrice d'attention de la dernière couche (la plus sémantique)
        # attn_weights_last: (Batch=1, Num_Patches+1, Num_Patches+1)
        attn_weights_last = all_attentions[-1] 
        
        # 3. Extraire l'attention du jeton CLS
        # On prend la ligne 0 (le CLS token) pour voir son attention aux autres patches
        cls_attention = attn_weights_last[0, 0, 1:] 
        
        # Reste à la dimension spatiale 2D (exemple 14x14 pour des patches 16x16 sur 224x224)
        patch_dim = int(cls_attention.shape[0]**0.5)
        attention_map = cls_attention.reshape(patch_dim, patch_dim)
        
        return attention_map
# Instancier l'encodeur ViT final
feature_extractor = ViTFeatureExtractor(model)

import matplotlib.pyplot as plt
import torch.nn.functional as F

# 1. Obtenir la carte d'attention (exemple avec une image d'entrée)
attention_map = visualize_attention(feature_extractor, input_image)

# 2. Upscaling (pour correspondre à la taille de l'image originale 224x224)
attention_map_resized = F.interpolate(
    attention_map.unsqueeze(0).unsqueeze(0), 
    size=(224, 224), 
    mode='bilinear', 
    align_corners=False
).squeeze().numpy()

# 3. Affichage
plt.figure(figsize=(10, 5))

# Image Originale (dénormalisée pour l'affichage)
# ... code pour dénormaliser et afficher l'image originale ... 

# Carte d'Attention Superposée
plt.imshow(attention_map_resized, alpha=0.6, cmap='inferno') 
plt.title("Carte d'Attention ViT (CLS Token)")
plt.axis('off')
plt.colorbar()
plt.show()