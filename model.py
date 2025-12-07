import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import glob

# --------------------------------------------------------
# 1. Composants de Base du Transformer
# --------------------------------------------------------

class PatchEmbed(nn.Module):
    """ Divise l'image en patches et les projette dans un vecteur (embed_dim) """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        # On utilise une Conv2d pour faire le patchify + projection d'un coup
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: [Batch, Channels, Height, Width]
        x = self.proj(x)  # -> [B, Embed_Dim, H/P, W/P]
        x = x.flatten(2)  # -> [B, Embed_Dim, Num_Patches]
        x = x.transpose(1, 2)  # -> [B, Num_Patches, Embed_Dim]
        return x

class Block(nn.Module):
    """ Bloc Transformer Standard : Attention -> MLP """
    def __init__(self, dim, num_heads, mlp_ratio=4., drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden_features = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_features),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_features, dim),
            nn.Dropout(drop)
        )

    def forward(self, x, return_attention=False): # NOUVEL ARGUMENT
            x_norm = self.norm1(x)
            
            # Le MultiheadAttention de PyTorch retourne 'attn_output' et 'attn_output_weights'
            attn_out, attn_weights = self.attn(x_norm, x_norm, x_norm, need_weights=True)
            
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            
            if return_attention:
                # attn_weights a la forme (Batch, Longueur_Seq, Longueur_Seq)
                return x, attn_weights
            
            return x

# --------------------------------------------------------
# 2. Le Modèle MAE (Masked Autoencoder)
# --------------------------------------------------------

class MaskedAutoencoderViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 embed_dim=192, depth=12, num_heads=3, # Config Encoder (ViT-Tiny approx)
                 decoder_embed_dim=128, decoder_depth=4, decoder_num_heads=4, # Config Decoder
                 mlp_ratio=4., mask_ratio=0.75):
        super().__init__()

        self.patch_size = patch_size
        self.mask_ratio = mask_ratio

        # --- ENCODEUR ---
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        # Token [CLS] (optionnel pour MAE pur, mais utile pour le finetuning futur)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # Positional Embedding (sinusoidal est mieux pour MAE, mais learnable est plus simple ici)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.blocks = nn.Sequential(*[
            Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # --- DÉCODEUR ---
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        # Le "Mask Token" est un vecteur apprenable qui remplace les patches manquants
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim))

        self.decoder_blocks = nn.Sequential(*[
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio) for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)

        # Projection finale pour retrouver les pixels (R, G, B * patch_size * patch_size)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans, bias=True)

        self.initialize_weights()

    def initialize_weights(self):
        # Initialisation Xavier/Normal standard pour la stabilité
        torch.nn.init.normal_(self.pos_embed, std=.02)
        torch.nn.init.normal_(self.decoder_pos_embed, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)
        torch.nn.init.normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def random_masking(self, x, mask_ratio):
        """
        Effectue le masquage aléatoire selon la méthode MAE (mélanger et couper).
        x: [N, L, D], séquence de patches
        """
        N, L, D = x.shape  # Batch, Length, Dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # Bruit aléatoire

        # Trier le bruit pour obtenir des indices aléatoires
        ids_shuffle = torch.argsort(noise, dim=1)  # Ascend: petit bruit -> début
        ids_restore = torch.argsort(ids_shuffle, dim=1) # Pour remettre dans l'ordre plus tard

        # On garde les 'len_keep' premiers
        ids_keep = ids_shuffle[:, :len_keep]
        
        # On sélectionne les patches à garder via gather
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # On génère le masque binaire: 0 = gardé, 1 = supprimé
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # Remettre le masque dans l'ordre original de l'image (pour calculer la loss)
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward_encoder(self, x):
        # 1. Embed patches
        x = self.patch_embed(x)

        # 2. Add Pos Embed (sans CLS pour l'instant)
        x = x + self.pos_embed[:, 1:, :]

        # 3. Masquage : On retire 75% des patches !
        x, mask, ids_restore = self.random_masking(x, self.mask_ratio)

        # 4. Append CLS token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # 5. Transformer Encoder
        x = self.blocks(x)
        x = self.norm(x)

        return x, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        # x contient les patches visibles encodés
        x = self.decoder_embed(x)

        # On prépare les Mask Tokens
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        
        # On recolle : [CLS + Visible] + [Mask Tokens] n'est pas bon, il faut respecter l'ordre
        # On enlève le CLS temporairement pour réorganiser
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # Pas de CLS ici
        
        # On remet tout dans l'ordre original (unshuffle)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))

        # On remet le CLS au début
        x = torch.cat([x[:, :1, :], x_], dim=1)

        # Add decoder pos embed
        x = x + self.decoder_pos_embed

        # Transformer Decoder
        x = self.decoder_blocks(x)
        x = self.decoder_norm(x)

        # Prédiction des pixels
        x = self.decoder_pred(x)
        # On enlève le token CLS de la prédiction
        x = x[:, 1:, :]
        return x

    def forward_loss(self, imgs, pred, mask):
        """
        imgs: [N, 3, H, W]
        pred: [N, L, p*p*3]
        mask: [N, L], 0 is keep, 1 is remove
        """
        # Il faut patchifier l'image originale pour comparer avec la prédiction
        target = self.patchify(imgs)

        # Mean Squared Error
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # [N, L], mean loss per patch

        # On calcule la loss SEULEMENT sur les patches masqués (mask == 1)
        # (C'est la clé de l'efficacité de MAE)
        loss = (loss * mask).sum() / mask.sum()
        return loss

    def patchify(self, imgs):
        """ Convertit image (N, 3, H, W) en patches (N, L, patch_size**2 *3) """
        p = self.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * 3))
        return x

    def forward(self, imgs):
        latent, mask, ids_restore = self.forward_encoder(imgs)
        pred = self.forward_decoder(latent, ids_restore)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask

# --------------------------------------------------------
# 3. Dataset & Entraînement
# --------------------------------------------------------

class StarCitizenDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.img_paths = glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png"))
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image

def main():
    # --- Configuration ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 64
    LR = 1.5e-4
    EPOCHS = 100
    IMG_DIR = "./star_citizen_screenshots" # Créer ce dossier et mettre des images dedans !

    # Transformations (resize + normalize standard ImageNet)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset (Si le dossier est vide, on crée des données factices pour tester le code)
    if not os.path.exists(IMG_DIR) or len(os.listdir(IMG_DIR)) == 0:
        print(f"⚠️ Attention: Dossier {IMG_DIR} vide ou inexistant. Utilisation de données aléatoires.")
        train_loader = DataLoader([torch.rand(3, 224, 224) for _ in range(100)], batch_size=BATCH_SIZE)
    else:
        dataset = StarCitizenDataset(IMG_DIR, transform=transform)
        train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

    # Modèle (Configuration ViT-Tiny optimisée pour le pre-training rapide)
    model = MaskedAutoencoderViT(
        img_size=224, patch_size=16, embed_dim=192, depth=12, num_heads=3,
        decoder_embed_dim=128, decoder_depth=4, decoder_num_heads=4,
        mask_ratio=0.75
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.05)
    
    # Scheduler Cosine Decay (Très important pour ViT)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print(f"🚀 Démarrage de l'entraînement sur {device}")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for batch_idx, imgs in enumerate(train_loader):
            imgs = imgs.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass (calcule la loss automatiquement)
            loss, _, _ = model(imgs)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.6f}")

        # Sauvegarde régulière
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"mae_starcitizen_epoch_{epoch+1}.pth")

    print("✅ Pré-entraînement terminé. Encoder prêt pour le RL.")
    
    # --- Comment extraire l'encodeur pour le RL plus tard ---
    # torch.save(model.state_dict(), "mae_full_model.pth")
    # Pour le RL, vous ne chargerez que model.patch_embed et model.blocks

if __name__ == "__main__":
    main()