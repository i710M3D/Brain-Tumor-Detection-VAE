import torch
import torch.nn as nn
import pytorch_lightning as pl

class VAE(pl.LightningModule):
    def __init__(self, latent_dim, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        # Encoder
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
        )
        self.flatten = nn.Flatten()
        self.encoder_lin = nn.Sequential(
            nn.Linear(128 * 32 * 32, 512), nn.ReLU(),
            nn.Linear(512, 128), nn.ReLU(),
        )
        # Latent space mean and log-variance
        self.fc_mu = nn.Linear(128, latent_dim)      # Maps encoder output to mean of latent distribution
        self.fc_logvar = nn.Linear(128, latent_dim)  # Maps encoder output to log-variance of latent distribution

        # Decoder
        self.decoder_lin = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 512), nn.ReLU(),
            nn.Linear(512, 128 * 32 * 32), nn.ReLU(),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x):
        x = self.encoder_conv(x)
        x = self.flatten(x)
        x = self.encoder_lin(x)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.decoder_lin(z)
        x = x.view(-1, 128, 32, 32)
        x = self.decoder_conv(x)
        return x

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def vae_loss(self, recon_x, x, mu, logvar, beta=1.0):
        recon_loss = nn.functional.binary_cross_entropy_with_logits(recon_x, x, reduction='sum') 
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) 
        return recon_loss + beta * kl_loss

    def training_step(self, batch, batch_idx):
        recon, mu, logvar = self.forward(batch)
        loss = self.vae_loss(recon, batch, mu, logvar)
        self.log('train_loss', loss, prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        recon, mu, logvar = self.forward(batch)
        loss = self.vae_loss(recon, batch, mu, logvar)
        self.log('val_loss', loss, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


