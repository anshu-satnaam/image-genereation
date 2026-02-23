import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import matplotlib.pyplot as plt

from generator import Generator
from discriminator import Discriminator

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# Hyperparameters
# -----------------------------
lr = 0.0002
batch_size = 32
z_dim = 100
num_epochs = 20

# -----------------------------
# Data
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])

dataset = torchvision.datasets.ImageFolder(
    root="dataset",
    transform=transform
)

loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

print("Total images:", len(dataset))

# -----------------------------
# Models
# -----------------------------
gen = Generator(z_dim=100, features_g=64).to(device)  # stronger G
disc = Discriminator(features_d=32).to(device)        # weaker D

# -----------------------------
# Weight Initialization (DCGAN)
# -----------------------------
def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
            nn.init.normal_(m.weight.data, 0.0, 0.02)

initialize_weights(gen)
initialize_weights(disc)

opt_gen = optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.999))
opt_disc = optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))

criterion = nn.BCELoss()

# -----------------------------
# Loss Tracking
# -----------------------------
g_losses = []
d_losses = []

# -----------------------------
# Training Loop
# -----------------------------
for epoch in range(num_epochs):
    for batch_idx, (real, _) in enumerate(loader):

        real = real.to(device)
        cur_batch_size = real.shape[0]

        noise = torch.randn(cur_batch_size, z_dim, 1, 1).to(device)
        fake = gen(noise)

        # -----------------
        # Train Discriminator
        # -----------------
        disc_real = disc(real).reshape(-1)
        real_labels = torch.ones_like(disc_real) * 0.9  # label smoothing
        loss_real = criterion(disc_real, real_labels)

        disc_fake = disc(fake.detach()).reshape(-1)
        fake_labels = torch.zeros_like(disc_fake)
        loss_fake = criterion(disc_fake, fake_labels)

        loss_disc = (loss_real + loss_fake) / 2

        opt_disc.zero_grad()
        loss_disc.backward()
        opt_disc.step()

        # -----------------
        # Train Generator (1st time)
        # -----------------
        output = disc(fake).reshape(-1)
        loss_gen = criterion(output, torch.ones_like(output))

        opt_gen.zero_grad()
        loss_gen.backward()
        opt_gen.step()

        # -----------------
        # Train Generator (2nd time)
        # -----------------
        noise2 = torch.randn(cur_batch_size, z_dim, 1, 1).to(device)
        fake2 = gen(noise2)
        output2 = disc(fake2).reshape(-1)
        loss_gen2 = criterion(output2, torch.ones_like(output2))

        opt_gen.zero_grad()
        loss_gen2.backward()
        opt_gen.step()

        # Save losses
        g_losses.append(loss_gen.item())
        d_losses.append(loss_disc.item())

        # Print progress
        if batch_idx % 20 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] "
                  f"Batch {batch_idx}/{len(loader)} "
                  f"Loss D: {loss_disc:.4f}, "
                  f"Loss G: {loss_gen:.4f}")

    # -----------------------------
    # Save Generated Images
    # -----------------------------
    with torch.no_grad():
        noise = torch.randn(64, z_dim, 1, 1).to(device)
        fake = gen(noise)
        vutils.save_image(fake, f"generated_epoch_{epoch+1}.png", normalize=True)

# -----------------------------
# Save Models
# -----------------------------
torch.save(gen.state_dict(), "generator.pth")
torch.save(disc.state_dict(), "discriminator.pth")

# -----------------------------
# Save Loss Graph
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(g_losses, label="Generator Loss")
plt.plot(d_losses, label="Discriminator Loss")
plt.legend()
plt.title("Training Losses")
plt.savefig("loss_graph.png")

print("Training Finished.")
print("Models saved.")
