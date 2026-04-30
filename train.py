import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.utils import save_image
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import matplotlib.pyplot as plt

gen_losses = []
critic_losses = []
gp_losses = []

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- DATASET ----------------
class SketchDataset(torch.utils.data.Dataset):
    def __init__(self, sketch_dir, real_dir, transform):
        self.sketch = sorted(os.listdir(sketch_dir))
        self.real = sorted(os.listdir(real_dir))
        self.sketch_dir = sketch_dir
        self.real_dir = real_dir
        self.transform = transform

    def __getitem__(self, idx):
        s = Image.open(os.path.join(self.sketch_dir, self.sketch[idx])).convert("RGB")
        r = Image.open(os.path.join(self.real_dir, self.real[idx])).convert("RGB")

        return self.transform(s), self.transform(r)

    def __len__(self):
        return len(self.sketch)

# ---------------- TRANSFORMS ----------------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])
])

# ---------------- GENERATOR ----------------
class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        def down(in_c, out_c, norm=True):
            layers = [nn.Conv2d(in_c, out_c, 4, 2, 1)]
            if norm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2))
            return nn.Sequential(*layers)

        def up(in_c, out_c, dropout=False):
            layers = [
                nn.ConvTranspose2d(in_c, out_c, 4, 2, 1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            ]
            if dropout:
                layers.append(nn.Dropout(0.5))
            return nn.Sequential(*layers)

        # Encoder
        self.d1 = down(3, 64, False)
        self.d2 = down(64, 128)
        self.d3 = down(128, 256)
        self.d4 = down(256, 512)
        self.d5 = down(512, 512)

        # Decoder
        self.u1 = up(512, 512, True)
        self.u2 = up(1024, 256)
        self.u3 = up(512, 128)
        self.u4 = up(256, 64)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, 3, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)

        u1 = self.u1(d5)
        u2 = self.u2(torch.cat([u1, d4], dim=1))
        u3 = self.u3(torch.cat([u2, d3], dim=1))
        u4 = self.u4(torch.cat([u3, d2], dim=1))

        return self.final(torch.cat([u4, d1], dim=1))
    
# ---------------- CRITIC ----------------
class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(6, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 1, 4, 1, 1)   # 👈 PATCH OUTPUT
        )

    def forward(self, x, y):
        return self.model(torch.cat([x, y], dim=1))

# ---------------- GRADIENT PENALTY ----------------
def gradient_penalty(critic, real, fake, condition):
    batch_size = real.size(0)
    epsilon = torch.rand(batch_size, 1, 1, 1).to(device)

    interpolated = epsilon * real + (1 - epsilon) * fake
    interpolated.requires_grad_(True)

    mixed_scores = critic(condition, interpolated)

    gradient = torch.autograd.grad(
        inputs=interpolated,
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True
    )[0]

    gradient = gradient.view(batch_size, -1)
    return torch.mean((gradient.norm(2, dim=1) - 1) ** 2)

# ---------------- SETUP ----------------
gen = Generator().to(device)
critic = Critic().to(device)

opt_gen = optim.Adam(gen.parameters(), lr=5e-5, betas=(0.0, 0.9))
opt_critic = optim.Adam(critic.parameters(), lr=5e-5, betas=(0.0, 0.9))

l1 = nn.L1Loss()
lambda_l1 = 60

dataset = SketchDataset("data/train/sketch", "data/train/real", transform)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

os.makedirs("outputs", exist_ok=True)


print("Dataset size:", len(dataset))
print("Batches:", len(loader))

# ---------------- TRAIN ----------------
lambda_gp = 1
n_critic = 2
num_epochs = 60
for epoch in range(num_epochs):
    epoch_g = []
    epoch_c = []
    epoch_gp = []
    for sketch, real in loader:
        sketch, real = sketch.to(device), real.to(device)

        # -------- Train Critic --------

        for _ in range(n_critic):
            fake = gen(sketch)
            critic_real = critic(sketch, real)
            critic_fake = critic(sketch, fake)

            gp = gradient_penalty(critic, real, fake.detach(), sketch)

            loss_c = -(torch.mean(critic_real) - torch.mean(critic_fake)) + lambda_gp * gp

            opt_critic.zero_grad()
            loss_c.backward()
            opt_critic.step()

        # -------- Train Generator --------
        fake = gen(sketch)
        critic_fake = critic(sketch, fake).reshape(-1)

        loss_g = -torch.mean(critic_fake) + lambda_l1 * l1(fake, real)

        opt_gen.zero_grad()
        loss_g.backward()
        opt_gen.step()

        epoch_g.append(loss_g.item())
        epoch_c.append(loss_c.item())
        epoch_gp.append(gp.item())

    gen_losses.append(sum(epoch_g)/len(epoch_g))
    critic_losses.append(sum(epoch_c)/len(epoch_c))
    gp_losses.append(sum(epoch_gp)/len(epoch_gp))
    print(f"Epoch {epoch+1} | C: {critic_losses[-1]:.3f} | G: {gen_losses[-1]:.3f}")

    save_image(
        (torch.cat([sketch[:4], fake[:4], real[:4]], dim=0) + 1) / 2,
        f"outputs/epoch_{epoch+1}.png"
    )
# ----------- PLOT LOSSES -----------

plt.figure()
plt.plot(gen_losses, label="Generator Loss")
plt.plot(critic_losses, label="Critic Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("WGAN-GP Training Curves (Maps Dataset)")
plt.legend()
plt.savefig("outputs/loss_curve.png")
plt.show()

# ----------- GRADIENT PENALTY -----------

plt.figure()
plt.plot(gp_losses, label="Gradient Penalty")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Gradient Penalty Over Training")
plt.legend()
plt.savefig("outputs/gp_curve.png")
plt.show()