import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure required directories exist
model_dir = os.path.join('models')
os.makedirs(model_dir, exist_ok=True)
image_dir = os.path.join('.research', 'iteration1', 'images')
os.makedirs(image_dir, exist_ok=True)

class TinyUNet(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=128):
        super(TinyUNet, self).__init__()
        self.f = nn.Sequential(
            nn.Linear(obs_dim + 1 + act_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim)
        )

    def forward(self, x_t, t, s):
        # t is expected to be a tensor of shape (batch, ) and we add an extra dimension
        if t.dim() == 1:
            t = t.unsqueeze(-1).float()
        inp = torch.cat([x_t, t, s], dim=-1)
        return self.f(inp)

class MLP(nn.Module):
    def __init__(self, inp, out, hidden=256):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(inp, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, out)
        )
    def forward(self, x):
        return self.net(x)

class ConsistencyDistiller(nn.Module):
    def __init__(self, obs_dim, act_dim, lr=3e-4, timewarp_k=3, device='cpu'):
        super(ConsistencyDistiller, self).__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device
        self.f = TinyUNet(obs_dim, act_dim).to(device)
        self.q_net = MLP(obs_dim + act_dim, 1).to(device)
        self.cbf_net = MLP(obs_dim + act_dim, 1).to(device)
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        self.timewarp_k = timewarp_k

    def forward(self, x_t, t, s):
        return self.f(x_t, t, s)
    
    def train_loop(self, steps=1024, batch_size=256):
        losses = []
        for _ in range(steps):
            s = torch.randn(batch_size, self.obs_dim, device=self.device)
            a0 = torch.tanh(torch.randn(batch_size, self.act_dim, device=self.device))
            t = torch.randint(0, self.timewarp_k, (batch_size,), device=self.device)
            noise = torch.randn_like(a0) * (1 + t.float().unsqueeze(-1))
            x_t = a0 + noise
            pred_a0 = self.forward(x_t, t, s)
            # Consistency loss
            l_cons = F.mse_loss(pred_a0, a0)
            # Value guidance using dummy q_net
            q_val = self.q_net(torch.cat([s, pred_a0], dim=-1)).mean()
            # Safety guidance using dummy cbf_net
            cbf_val = F.relu(self.cbf_net(torch.cat([s, pred_a0], dim=-1))).mean()
            loss = l_cons - 0.1 * q_val + 0.2 * cbf_val
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())
        return losses


def plot_metric(values, title, ylabel, filename):
    plt.figure(figsize=(4, 3))
    plt.plot(values)
    plt.title(title)
    plt.xlabel('Steps')
    plt.ylabel(ylabel)
    plt.tight_layout()
    pdf_path = os.path.join(image_dir, filename + '.pdf')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f"[plot] Training plot saved to {pdf_path}")


def train_model():
    # Dummy configuration parameters
    obs_dim = 4
    act_dim = 2
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = ConsistencyDistiller(obs_dim, act_dim, device=device)
    print('Starting training of ConsistencyDistiller...')
    losses = model.train_loop(steps=1024, batch_size=256)
    plot_metric(losses, 'Training Loss (toy)', 'Loss', 'training_loss')

    model_path = os.path.join(model_dir, 'distiller_model.pt')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")


if __name__ == '__main__':
    train_model()
