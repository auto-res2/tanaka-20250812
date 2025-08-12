# File: src/train.py

import os
import time
import torch
import torch.nn as nn

# Dummy model: A simple linear layer simulating the 30k-parameter controller
class AutoCoDAController(nn.Module):
    def __init__(self, input_size=10, hidden_size=30):
        super(AutoCoDAController, self).__init__()
        self.fc = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        return self.fc(x)


def train_model(epochs=5, learning_rate=0.001, device='cpu'):
    print('Starting training AutoCoDA-XL controller on device:', device)

    # Create model, loss, optimizer
    model = AutoCoDAController(input_size=10, hidden_size=30).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Dummy training data
    inputs = torch.randn(100, 10).to(device)
    targets = torch.randn(100, 30).to(device)

    model.train()
    for epoch in range(1, epochs+1):
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        print(f'Epoch {epoch}/{epochs} - Loss: {loss.item():.4f}')
        time.sleep(0.5)  # simulate training time

    # Save the dummy model
    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', 'autocoda_controller.pt')
    torch.save(model.state_dict(), model_path)
    print(f'Model saved to {model_path}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Train AutoCoDA-XL controller')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--device', default='cpu', help='Device to use: cpu or cuda')
    args = parser.parse_args()
    train_model(epochs=args.epochs, learning_rate=args.lr, device=args.device)
