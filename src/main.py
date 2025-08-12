# File: src/main.py

import os
import argparse
import sys
import subprocess
import time

# Ensure necessary directories exist
for d in ['.research/iteration1/images', 'config', 'data', 'models']:
    os.makedirs(d, exist_ok=True)

from preprocess import preprocess_data
from train import train_model
from evaluate import evaluate_model


def run_experiment(args):
    # Preprocess data
    print('Running data preprocessing step...')
    preprocess_data()
    
    # Train model
    print('Starting model training...')
    train_model(epochs=args.epochs, learning_rate=args.lr, device=args.device)
    
    # Evaluate model
    print('Starting model evaluation...')
    evaluate_model(device=args.device)
    
    print('Experiment completed successfully!')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AutoCoDA-XL Experimental Runner')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--device', default='cpu', help='Device to use: cpu or cuda')
    parser.add_argument('--quick-test', action='store_true', help='Run in quick-test mode (short training and eval)')
    args = parser.parse_args()

    if args.quick_test:
        print('Running quick test mode...')
        # In quick test mode, override epochs and reduce waiting times (e.g., use 1 epoch)
        args.epochs = 1
        start = time.time()
        run_experiment(args)
        print(f'Quick test finished in {time.time()-start:.2f} seconds.')
        sys.exit(0)

    run_experiment(args)
