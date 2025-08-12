# File: src/preprocess.py

import os
import json
import pandas as pd


def preprocess_data():
    print('Starting data preprocessing...')
    # For demonstration, we simulate preprocessing by generating synthetic prompts data
    prompts = [f'Test prompt number {i}' for i in range(1, 101)]
    data_dict = {'id': list(range(1, 101)), 'prompt': prompts}
    df = pd.DataFrame(data_dict)

    # Save the preprocessed data
    os.makedirs('data', exist_ok=True)
    output_file = os.path.join('data', 'preprocessed_prompts.csv')
    df.to_csv(output_file, index=False)
    print(f'Preprocessed data saved to {output_file}')


if __name__ == '__main__':
    preprocess_data()
