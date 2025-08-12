import os
import numpy as np

# Define the data directory
data_dir = 'data'
os.makedirs(data_dir, exist_ok=True)


def preprocess_data():
    raw_data_path = os.path.join(data_dir, 'raw_data.npy')
    processed_data_path = os.path.join(data_dir, 'processed_data.npy')

    if os.path.exists(raw_data_path):
        data = np.load(raw_data_path)
        print(f"Loaded raw data from {raw_data_path}")
    else:
        # Generate dummy raw data if not present
        data = np.random.randn(1000, 10)
        np.save(raw_data_path, data)
        print(f"Dummy raw data generated and saved to {raw_data_path}")

    # Simple preprocessing: normalization (zero mean, unit variance)
    data_mean = np.mean(data, axis=0)
    data_std = np.std(data, axis=0) + 1e-8
    data_norm = (data - data_mean) / data_std
    np.save(processed_data_path, data_norm)
    print(f"Processed data saved to {processed_data_path}")


if __name__ == '__main__':
    preprocess_data()
