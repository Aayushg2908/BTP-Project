import pandas as pd
import numpy as np
import time
import warnings
from homomorphic_encryption import HomomorphicEncryptionProcessor
import pandas as pd

warnings.filterwarnings('ignore')

def load_dataset(dataset_path: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    try:
        df = pd.read_csv(dataset_path)
        print(f"Dataset shape: {df.shape}")
        
        X = df.iloc[:, df.columns != 'Class'].values
        y = df['Class'].values

        return X, y
    except FileNotFoundError:
        print("Dataset file not found.")
    return None, None

def main():
    print("=== Credit Card Fraud Detection with Homomorphic Encryption ===\n")

    dataset_path = 'creditcard.csv'
    X, y = load_dataset(dataset_path)
    
    if (X is None or y is None):
        print("Exiting due to missing dataset.")
        return
    
    print(f"\nDataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    
    he_processor = HomomorphicEncryptionProcessor()
    
    X_small = X[:5000]
    sample_count = len(X_small)
    
    print("First 5 samples:\n", X_small[:5])
    
    start_time = time.time()
    encrypted_data = he_processor.encrypt_data(X_small)
    encryption_time = time.time() - start_time
    encryption_rate = sample_count / encryption_time if encryption_time else float('inf')
    print("First 5 encrypted vectors:\n", encrypted_data[:5])
    print(f"Encryption completed in {encryption_time:.2f} seconds")
    print(f"Encryption throughput: {encryption_rate:.2f} samples/sec")
    if len(encrypted_data) != sample_count:
        print(f"WARNING: Expected {sample_count} encrypted samples but got {len(encrypted_data)}")

    start_time = time.time()
    decrypted_data = he_processor.decrypt_data(encrypted_data)
    decryption_time = time.time() - start_time
    decryption_rate = sample_count / decryption_time if decryption_time else float('inf')
    print("First 5 decrypted samples:\n", decrypted_data[:5])
    print(f"Decryption completed in {decryption_time:.2f} seconds")
    print(f"Decryption throughput: {decryption_rate:.2f} samples/sec")

    if decrypted_data.shape != X_small.shape:
        print(
            f"WARNING: Shape mismatch between original {X_small.shape} and decrypted {decrypted_data.shape} data"
        )
    else:
        diff = X_small - decrypted_data
        mse = np.mean(np.square(diff))
        mae = np.mean(np.abs(diff))
        max_abs_err = np.max(np.abs(diff))
        allclose = np.allclose(X_small, decrypted_data, atol=1e-3)

        print("\nDecryption fidelity metrics:")
        print(f"  Mean squared error      : {mse:.6e}")
        print(f"  Mean absolute error     : {mae:.6e}")
        print(f"  Max absolute error      : {max_abs_err:.6e}")
        print(f"  Values match (atol=1e-3): {'Yes' if allclose else 'No'}")

if __name__ == "__main__":
    main()