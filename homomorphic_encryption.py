import numpy as np
import tenseal as ts


class HomomorphicEncryptionProcessor:

    def __init__(self, poly_modulus_degree: int = 8192, coeff_mod_bit_sizes: list[int] = [60, 40, 40, 60], scale: float = 2**40):
        print(f"Initializing CKKS context with:")
        print(f"  - Polynomial modulus degree: {poly_modulus_degree}")
        print(f"  - Coefficient modulus bit sizes: {coeff_mod_bit_sizes}")
        print(f"  - Scale: {scale}")
        
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes
        )
        self.context.generate_galois_keys()
        self.context.global_scale = scale
    

    def encrypt_data(self, data: np.ndarray, batch_size: int = 1000) -> np.ndarray:
        print("Encrypting data using CKKS scheme...")
        encrypted_data = []
        for i in range(0, len(data), batch_size):
            batch_slice = data[i:i+batch_size]
            # Encrypt each row in the batch
            for vec in batch_slice:
                encrypted_vec = ts.ckks_vector(self.context, vec.tolist())
                encrypted_data.append(encrypted_vec)
        print(f"Data encryption complete. {len(encrypted_data)} encrypted samples created.")
        return np.array(encrypted_data, dtype=object)
    
    def decrypt_data(self, encrypted_vector: np.ndarray, batch: int = 1000) -> np.ndarray:
        print("Decrypting data using CKKS scheme...")
        decrypted_data = []
        for i in range(0, len(encrypted_vector), batch):
            batch_slice = encrypted_vector[i:i+batch]
            # Decrypt each vector in the batch
            for enc_vec in batch_slice:
                decrypted_data.append(np.array(enc_vec.decrypt()))
        print(f"Data decryption complete. {len(decrypted_data)} samples decrypted.")
        return np.array(decrypted_data)
