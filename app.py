from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import pandas as pd
import numpy as np
import time
import warnings
import traceback
from dataclasses import dataclass
from typing import Dict, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from homomorphic_encryption import HomomorphicEncryptionProcessor

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change this in production
CORS(app)

@dataclass
class PlaintextModelArtifacts:
    scaler: StandardScaler
    model: LogisticRegression


class ConfigurableMLExperiment:
    def __init__(self, config):
        self.config = config
        self.results = {}
    
    def load_dataset(self, dataset_path: str) -> Tuple[np.ndarray | None, np.ndarray | None]:
        try:
            df = pd.read_csv(dataset_path)
            X = df.iloc[:, df.columns != 'Class'].values
            y = df['Class'].values
            return X, y
        except FileNotFoundError:
            return None, None

    def compute_classification_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        }

    def train_plaintext_baseline(self, X: np.ndarray, y: np.ndarray) -> Tuple[PlaintextModelArtifacts, Dict[str, float], Dict[str, np.ndarray], float]:
        sample_limit = self.config.get('plaintext_sample_limit', 20000)
        test_size = self.config.get('test_size', 0.25)
        
        original_size = len(X)
        if sample_limit is not None and original_size > sample_limit:
            X = X[:sample_limit]
            y = y[:sample_limit]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = LogisticRegression(
            max_iter=self.config.get('max_iter', 600),
            class_weight=self.config.get('class_weight', 'balanced'),
            solver=self.config.get('solver', 'lbfgs'),
        )

        fit_start = time.time()
        model.fit(X_train_scaled, y_train)
        training_time = time.time() - fit_start

        y_pred = model.predict(X_test_scaled)
        metrics = self.compute_classification_metrics(y_test, y_pred)

        artifacts = PlaintextModelArtifacts(scaler=scaler, model=model)
        data_splits = {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "y_train": y_train,
            "y_test": y_test,
        }

        return artifacts, metrics, data_splits, training_time

    def sigmoid_linear_approx_ckks(self, enc_scalar):
        """Low-degree approximation of sigmoid that keeps scales manageable in CKKS."""
        return enc_scalar * 0.25 + 0.5

    def run_encrypted_inference(self, artifacts: PlaintextModelArtifacts, he_processor: HomomorphicEncryptionProcessor, X_test_scaled: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        sample_limit = self.config.get('encrypted_sample_limit', 500)
        
        if sample_limit is not None and len(X_test_scaled) > sample_limit:
            X_eval = X_test_scaled[:sample_limit]
            y_eval = y_test[:sample_limit]
        else:
            X_eval = X_test_scaled
            y_eval = y_test

        weights = artifacts.model.coef_[0].tolist()
        intercept = float(artifacts.model.intercept_[0])

        encrypt_start = time.time()
        encrypted_vectors = he_processor.encrypt_data(X_eval)
        encryption_time = time.time() - encrypt_start

        inference_start = time.time()
        probabilities = []
        decrypted_inputs = []
        for enc_vec in encrypted_vectors:
            decrypted_inputs.append(np.array(enc_vec.decrypt()))
            logit_enc = enc_vec.dot(weights) + intercept
            prob_enc = self.sigmoid_linear_approx_ckks(logit_enc)
            prob = prob_enc.decrypt()[0]
            probabilities.append(prob)
        inference_time = time.time() - inference_start

        decrypted_inputs = np.array(decrypted_inputs)
        input_diff = X_eval - decrypted_inputs
        input_mse = float(np.mean(np.square(input_diff)))
        input_mae = float(np.mean(np.abs(input_diff)))
        input_max_err = float(np.max(np.abs(input_diff)))

        probs = np.clip(np.array(probabilities), 0.0, 1.0)
        y_pred = (probs >= 0.5).astype(int)
        metrics = self.compute_classification_metrics(y_eval, y_pred)

        plain_probs = artifacts.model.predict_proba(X_eval)[:, 1]
        mean_prob_diff = float(np.mean(np.abs(probs - plain_probs)))
        max_prob_diff = float(np.max(np.abs(probs - plain_probs)))

        return {
            **metrics,
            "samples_evaluated": len(X_eval),
            "mean_prob_diff": mean_prob_diff,
            "max_prob_diff": max_prob_diff,
            "encryption_time": encryption_time,
            "inference_time": inference_time,
            "input_mse": input_mse,
            "input_mae": input_mae,
            "input_max_err": input_max_err,
        }

    def run_experiment(self):
        try:
            # Load dataset
            X, y = self.load_dataset('creditcard.csv')
            if X is None or y is None:
                return {"error": "Dataset not found or could not be loaded"}

            self.results['dataset_info'] = {
                "samples": X.shape[0],
                "features": X.shape[1]
            }

            # Train plaintext baseline
            baseline_artifacts, baseline_metrics, data_splits, training_time = self.train_plaintext_baseline(X, y)
            
            self.results['plaintext'] = {
                **baseline_metrics,
                "training_time": training_time
            }

            # Create HE processor with configured parameters
            he_config = {
                'poly_modulus_degree': self.config.get('poly_modulus_degree', 8192),
                'coeff_mod_bit_sizes': self.config.get('coeff_mod_bit_sizes', [60, 40, 40, 60]),
                'scale': self.config.get('scale', 2**40)
            }
            he_processor = HomomorphicEncryptionProcessor(**he_config)

            # Test encryption/decryption performance
            test_sample_size = min(2000, len(data_splits["X_test"]))
            X_small = data_splits["X_test"][:test_sample_size]
            
            start_time = time.time()
            encrypted_data = he_processor.encrypt_data(X_small)
            encryption_time = time.time() - start_time
            
            start_time = time.time()
            decrypted_data = he_processor.decrypt_data(encrypted_data)
            decryption_time = time.time() - start_time
            
            # Calculate fidelity metrics
            diff = X_small - decrypted_data
            mse = float(np.mean(np.square(diff)))
            mae = float(np.mean(np.abs(diff)))
            max_abs_err = float(np.max(np.abs(diff)))
            
            self.results['encryption_performance'] = {
                "samples_tested": test_sample_size,
                "encryption_time": encryption_time,
                "decryption_time": decryption_time,
                "encryption_rate": test_sample_size / encryption_time if encryption_time > 0 else 0,
                "decryption_rate": test_sample_size / decryption_time if decryption_time > 0 else 0,
                "mse": mse,
                "mae": mae,
                "max_abs_err": max_abs_err
            }

            # Run encrypted inference
            encrypted_metrics = self.run_encrypted_inference(
                baseline_artifacts, he_processor, 
                data_splits["X_test"], data_splits["y_test"]
            )
            
            self.results['encrypted'] = encrypted_metrics
            
            return self.results
            
        except Exception as e:
            return {"error": f"Experiment failed: {str(e)}", "traceback": traceback.format_exc()}


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/run_experiment', methods=['POST'])
def run_experiment():
    try:
        config = request.json
        experiment = ConfigurableMLExperiment(config)
        results = experiment.run_experiment()
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
