# Credit Card Fraud Detection with Homomorphic Encryption - Web Dashboard

This project demonstrates privacy-preserving machine learning using homomorphic encryption for credit card fraud detection, featuring a modern web-based dashboard for parameter configuration and performance analysis. The implementation uses TenSEAL (Microsoft SEAL for Python) to perform encrypted computations while maintaining data confidentiality.

## 🌟 Features

- **🌐 Interactive Web Dashboard**: Modern UI for configuring parameters and viewing results
- **⚙️ Configurable Parameters**: Adjust all ML and encryption settings through the web interface
- **📊 Real-time Performance Comparison**: Live visualization of plaintext vs encrypted metrics
- **🔒 Homomorphic Encryption**: CKKS scheme for approximate homomorphic encryption
- **🤖 Credit Card Fraud Detection**: Logistic regression model for binary classification
- **🔍 Privacy Preservation**: Data remains encrypted during inference
- **📈 Comprehensive Analysis**: Encryption throughput, fidelity, and accuracy metrics
- **📱 Responsive Design**: Works on desktop, tablet, and mobile devices

## 🚀 Quick Start

### Web Application (Recommended)

1. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure Dataset is Available**:

   - Place `creditcard.csv` in the project root directory
   - Download from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud) if needed

3. **Run the Web Application**:

   ```bash
   python app.py
   ```

4. **Open Your Browser**:
   Navigate to `http://localhost:5000`

5. **Configure and Run**:
   - Adjust parameters in the configuration panel
   - Click "Run Experiment" to see results
   - View performance comparisons in real-time

### Command Line Interface

For traditional command-line usage:

```bash
python main.py
```

## 🎛️ Configuration Options

### Dataset & Model Parameters

- **Plaintext Sample Limit**: Number of samples for training (1,000 - 100,000)
- **Test Size**: Fraction of data for testing (0.1 - 0.5)
- **Max Iterations**: Maximum training iterations (100 - 2,000)
- **Class Weight**: Balancing strategy ('balanced' or None)
- **Solver**: Optimization algorithm (lbfgs, liblinear, sag, saga)

### Homomorphic Encryption Settings

- **Polynomial Modulus Degree**: Security/performance trade-off (4096, 8192, 16384)
- **Coefficient Modulus Bit Sizes**: Array of bit sizes for coefficient modulus chain
- **Scale**: CKKS scaling factor (2^20 to 2^50)
- **Encrypted Sample Limit**: Samples for encrypted inference (50 - 2,000)

## 📊 Dashboard Sections

### Configuration Panel

Interactive forms for adjusting all parameters with real-time validation and tooltips.

### Results Dashboard

- **Status Indicators**: Real-time progress with visual feedback
- **Dataset Information**: Sample counts and feature dimensions
- **Plaintext Performance**: Baseline ML metrics (accuracy, precision, recall, F1)
- **Encryption Performance**: Throughput rates and fidelity analysis
- **Encrypted Inference**: Privacy-preserving ML results
- **Side-by-side Comparison**: Direct performance comparison table

## 📈 Performance Metrics

### Classification Metrics

- **Accuracy**: Overall classification correctness
- **Precision**: True positive rate among positive predictions
- **Recall**: True positive rate among actual positives
- **F1-Score**: Harmonic mean of precision and recall

### Encryption Metrics

- **Encryption/Decryption Rate**: Samples processed per second
- **Mean Absolute Error**: Average reconstruction error
- **Maximum Absolute Error**: Worst-case reconstruction error
- **Probability Difference**: Divergence between plain and encrypted predictions

## 🏗️ Technical Architecture

### Backend (Flask)

- **ConfigurableMLExperiment**: Main experiment orchestrator
- **REST API**: `/run_experiment` endpoint for AJAX calls
- **Error Handling**: Comprehensive exception management with detailed feedback

### Frontend (HTML/CSS/JavaScript)

- **Responsive Design**: Modern CSS Grid and Flexbox layout
- **Interactive Forms**: Dynamic validation and parameter adjustment
- **Real-time Updates**: AJAX-based experiment execution
- **Progressive Enhancement**: Works without JavaScript for basic functionality

### Core ML Pipeline

- **Data Loading**: CSV parsing with pandas
- **Preprocessing**: StandardScaler normalization
- **Training**: Scikit-learn LogisticRegression
- **Encrypted Inference**: TenSEAL CKKS homomorphic operations

## 📁 Project Structure

```
├── app.py                          # Flask web application
├── main.py                         # Command-line interface
├── homomorphic_encryption.py       # CKKS encryption processor
├── requirements.txt                # Python dependencies
├── templates/
│   └── index.html                  # Web dashboard UI
└── creditcard.csv                  # Dataset (not included)
```

## 🔧 Installation & Setup

1. **Clone the Repository**:

   ```bash
   git clone <repository-url>
   cd ntcproject
   ```

2. **Set up Virtual Environment** (recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Download Dataset**:

   - Download `creditcard.csv` from Kaggle
   - Place in project root directory

5. **Run Application**:
   ```bash
   python app.py
   ```

## 🔒 Security & Privacy

This project demonstrates homomorphic encryption principles where:

- **Data Confidentiality**: Original data never leaves encrypted form during processing
- **Computational Privacy**: Mathematical operations performed on encrypted values
- **Approximate Results**: CKKS scheme provides approximate floating-point arithmetic
- **Configurable Security**: Polynomial degree determines security level vs performance

## 🛠️ Dependencies

### Core Libraries

- **pandas (2.3.2)**: Data manipulation and analysis
- **numpy (2.3.3)**: Numerical computing foundation
- **scikit-learn (1.7.2)**: Machine learning algorithms
- **tenseal (0.3.16)**: Homomorphic encryption library

### Web Framework

- **flask (3.1.2)**: Web application framework
- **flask-cors (6.0.1)**: Cross-origin resource sharing

## 🚨 Performance Notes

- **Encryption Operations**: Computationally intensive; expect slower performance vs plaintext
- **Memory Usage**: Large polynomial degrees require significant RAM
- **Sample Limits**: UI includes reasonable defaults to balance accuracy vs speed
- **Security vs Performance**: Higher polynomial degrees provide better security but slower operations

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is for educational and research purposes. Please ensure compliance with relevant data privacy regulations when using with real financial data.

## 🙋‍♂️ Support

For questions or issues:

1. Check the console logs in your browser's developer tools
2. Verify dataset format and location
3. Ensure all dependencies are properly installed
4. Review the performance notes for optimal parameter settings

---

**Note**: This implementation is for educational purposes. Production deployments should include additional security hardening, input validation, and performance optimizations.
