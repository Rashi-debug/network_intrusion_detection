# Network Intrusion Detection System

A machine learning-based network intrusion detection system built with Streamlit and XGBoost. The system analyzes network traffic patterns to detect potential cyber attacks and security threats in real-time.

## Features

- **Real-time Analysis**: Analyze individual network connections for potential threats
- **Batch Processing**: Upload and analyze multiple connections simultaneously
- **Advanced Detection**: Identifies various types of attacks including:
  - DoS (Denial of Service)
  - Port Scanning
  - Data Exfiltration
  - Suspicious Protocol Behavior
- **Visual Analytics**: Interactive dashboards showing:
  - Attack probability scores
  - Connection patterns
  - Attack type distribution
  - Performance metrics

## Model Performance

- **Accuracy**: 80.0%
- **Detection Rate**: 97.0%
- **False Positive Rate**: 30.0%
- **F1-Score**: 0.81

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/network-intrusion-detection.git
cd network-intrusion-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the Streamlit app:
```bash
streamlit run src/app.py
```

2. Use the interface to:
   - Analyze individual network connections
   - Upload CSV files for batch analysis
   - View detailed attack analysis and statistics

### Single Connection Analysis
Enter connection details including:
- Protocol type
- Service
- Duration
- Bytes transferred
- Connection count

### Batch Analysis
Upload a CSV file containing multiple connections with the required features.

## Project Structure

```
├── src/
│   ├── app.py              # Main Streamlit application
│   ├── train_arff.py       # Model training script
│   └── utils.py            # Utility functions
├── models_arff/            # Trained model files
├── requirements.txt        # Project dependencies
└── test_connections.csv    # Sample test data
```

## Model Training

To train a new model:
```bash
python src/train_arff.py
```

## Requirements

- Python 3.8+
- Streamlit
- XGBoost
- Pandas
- NumPy
- Scikit-learn
- Plotly

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Dataset: KDD Cup 1999 Data
- Built with Streamlit and XGBoost 