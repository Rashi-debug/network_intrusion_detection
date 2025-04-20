import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score

# Set page config
st.set_page_config(
    page_title="Network Intrusion Detection",
    page_icon="🔒",
    layout="wide"
)

# Constants
NUMERICAL_FEATURES = [
    'duration', 'src_bytes', 'dst_bytes', 'wrong_fragment', 'urgent',
    'hot', 'num_failed_logins', 'num_compromised', 'root_shell',
    'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'count', 'srv_count',
    'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate'
]

CATEGORICAL_FEATURES = [
    'protocol_type', 'service', 'flag', 'land', 'logged_in',
    'is_host_login', 'is_guest_login'
]

@st.cache_resource
def load_model():
    """Load the trained model and preprocessors."""
    try:
        models_dir = Path("models_arff")
        if not models_dir.exists():
            raise FileNotFoundError("Models directory not found. Please train the model first.")
        
        # Get all model files
        model_files = list(models_dir.glob("model_arff_*.json"))
        if not model_files:
            raise FileNotFoundError("No model files found. Please train the model first.")
        
        # Get the latest model file
        latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
        # Extract timestamp from the full filename
        timestamp = '_'.join(latest_model.stem.split('_')[2:])  # Get everything after 'model_arff_'
        
        # Check if all required files exist
        encoder_file = models_dir / f"encoders_arff_{timestamp}.joblib"
        scaler_file = models_dir / f"scaler_arff_{timestamp}.joblib"
        
        if not encoder_file.exists():
            raise FileNotFoundError(f"Encoder file not found: {encoder_file}")
        if not scaler_file.exists():
            raise FileNotFoundError(f"Scaler file not found: {scaler_file}")
        
        # Load all components
        model = xgb.XGBClassifier()
        model.load_model(str(latest_model))
        encoders = joblib.load(encoder_file)
        scaler = joblib.load(scaler_file)
        
        # Load evaluation report if it exists
        eval_report_file = models_dir / f"evaluation_report_arff_{timestamp}.txt"
        metrics = {'accuracy': None, 'precision': None, 'recall': None}
        if eval_report_file.exists():
            try:
                with open(eval_report_file, 'r') as f:
                    report = f.read()
                    lines = report.strip().split('\n')
                    
                    # Find the accuracy line
                    for line in lines:
                        if 'accuracy' in line and not line.startswith('   macro'):
                            parts = line.strip().split()
                            if len(parts) >= 2:
                                try:
                                    metrics['accuracy'] = float(parts[-2])
                                except:
                                    continue
                    
                    # Find the attack class metrics (class 1)
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 4 and parts[0] == '1':
                            try:
                                metrics['precision'] = float(parts[1])
                                metrics['recall'] = float(parts[2])
                            except:
                                continue
                
                # Validate metrics
                if not all(v is not None and 0 <= v <= 1 for v in metrics.values()):
                    metrics = {'accuracy': None, 'precision': None, 'recall': None}
            except Exception as e:
                st.error(f"Error parsing evaluation report: {str(e)}")
                metrics = {'accuracy': None, 'precision': None, 'recall': None}
        
        st.success(f"Model loaded successfully! Using version from {timestamp}")
        
        # Display model performance metrics
        if metrics['accuracy'] is not None:
            st.info(f"Model Accuracy: {metrics['accuracy']:.1%}")
            
            # Add a progress bar for visual representation
            st.progress(float(metrics['accuracy']))
            
            # Add more detailed metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Detection Rate", f"{metrics['recall']:.1%}")  # Using recall as detection rate
            with col2:
                false_positive_rate = 1 - metrics['precision']  # Using precision for FPR calculation
                st.metric("False Positive Rate", f"{false_positive_rate:.1%}")
            with col3:
                # Determine confidence based on F1-score (average of precision and recall)
                f1_score = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall'])
                confidence = "High" if f1_score >= 0.85 else "Medium" if f1_score >= 0.75 else "Low"
                st.metric("Model Confidence", confidence)
        else:
            st.warning("Model accuracy information not available. Please retrain the model using train_arff.py")

        return model, encoders, scaler
        
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.info("Please make sure you have trained the model first using train_arff.py")
        st.stop()

def preprocess_input(data, encoders, scaler, is_single=True):
    """Preprocess input data using the trained preprocessors."""
    if is_single:
        # Convert single input to DataFrame
        data = pd.DataFrame([data])
    
    # Create a copy to avoid modifying the original data
    X = data.copy()
    
    # Handle categorical features
    for column in CATEGORICAL_FEATURES:
        if column in encoders:
            X[column] = encoders[column].transform(X[column])
    
    # Handle numerical features
    X[NUMERICAL_FEATURES] = scaler.transform(X[NUMERICAL_FEATURES].astype('float32'))
    
    return X

def predict_connection(model, encoders, scaler, input_data):
    """Make prediction for a single connection."""
    # Preprocess input
    X = preprocess_input(input_data, encoders, scaler)
    
    # Make prediction
    pred_proba = model.predict_proba(X)
    
    # Get class labels
    class_labels = encoders['label'].classes_
    
    # Get probability of normal vs attack
    normal_prob = float(pred_proba[0][0])  # Probability of class 0 (normal)
    attack_prob = float(1.0 - normal_prob)  # Combined probability of all attack classes
    
    # Determine prediction based on highest probability
    pred_binary = 0 if normal_prob > attack_prob else 1
    
    return pred_binary, [normal_prob, attack_prob], class_labels

def preprocess_batch_input(data, encoders, scaler):
    """Preprocess batch input data using the trained preprocessors."""
    # Create a copy to avoid modifying the original data
    X = data.copy()
    
    # Handle categorical features
    for column in CATEGORICAL_FEATURES:
        if column in encoders:
            X[column] = encoders[column].transform(X[column])
    
    # Handle numerical features
    X[NUMERICAL_FEATURES] = scaler.transform(X[NUMERICAL_FEATURES].astype('float32'))
    
    return X

def style_dataframe(df):
    """Apply styling to the results dataframe."""
    def highlight_attacks(row):
        is_attack = row['Status'] == '⚠️ Attack'
        return ['background-color: rgba(255, 0, 0, 0.1)' if is_attack else '' for _ in row]
    
    return df.style.apply(highlight_attacks, axis=1)

def determine_attack_type(row):
    """Determine the type of attack based on connection patterns."""
    if row['Status'] == '✅ Normal':
        return '-'
    
    # DoS (Denial of Service) patterns
    if (row['Connections'] > 50 or row['Service Count'] > 50) and row['Duration'] < 2:
        if row['Flag'] == 'S0':
            return 'SYN Flood DoS'
        elif row['Flag'] == 'REJ':
            return 'Connection Flood DoS'
        elif row['Service'] == 'http':
            return 'HTTP DoS'
        return 'DoS Attack'
    
    # Probe/Port Scan patterns
    if row['Source Bytes'] == 0 and row['Dest Bytes'] == 0:
        if row['Flag'] == 'S0':
            return 'Stealth Port Scan'
        elif row['Flag'] == 'REJ':
            return 'Port Scan with Rejection'
        elif row['Service'] == 'private':
            return 'Private Port Probe'
        return 'Network Probe'
    
    # R2L (Remote to Local) patterns
    if row['Service'] in ['ftp', 'ssh', 'telnet', 'smtp']:
        if row['Flag'] == 'RSTO':
            return 'Connection Abort R2L'
        elif row['Flag'] == 'S0' and row['Duration'] > 1:
            return 'Hanging Connection R2L'
        return 'R2L Attack'
    
    # U2R (User to Root) patterns
    if row['Service'] == 'private':
        if row['Flag'] == 'SF' and row['Duration'] > 5:
            return 'Privilege Escalation'
        return 'U2R Attack'
    
    # Buffer Overflow patterns
    if row['Source Bytes'] > 20000 or row['Dest Bytes'] > 20000:
        return 'Buffer Overflow Attempt'
    
    # Data Theft patterns
    if row['Source Bytes'] > row['Dest Bytes'] * 3:
        return 'Data Exfiltration'
    elif row['Dest Bytes'] > row['Source Bytes'] * 3:
        return 'Data Infiltration'
    
    # Suspicious Protocol Behavior
    if row['Protocol'] == 'icmp' and row['Connections'] > 10:
        return 'ICMP Flood'
    elif row['Protocol'] == 'udp' and row['Connections'] > 50:
        return 'UDP Flood'
    
    return 'Anomalous Traffic'

def main():
    st.title("🔒 Network Intrusion Detection System")
    st.write("Detect potential network intrusions using machine learning")
    
    try:
        # Load model and preprocessors
        model, encoders, scaler = load_model()
        
        # Create tabs for single and batch prediction
        tab1, tab2 = st.tabs(["Single Connection", "Batch Prediction"])
        
        with tab1:
            st.header("Single Connection Analysis")
            
            # Create form for input
            with st.form("connection_form"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    protocol = st.selectbox(
                        "Protocol Type",
                        options=['tcp', 'udp', 'icmp']
                    )
                    
                    service = st.selectbox(
                        "Service",
                        options=['http', 'private', 'domain_u', 'smtp', 'ftp_data', 'other']
                    )
                    
                    flag = st.selectbox(
                        "Flag",
                        options=['SF', 'S0', 'REJ', 'RSTO', 'RSTR', 'SH', 'S1', 'S2', 'S3', 'OTH', 'RSTOS0']
                    )
                
                with col2:
                    duration = st.number_input("Duration", min_value=0)
                    src_bytes = st.number_input("Source Bytes", min_value=0)
                    dst_bytes = st.number_input("Destination Bytes", min_value=0)
                
                with col3:
                    count = st.number_input("Connection Count", min_value=0)
                    srv_count = st.number_input("Service Count", min_value=0)
                    error_rate = st.slider("Error Rate", 0.0, 1.0, 0.0)
                
                # Create input data
                input_data = {
                    'duration': duration,
                    'protocol_type': protocol,
                    'service': service,
                    'flag': flag,
                    'src_bytes': src_bytes,
                    'dst_bytes': dst_bytes,
                    'land': 0,
                    'wrong_fragment': 0,
                    'urgent': 0,
                    'hot': 0,
                    'num_failed_logins': 0,
                    'logged_in': 0,
                    'num_compromised': 0,
                    'root_shell': 0,
                    'su_attempted': 0,
                    'num_root': 0,
                    'num_file_creations': 0,
                    'num_shells': 0,
                    'num_access_files': 0,
                    'num_outbound_cmds': 0,
                    'is_host_login': 0,
                    'is_guest_login': 0,
                    'count': count,
                    'srv_count': srv_count,
                    'serror_rate': error_rate,
                    'srv_serror_rate': error_rate,
                    'rerror_rate': error_rate,
                    'srv_rerror_rate': error_rate,
                    'same_srv_rate': 1.0,
                    'diff_srv_rate': 0.0,
                    'srv_diff_host_rate': 0.0,
                    'dst_host_count': count,
                    'dst_host_srv_count': srv_count,
                    'dst_host_same_srv_rate': 1.0,
                    'dst_host_diff_srv_rate': 0.0,
                    'dst_host_same_src_port_rate': 1.0,
                    'dst_host_srv_diff_host_rate': 0.0,
                    'dst_host_serror_rate': error_rate,
                    'dst_host_srv_serror_rate': error_rate,
                    'dst_host_rerror_rate': error_rate,
                    'dst_host_srv_rerror_rate': error_rate
                }
                
                submitted = st.form_submit_button("Analyze Connection")
                
                if submitted:
                    # Make prediction
                    pred_class, pred_proba, class_labels = predict_connection(
                        model, encoders, scaler, input_data
                    )
                    
                    # Display results
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Prediction Result")
                        if pred_class == 0:
                            st.markdown("<h3 style='color: green'>✅ Normal Traffic</h3>", unsafe_allow_html=True)
                            st.write(f"Confidence: {pred_proba[0]:.2%}")
                        else:
                            st.markdown("<h3 style='color: red'>⚠️ Attack Detected</h3>", unsafe_allow_html=True)
                            st.write(f"Confidence: {pred_proba[1]:.2%}")
                        
                        # Add explanation of the prediction
                        st.info(f"""
                        The model analyzed the connection and found:
                        - {pred_proba[0]:.1%} probability of normal traffic
                        - {pred_proba[1]:.1%} probability of attack
                        
                        The prediction is based on the higher probability.
                        """)
                        
                    with col2:
                        st.subheader("Confidence Scores")
                        fig = go.Figure(data=[
                            go.Bar(
                                x=['Normal', 'Attack'],
                                y=pred_proba,
                                marker_color=['green', 'red'],
                                text=[f"{p:.1%}" for p in pred_proba],
                                textposition='auto',
                            )
                        ])
                        fig.update_layout(
                            yaxis_title="Probability",
                            showlegend=False,
                            yaxis=dict(range=[0, 1]),  # Set y-axis range from 0 to 1
                            height=300  # Adjust height of the plot
                        )
                        st.plotly_chart(fig)
        
        with tab2:
            st.header("Batch Prediction")
            
            # File upload
            uploaded_file = st.file_uploader("Upload CSV file", type="csv")
            
            if uploaded_file is not None:
                try:
                    # Load and preprocess data
                    df = pd.read_csv(uploaded_file)
                    
                    # Check if required columns are present
                    missing_cols = set(NUMERICAL_FEATURES + CATEGORICAL_FEATURES) - set(df.columns)
                    if missing_cols:
                        st.error(f"Missing required columns: {', '.join(missing_cols)}")
                    else:
                        # Make predictions
                        X = preprocess_batch_input(df, encoders, scaler)
                        pred_proba = model.predict_proba(X)
                        
                        # Get normal vs attack probabilities
                        normal_probs = pred_proba[:, 0]  # Probability of normal class
                        attack_probs = 1 - normal_probs  # Combined probability of attack classes
                        
                        # Determine predictions
                        predictions = np.where(normal_probs > attack_probs, 0, 1)
                        
                        # Add predictions to DataFrame
                        df['Prediction'] = predictions
                        df['Normal_Probability'] = normal_probs
                        df['Attack_Probability'] = attack_probs
                        
                        # Display results
                        st.subheader("Prediction Results")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Summary statistics
                            total = len(df)
                            attacks = (df['Prediction'] == 1).sum()
                            normal = total - attacks
                            
                            st.metric("Total Connections", total)
                            st.metric("Detected Attacks", attacks)
                            st.metric("Normal Traffic", normal)
                        
                        with col2:
                            # Distribution plot
                            fig = px.histogram(
                                df,
                                x='Attack_Probability',
                                color='Prediction',
                                nbins=50,
                                title='Distribution of Attack Probabilities',
                                color_discrete_map={0: 'green', 1: 'red'}
                            )
                            st.plotly_chart(fig)
                        
                        # Show detailed results
                        st.subheader("Detailed Results")
                        
                        try:
                            # Create a results dataframe with renamed columns
                            results_df = pd.DataFrame({
                                'Status': ['⚠️ Attack' if p == 1 else '✅ Normal' for p in predictions],
                                'Protocol': df['protocol_type'],
                                'Service': df['service'],
                                'Flag': df['flag'],
                                'Duration': df['duration'],
                                'Source Bytes': df['src_bytes'],
                                'Dest Bytes': df['dst_bytes'],
                                'Connections': df['count'],
                                'Service Count': df['srv_count'],
                                'Normal Prob': [f"{p:.1%}" for p in normal_probs],
                                'Attack Prob': [f"{p:.1%}" for p in attack_probs]
                            })
                            
                            # Add attack type classification
                            results_df['Attack Type'] = results_df.apply(determine_attack_type, axis=1)
                            
                            # Display the results with styling
                            st.dataframe(style_dataframe(results_df))
                            
                            # Add summary of suspicious patterns
                            st.subheader("Analysis Summary")
                            attack_mask = predictions == 1
                            suspicious_count = attack_mask.sum()
                            
                            if suspicious_count > 0:
                                st.warning(f"Found {suspicious_count} suspicious connections:")
                                
                                # Group attacks by type for summary
                                attack_types = results_df[results_df['Status'] == '⚠️ Attack']['Attack Type'].value_counts()
                                
                                # Display attack type summary
                                st.write("Attack Types Detected:")
                                for attack_type, count in attack_types.items():
                                    st.write(f"- {attack_type}: {count} connection(s)")
                                
                                # Display detailed findings
                                st.write("\nDetailed Findings:")
                                suspicious_indices = np.where(attack_mask)[0]
                                for idx in suspicious_indices:
                                    row = df.iloc[idx]
                                    attack_prob = attack_probs[idx]
                                    attack_type = results_df.iloc[idx]['Attack Type']
                                    st.write(f"""
                                    - {row['protocol_type'].upper()} connection to {row['service']} service:
                                      * Attack Type: {attack_type}
                                      * Flag: {row['flag']}
                                      * Duration: {row['duration']} seconds
                                      * Connection count: {row['count']}
                                      * Attack probability: {attack_prob:.1%}
                                    """)
                                
                                # Add attack distribution visualization
                                st.subheader("Attack Type Distribution")
                                attack_dist = results_df['Attack Type'].value_counts()
                                attack_dist = attack_dist[attack_dist.index != '-']  # Remove normal traffic
                                
                                if not attack_dist.empty:
                                    fig = px.pie(
                                        values=attack_dist.values,
                                        names=attack_dist.index,
                                        title="Distribution of Attack Types",
                                        color_discrete_sequence=px.colors.qualitative.Set3
                                    )
                                    st.plotly_chart(fig)
                            else:
                                st.success("No suspicious patterns detected in the analyzed connections.")
                            
                            # Add download button with attack types
                            output_df = df.copy()
                            output_df['Status'] = ['Attack' if p == 1 else 'Normal' for p in predictions]
                            output_df['Normal_Probability'] = normal_probs
                            output_df['Attack_Probability'] = attack_probs
                            output_df['Attack_Type'] = results_df['Attack Type']
                            
                            csv = output_df.to_csv(index=False)
                            st.download_button(
                                "Download Complete Results",
                                csv,
                                "prediction_results.csv",
                                "text/csv",
                                key='download-csv'
                            )
                            
                        except Exception as e:
                            st.error(f"Error processing results: {str(e)}")
                            st.info("Please check the format of your input file and try again.")
                        
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
                    st.info("Please make sure your CSV file has the correct format and all required columns.")
    
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.info("Please make sure you have trained the model first using train_arff.py")

if __name__ == "__main__":
    main() 