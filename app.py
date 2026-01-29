import streamlit as st
import numpy as np
import joblib
import re
from sklearn.datasets import load_breast_cancer

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# Load breast cancer dataset to get feature names and default values
cancer_data = load_breast_cancer()
feature_names = cancer_data.feature_names

st.set_page_config(page_title="Breast Cancer Detection", layout="wide")

st.title(" Breast Cancer Detection using SVM")
st.write("This app predicts whether a tumor is **Benign or Malignant** based on input features.")

st.markdown("---")

import streamlit as st
import numpy as np
import joblib
import re
from sklearn.datasets import load_breast_cancer
from PIL import Image
import io

# OCR imports - with fallback if not installed
try:
    import pytesseract
    # Set the path to tesseract executable
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# Load breast cancer dataset to get feature names and default values
cancer_data = load_breast_cancer()
feature_names = cancer_data.feature_names

st.set_page_config(page_title="Breast Cancer Detection", layout="wide")

st.title("Breast Cancer Detection using SVM")
st.write("This app predicts whether a tumor is **Benign or Malignant** based on input features.")

st.markdown("---")

# Create tabs for different input methods
tab1, tab2, tab3 = st.tabs([" Upload Medical Report Image", " Paste Medical Report", "Manual Input"])

def extract_text_from_image(image):
    """Extract text from uploaded image using OCR"""
    if not OCR_AVAILABLE:
        return "OCR not available. Please install pytesseract: pip install pytesseract"
    
    try:
        # Convert image to text using OCR
        text = pytesseract.image_to_string(image)
        return text
    except Exception as e:
        return f"Error extracting text from image: {str(e)}"

def extract_features_from_report(report_text):
    """Extract numerical features from medical report text"""
    # Define feature keywords and their variations
    feature_keywords = {
        'mean radius': ['radius', 'mean radius'],
        'mean texture': ['texture', 'mean texture'],
        'mean perimeter': ['perimeter', 'mean perimeter'],
        'mean area': ['area', 'mean area'],
        'mean smoothness': ['smoothness', 'mean smoothness'],
        'mean compactness': ['compactness', 'mean compactness'],
        'mean concavity': ['concavity', 'mean concavity'],
        'mean concave points': ['concave points', 'mean concave points'],
        'mean symmetry': ['symmetry', 'mean symmetry'],
        'mean fractal dimension': ['fractal dimension', 'mean fractal dimension']
    }
    
    # Default values from breast cancer dataset mean
    default_values = [
        14.127, 19.289, 91.969, 654.889, 0.096, 0.104, 0.088, 0.048, 0.181, 0.062,
        0.405, 1.217, 2.866, 40.337, 0.007, 0.025, 0.031, 0.011, 0.020, 0.003,
        16.269, 25.677, 107.261, 880.583, 0.132, 0.254, 0.272, 0.114, 0.290, 0.083
    ]
    
    extracted_features = default_values.copy()
    report_lower = report_text.lower()
    
    # Try to extract numerical values following keywords
    patterns = [
        r'radius[:\s]*(\d+\.?\d*)',
        r'texture[:\s]*(\d+\.?\d*)',
        r'perimeter[:\s]*(\d+\.?\d*)',
        r'area[:\s]*(\d+\.?\d*)',
        r'smoothness[:\s]*(\d+\.?\d*)',
        r'compactness[:\s]*(\d+\.?\d*)',
        r'concavity[:\s]*(\d+\.?\d*)',
        r'symmetry[:\s]*(\d+\.?\d*)'
    ]
    
    for i, pattern in enumerate(patterns):
        matches = re.findall(pattern, report_lower)
        if matches:
            try:
                extracted_features[i] = float(matches[0])
            except ValueError:
                pass
    
    # Look for any numerical values in the text
    all_numbers = re.findall(r'\d+\.?\d*', report_text)
    if len(all_numbers) >= 10:
        for i, num in enumerate(all_numbers[:10]):
            try:
                extracted_features[i] = float(num)
            except ValueError:
                pass
    
    return np.array(extracted_features).reshape(1, -1)

with tab1:
    st.subheader("Upload Medical Report Image")
    st.write("Upload an image of your medical report (JPG, PNG, PDF). The system will extract text and analyze it automatically.")
    
    # Image upload
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['png', 'jpg', 'jpeg', 'pdf'],
        help="Upload a clear image of your medical report. Supported formats: PNG, JPG, JPEG, PDF"
    )
    
    if uploaded_file is not None:
        # Display the uploaded image
        if uploaded_file.type.startswith('image'):
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Medical Report", width=400)
            
            # OCR Installation check
            if not OCR_AVAILABLE:
                st.error("**OCR Package not available**")
                st.code("pip install pytesseract pillow")
            else:
                if st.button("Extract Text and Analyze", type="primary"):
                    with st.spinner("Extracting text from image..."):
                        try:
                            # Extract text from image
                            extracted_text = extract_text_from_image(image)
                            
                            if "tesseract is not installed" in extracted_text or "Error" in extracted_text:
                                st.error(" **Tesseract OCR Engine Required**")
                                st.markdown("""
                                **To enable image upload functionality:**
                                
                                1. **Download Tesseract OCR:**
                                   - Go to: https://github.com/UB-Mannheim/tesseract/wiki
                                   - Download the Windows installer
                                   - Install it (keep default settings)
                                
                                2. **Alternative - Use other tabs:**
                                   - 📋 **Paste Text**: Copy report text directly
                                   - 🔢 **Manual Input**: Enter values manually
                                
                                **Both alternatives work perfectly!** 
                                """)
                                
                                # Show a demo with the sample report
                                with st.expander("🧪 Try with Sample Report"):
                                    demo_text = '''Mean Radius: 17.85
Mean Texture: 20.38
Mean Perimeter: 122.8
Mean Area: 1001.0
Mean Smoothness: 0.1184'''
                                    st.code(demo_text)
                                    st.write("Copy this text to the **📋 Paste Medical Report** tab to test!")
                            else:
                                # Show extracted text
                                with st.expander("📄 Extracted Text"):
                                    st.text_area("Raw extracted text:", extracted_text, height=200)
                                
                                # Extract features from the text
                                extracted_features = extract_features_from_report(extracted_text)
                                
                                # Scale input
                                input_scaled = scaler.transform(extracted_features)
                                
                                # Prediction
                                prediction = model.predict(input_scaled)[0]
                                probability = model.decision_function(input_scaled)[0]
                                
                                # Display results
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    if prediction == 1:
                                        st.success("**Prediction: BENIGN**")
                                        st.write("The tumor appears to be **non-cancerous**.")
                                    else:
                                        st.error("**Prediction: MALIGNANT**")
                                        st.write("The tumor appears to be **cancerous**.")
                                
                                with col2:
                                    confidence = abs(probability)
                                    st.metric("Confidence Score", f"{confidence:.2f}")
                                    
                                    if confidence > 2:
                                        st.write("**High Confidence**")
                                    elif confidence > 1:
                                        st.write(" **Medium Confidence**")
                                    else:
                                        st.write("**Low Confidence**")
                                
                                # Display extracted features
                                with st.expander("Extracted Features"):
                                    feature_df = {
                                        'Feature': feature_names[:10],
                                        'Extracted Value': extracted_features[0][:10]
                                    }
                                    st.dataframe(feature_df)
                                
                                # Important disclaimer
                                st.warning("**Important Medical Disclaimer**: This is an AI prediction tool for educational purposes only. Always consult with qualified medical professionals for actual diagnosis and treatment decisions.")
                        except Exception as e:
                            st.error(f" **Error processing image**: {str(e)}")
                            st.info("**Try the other input methods:** Paste text or manual input work great!")
        
        elif uploaded_file.type == "application/pdf":
            st.info("PDF support coming soon. For now, please convert to image format or use the text paste option.")

with tab2:
    st.subheader("Medical Report Analysis")
    st.write("Paste your medical report below. The system will extract relevant features automatically.")
    
    # Text area for medical report
    report_text = st.text_area(
        "Medical Report",
        placeholder="""Example format:
Tumor Analysis Report:
- Mean Radius: 14.5
- Mean Texture: 18.2
- Mean Perimeter: 92.1
- Mean Area: 650.5
- Smoothness: 0.098
- Compactness: 0.115
- Concavity: 0.089
...

Or simply paste any medical report containing tumor measurements.""",
        height=300
    )
    
    if st.button(" Analyze Report", type="primary"):
        if report_text.strip():
            # Extract features from report
            extracted_features = extract_features_from_report(report_text)
            
            # Scale input
            input_scaled = scaler.transform(extracted_features)
            
            # Prediction
            prediction = model.predict(input_scaled)[0]
            probability = model.decision_function(input_scaled)[0]
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.success(" **Prediction: BENIGN**")
                    st.write("The tumor appears to be **non-cancerous**.")
                else:
                    st.error("**Prediction: MALIGNANT**")
                    st.write("The tumor appears to be **cancerous**.")
            
            with col2:
                confidence = abs(probability)
                st.metric("Confidence Score", f"{confidence:.2f}")
                
                if confidence > 2:
                    st.write(" **High Confidence**")
                elif confidence > 1:
                    st.write("**Medium Confidence**")
                else:
                    st.write("**Low Confidence**")
            
            # Display extracted features
            with st.expander(" Extracted Features"):
                feature_df = {
                    'Feature': feature_names[:10],
                    'Extracted Value': extracted_features[0][:10]
                }
                st.dataframe(feature_df)
            
            # Important disclaimer
            st.warning("**Important Medical Disclaimer**: This is an AI prediction tool for educational purposes only. Always consult with qualified medical professionals for actual diagnosis and treatment decisions.")
            
        else:
            st.warning("Please paste your medical report first.")

with tab3:
    st.subheader(" Manual Feature Input")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Primary Features:**")
        mean_radius = st.number_input("Mean Radius", min_value=0.0, value=14.0, step=0.1)
        mean_texture = st.number_input("Mean Texture", min_value=0.0, value=19.0, step=0.1)
        mean_perimeter = st.number_input("Mean Perimeter", min_value=0.0, value=92.0, step=0.1)
        mean_area = st.number_input("Mean Area", min_value=0.0, value=650.0, step=1.0)
        mean_smoothness = st.number_input("Mean Smoothness", min_value=0.0, value=0.096, step=0.001)
    
    with col2:
        st.write("**Additional Features:**")
        mean_compactness = st.number_input("Mean Compactness", min_value=0.0, value=0.104, step=0.001)
        mean_concavity = st.number_input("Mean Concavity", min_value=0.0, value=0.088, step=0.001)
        mean_concave_points = st.number_input("Mean Concave Points", min_value=0.0, value=0.048, step=0.001)
        mean_symmetry = st.number_input("Mean Symmetry", min_value=0.0, value=0.181, step=0.001)
        mean_fractal_dimension = st.number_input("Mean Fractal Dimension", min_value=0.0, value=0.062, step=0.001)
    
    if st.button(" Predict", type="primary"):
        # Create input array with provided values and defaults for remaining features
        manual_features = [
            mean_radius, mean_texture, mean_perimeter, mean_area, mean_smoothness,
            mean_compactness, mean_concavity, mean_concave_points, mean_symmetry, mean_fractal_dimension
        ]
        
        # Fill remaining 20 features with default values
        default_remaining = [0.405, 1.217, 2.866, 40.337, 0.007, 0.025, 0.031, 0.011, 0.020, 0.003,
                           16.269, 25.677, 107.261, 880.583, 0.132, 0.254, 0.272, 0.114, 0.290, 0.083]
        
        input_data = np.array([manual_features + default_remaining])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.decision_function(input_scaled)[0]
        
        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.success(" **Prediction: BENIGN**")
                st.write("The tumor appears to be **non-cancerous**.")
            else:
                st.error("**Prediction: MALIGNANT**")
                st.write("The tumor appears to be **cancerous**.")
        
        with col2:
            confidence = abs(probability)
            st.metric("Confidence Score", f"{confidence:.2f}")
        
        st.warning(" **Important Medical Disclaimer**: This is an AI prediction tool for educational purposes only. Always consult with qualified medical professionals for actual diagnosis and treatment decisions.")

# Sidebar information
st.sidebar.title("About")
st.sidebar.write("""
**Breast Cancer Detection App**

This app uses a Support Vector Machine (SVM) model trained on the Wisconsin Breast Cancer dataset to classify tumors as benign or malignant.

**Features:**
-  Analyze medical reports automatically
-  Manual feature input
-  High accuracy predictions
-  Confidence scoring

**Note:** This tool is for educational purposes only and should not replace professional medical diagnosis.
""")
