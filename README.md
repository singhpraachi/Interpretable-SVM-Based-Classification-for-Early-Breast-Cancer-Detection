# Interpretable SVM-Based Classification for Early Breast Cancer Detection

## Project Overview

Early detection of breast cancer is critical for improving patient outcomes. This project presents an end-to-end machine learning pipeline that combines Optical Character Recognition (OCR) and Support Vector Machines (SVM) to classify breast cancer cases as benign or malignant.

Unlike conventional machine learning projects that rely on clean, structured datasets, this work addresses a realistic healthcare scenario by extracting information from unstructured medical reports and transforming it into interpretable machine learning predictions.

---

## Objectives

* Convert unstructured breast cancer reports into structured data using OCR
* Build an interpretable SVM-based classifier for tumor classification
* Visualize decision boundaries and support vectors to improve explainability
* Prioritize medically relevant evaluation metrics, especially recall

---

## Key Features

* OCR Integration: Extracts diagnostic text and features from medical reports
* Data Preprocessing: Cleaning, feature selection, and scaling
* SVM Classifier (RBF Kernel): Handles non-linear decision boundaries
* Model Interpretability: Decision boundary and support vector visualization
* Healthcare-Aware Evaluation: Focus on minimizing false negatives

---

## Project Structure

```
Interpretable-SVM-Based-Classification-for-Early-Breast-Cancer-Detection/
│
├── data/                  # Dataset and sample reports
├── notebooks/             # EDA, training, and visualization notebooks
├── ocr/                   # OCR processing scripts
├── models/                # Saved SVM model and scaler
├── app.py                 # Optional Streamlit application
├── requirements.txt       # Project dependencies
└── README.md
```

---

## Dataset

* Source: Breast Cancer Wisconsin Dataset
* Features: 30 numerical features derived from tumor characteristics
* Target Labels:

  * 0: Malignant
  * 1: Benign

OCR is used to simulate real-world extraction of these features from medical-style reports.

---

## Methodology

1. OCR Processing

   * Extracts text and relevant information from breast cancer reports
   * Converts unstructured text into structured numerical features

2. Data Preprocessing

   * Feature scaling using StandardScaler
   * Train-test split for unbiased evaluation

3. Modeling

   * Support Vector Machine with RBF kernel
   * Hyperparameter tuning for improved performance

4. Visualization and Interpretability

   * Decision boundary visualization using selected features
   * Identification of support vectors to explain model decisions

5. Evaluation

   * Accuracy, precision, recall, and confusion matrix analysis
   * Emphasis on recall for malignant cases due to medical risk

---

## Results and Insights

* Strong classification performance on test data
* Non-linear decision boundary effectively captures overlapping medical features
* Support vectors highlight critical cases influencing model behavior
* Demonstrates the importance of interpretability in healthcare machine learning

---

## Technologies Used

* Python
* Scikit-learn
* NumPy and Pandas
* OCR tools (e.g., Tesseract)
* Matplotlib and Seaborn
* Streamlit (optional deployment)

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/singhpraachi/Interpretable-SVM-Based-Classification-for-Early-Breast-Cancer-Detection.git

# Install dependencies
pip install -r requirements.txt

# Run the notebook or application
streamlit run app.py
```

---

## Why This Project Matters

This project bridges the gap between academic machine learning models and real-world healthcare workflows by addressing unstructured data, interpretability, and medical risk awareness. It demonstrates skills relevant to both Data Scientist and Machine Learning Engineer roles.

---

## Contact

Author: Praachi Singh
GitHub: [https://github.com/singhpraachi](https://github.com/singhpraachi)

---

If you find this project useful, consider starring the repository.
