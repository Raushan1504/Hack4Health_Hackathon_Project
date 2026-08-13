# 🧠 Your Psychiatrist — Multimodal AI Stress & Mental Health Screening System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-ML-green.svg)](https://xgboost.readthedocs.io/)
[![Gradio](https://img.shields.io/badge/Gradio-Web%20UI-orange.svg)](https://gradio.app/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-red.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

**Your Psychiatrist** is an end-to-end multimodal Artificial Intelligence screening system designed to assess psychological stress and mental health indicators. By unifying **Facial Expression Analysis**, **Vocal Affective Computing**, and **Behavioral & Biometric Data**, the system fuses multi-sensory signals into an integrated, actionable mental health evaluation.

---

## 📸 Interface Screenshots & Demo

### 1. Multi-Input Upload Interface
Upload a facial image (grayscale 48×48 CNN processing) and a vocal audio sample (16kHz Mel Spectrogram analysis).

![Upload Interface](screenshots/upload_interface.png)

### 2. Behavioral, Voice & Biometric Feature Controls
Interactive numeric inputs spanning 18 multi-domain features across Behavioral, Facial, Voice, and Biometric signals.

![Numeric Features](screenshots/numeric_features.png)

### 3. Fused Multimodal Results Dashboard
Real-time breakdown showing facial emotion detection, audio affective state, depression/anxiety/stress regression scores, XGBoost stress classification, and the final fused stress level.

![Results Dashboard](screenshots/01_results_dashboard.png)

---

## 🌟 Key Features

* **📷 Facial Emotion Recognition**:
  * Deep Learning CNN model trained on facial expression datasets (`model/best_facial_model.keras`).
  * Classifies 7 facial affective states: *Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise*.
  * Automated image preprocessing: 48×48 grayscale normalization.

* **🎤 Audio & Speech Affective Computing**:
  * Audio CNN model processing log-frequency Mel Spectrograms (`model/audio_emotion_model.keras`).
  * 16kHz audio sampling rate, 64 Mel bands, 188 time steps with power-to-dB conversion.
  * Classifies 8 vocal emotions: *Angry, Calm, Disgust, Fearful, Happy, Neutral, Sad, Surprised*.

* **📊 Tabular Mental Health Modeling (XGBoost)**:
  * **Classification Model** (`model/mental_health_model.pkl`): Categorizes stress level into `Healthy`, `Mild_Stress`, `Moderate_Stress`, or `Severe_Stress`.
  * **Multi-Output Regression Model** (`model/regression_model.pkl`): Predicts continuous clinical indicator scores for **Depression**, **Anxiety**, and **Stress**.

* **🔗 Multimodal Fusion Engine**:
  * Combines facial stress weight heuristics, vocal affective confidence, and tabular model predictions.
  * Computes a unified **Fused Stress Score** and determines the **Final Stress Level**.

* **🎨 Responsive Gradio Web Interface**:
  * Dark-mode styled web dashboard featuring custom CSS (`#2d1245` & `#ff6ec4` gradient palette).
  * Color-coded tag system for quick clinical risk visualization.

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Inputs ["Multi-Modal Inputs"]
        A[📷 Face Image]
        B[🎤 Audio Sample]
        C[📊 18 Numeric Features]
    end

    subgraph Preprocessing ["Feature Preprocessing"]
        A --> A_Prep["Grayscale 48x48 Rescale & Normalize"]
        B --> B_Prep["16kHz Audio to Log Mel Spectrogram (64x188)"]
        C --> C_Prep["Feature Structuring & Standard Scaler"]
    end

    subgraph Deep_ML_Models ["AI / ML Models"]
        A_Prep --> M_Face["Facial CNN Model (.keras)"]
        B_Prep --> M_Audio["Audio CNN Model (.keras)"]
        C_Prep --> M_XGB_Class["XGBoost Stress Classifier (.pkl)"]
        C_Prep --> M_XGB_Reg["MultiOutput XGBoost Regressor (.pkl)"]
    end

    subgraph Model_Outputs ["Model Predictions"]
        M_Face --> Out_Face["Facial Emotion + Confidence"]
        M_Audio --> Out_Audio["Vocal Emotion + Confidence"]
        M_XGB_Class --> Out_Class["Stress Level Category"]
        M_XGB_Reg --> Out_Reg["Depression, Anxiety & Stress Scores"]
    end

    subgraph Fusion ["Multimodal Fusion Engine"]
        Out_Face & Out_Audio & Out_Class & Out_Reg --> Fusion_Calc["Weighted Stress Fusion Algorithm"]
    end

    subgraph UI ["Gradio Web Interface"]
        Fusion_Calc --> Dashboard["Interactive Results Dashboard"]
    end
```

---

## 📊 Feature Dictionary (18 Tabular Inputs)

The tabular model leverages 18 features divided into 4 domain categories:

| Domain | Feature Name | Description |
| :--- | :--- | :--- |
| **🧭 Behavioral** | `Sleep_Quality` | Subjective quality of sleep (scale 0–10) |
| | `Social_Engagement` | Level of daily social interaction |
| | `Daily_App_Usage_Min` | Active screen time on mobile/digital devices (minutes) |
| | `Typing_Speed_WPM` | Average typing speed in words per minute |
| | `Session_Frequency` | Frequency of device unlock / app sessions |
| | `Idle_Time_Min` | Total inactive / idle time during waking hours (minutes) |
| **😊 Facial Signals** | `Facial_Emotion_Variance` | Fluctuation metric of micro-expressions over time |
| | `Eye_Blink_Rate` | Blink frequency per minute (indicator of fatigue/anxiety) |
| | `Smile_Intensity` | Measured intensity score of smiling facial movements |
| | `Head_Motion_Index` | Magnitude of head posture variation |
| **🎙️ Voice Signals** | `MFCC_Mean` | Mean Mel-Frequency Cepstral Coefficients |
| | `MFCC_Variance` | Variance of MFCCs across audio frames |
| | `Pitch_Mean` | Fundamental voice pitch frequency (Hz) |
| | `Speech_Rate` | Syllables / words spoken per second |
| **❤️ Biometric** | `Heart_Rate_BPM` | Resting heart rate in Beats Per Minute |
| | `HRV_Index` | Heart Rate Variability index (ms) |
| | `Skin_Temperature` | Peripheral skin temperature (°C) |
| | `GSR_Level` | Galvanic Skin Response / Skin Conductance level (µS) |

---

## 📁 Repository Structure

```
Your PsyChiatrist/
├── data/
│   └── mental_health_multimodal.csv      # Multimodal tabular dataset
├── model/
│   ├── audio_emotion_model.keras        # Keras CNN model for voice emotion
│   ├── best_facial_model.keras         # Keras CNN model for facial emotion
│   ├── mental_health_model.pkl          # XGBoost Classifier for stress levels
│   ├── regression_model.pkl             # MultiOutput XGBoost Regressor
│   ├── scaler.pkl                       # Feature StandardScaler
│   └── label_encoder.pkl                # Label encoder for stress categories
├── sample_data/
│   ├── test_audio.wav                   # Sample audio input for testing
│   └── test_image.png                   # Sample facial image for testing
├── screenshots/
│   ├── 01_results_dashboard.png         # Screenshot of UI Results Dashboard
│   ├── numeric_features.png             # Screenshot of Numeric Inputs Section
│   └── upload_interface.png             # Screenshot of Upload Interface
├── Your_Psychiatrist_Final.ipynb        # Complete pipeline & Gradio interface notebook
├── inspect_notebook.py                  # Helper script to inspect notebook cells
└── readme.md                            # Project documentation
```

---

## 🚀 Quick Start & Installation

### Prerequisites
Ensure Python **3.10+** is installed on your system.

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/Raushan1504/Hack4Health_Hackathon_Project.git
cd "Your PsyChiatrist"

# Create a virtual environment (optional but recommended)
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install required packages
pip install tensorflow xgboost scikit-learn librosa gradio pillow pandas numpy joblib
```

### 2. Run the Notebook / Launch Interface
You can run the end-to-end pipeline and start the Gradio interface directly through Jupyter or Python:

```bash
jupyter notebook Your_Psychiatrist_Final.ipynb
```

Execute **Cell 15** in `Your_Psychiatrist_Final.ipynb` to launch the Gradio UI locally (or via public share link):
```
Running on local URL: http://127.0.0.1:7860
Running on public URL: https://xxxxxx.gradio.live
```

---

## 🧪 Testing the Pipeline

The project includes sample test assets in `sample_data/`. To run a test prediction programmatically:

```python
from Your_Psychiatrist_Final import multimodal_fusion

# Paths to sample data
test_image = "sample_data/test_image.png"
test_audio = "sample_data/test_audio.wav"

# Sample 18-feature dictionary
sample_features = {
    "Sleep_Quality": 7.0, "Social_Engagement": 5.0, "Daily_App_Usage_Min": 180.0,
    "Typing_Speed_WPM": 45.0, "Session_Frequency": 25.0, "Idle_Time_Min": 30.0,
    "Facial_Emotion_Variance": 0.2, "Eye_Blink_Rate": 18.0, "Smile_Intensity": 0.5,
    "Head_Motion_Index": 0.1, "MFCC_Mean": -12.0, "MFCC_Variance": 4.5,
    "Pitch_Mean": 180.0, "Speech_Rate": 3.2, "Heart_Rate_BPM": 72.0,
    "HRV_Index": 55.0, "Skin_Temperature": 36.5, "GSR_Level": 2.1
}

# Run fusion analysis
result = multimodal_fusion(test_image, test_audio, sample_features)
print("Final Stress Level:", result["final_stress_level"])
```

---

## ⚠️ Clinical Disclaimer

> [!WARNING]
> **Research Prototype Notice**: **Your Psychiatrist** is an experimental AI research prototype developed for screening and hackathon demonstration purposes. It is **NOT** a medical device, nor is it intended to provide clinical diagnosis, medical treatment, or healthcare advice. Users experiencing mental health distress should consult a licensed healthcare professional or mental health expert.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
