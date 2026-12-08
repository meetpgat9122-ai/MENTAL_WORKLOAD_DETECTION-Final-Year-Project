
# EEG-Based Mental Workload Detection Using Machine Learning and Deep Learning

<p align="center">
  <b>Final Year Project | Electronics and Communication Engineering</b><br>
  National Institute of Technology Silchar
</p>

## Overview

Mental workload refers to the amount of cognitive effort required by a person to perform a particular task. Excessive mental workload can affect concentration, decision-making and overall performance.

This project aims to detect and classify different levels of mental workload using Electroencephalogram (EEG) signals. It explores signal processing, classical machine learning and deep learning techniques to identify workload-related patterns in EEG recordings.

The project uses the **iNCog-EEG dataset** and develops an experimental classification pipeline to distinguish between four workload conditions:

- **NW** – No Workload
- **LW** – Low Workload
- **MW** – Medium Workload
- **HW** – High Workload

The project investigates different approaches to EEG-based workload classification and compares their performance.

## Project Objectives

- Analyse EEG signals under different mental workload conditions.
- Preprocess EEG recordings using digital signal processing techniques.
- Extract meaningful frequency-domain and spatial features.
- Implement classical machine learning algorithms.
- Develop deep learning models for EEG classification.
- Compare different models using standard evaluation metrics.
- Study the challenges of workload classification across different participants.

## Dataset

The project uses the **iNCog-EEG dataset**.

| Parameter | Description |
|---|---|
| Participants | 40 |
| EEG recordings | 160 |
| Sampling frequency | 200 Hz |
| Selected EEG channels | 16 |
| Workload classes | 4 |
| Window duration | 4 seconds |
| Window overlap | 2 seconds |

### Selected EEG Channels

The following 16 named channels were selected:

`Fp1-A1, Fp2-A2, F3-A1, F4-A2, C3-A1, C4-A2, P3-A1, P4-A2, O1-A1, O2-A2, F7-A1, F8-A2, T3-A1, T4-A2, T5-A2, T6-A2`

**Note:** The raw EEG dataset is not included in this repository. Users must obtain the dataset separately and place it in the expected directory structure.

## Overall Methodology

The project follows a pipeline consisting of EEG data auditing, preprocessing, feature extraction, model development and performance evaluation.

### 1. Data Auditing and Preprocessing

Raw EEG recordings were available in EDF format.

The preprocessing pipeline includes:

- Loading EDF recordings.
- Selecting 16 named EEG channels.
- Applying a 1–40 Hz FIR band-pass filter.
- Dividing signals into 4-second windows.
- Using 2-second overlap between consecutive windows.
- Inspecting signal amplitudes and extreme windows.
- Performing artifact analysis.
- Creating subject-independent training, validation and testing splits.
- Applying normalization using training-set statistics.

The preprocessing pipeline generated **4,061 EEG windows**, each having 16 channels and 800 samples.

### 2. Dataset Splitting

A subject-independent split was used to evaluate model performance on unseen participants.

| Split | Participants | EEG Windows |
|---|---:|---:|
| Training | 28 | 2,852 |
| Validation | 6 | 606 |
| Testing | 6 | 603 |
| Total | 40 | 4,061 |

There is no participant overlap between the training, validation and testing subsets.

### 3. Feature Extraction

Frequency-domain features were extracted using Welch's Power Spectral Density (PSD) method.

The frequency bands considered were:

| Frequency Band | Range |
|---|---|
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |
| Gamma | 30–40 Hz |

The extracted features include:

- Absolute band power
- Relative band power
- Theta/Alpha power ratio
- Beta/Alpha power ratio

A total of **160 frequency-domain features per EEG window** were extracted across the 16 channels.

## Model Development

Two major approaches were explored.

### A. Classical Machine Learning

The following models were implemented:

| Model | Approach |
|---|---|
| Frequency SVM | RBF-kernel Support Vector Machine using frequency-domain features |
| XGBoost | Gradient-boosted decision tree classifier |
| FBCSP + SVM | Filter Bank Common Spatial Pattern feature extraction followed by SVM classification |

#### Filter Bank Common Spatial Pattern (FBCSP)

FBCSP was used to extract spatially discriminative features from EEG signals.

The process involves:

1. Filtering EEG signals into theta, alpha, beta and gamma bands.
2. Applying Common Spatial Pattern (CSP) separately to each frequency band.
3. Extracting spatial features.
4. Combining features from all frequency bands.
5. Classifying workload levels using SVM.

### B. Deep Learning

Deep learning models were implemented to learn relevant patterns directly from EEG signal windows.

**1. EEGNet**

EEGNet is a compact convolutional neural network designed for EEG classification.

Its architecture includes:

- Temporal convolution
- Depthwise spatial convolution
- Separable convolution
- Classification layer

**2. EEGNet Experiments**

Different configurations were evaluated:

- Baseline EEGNet
- Experiment 1: Modified dropout rate and learning rate
- Experiment 2: Per-window, per-channel normalization

**3. 1D-CNN**

A one-dimensional convolutional neural network was developed to learn temporal patterns from EEG signals.

The architecture uses multiple convolutional layers, batch normalization, ReLU activation, max pooling, dropout and a final classification layer.

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix

Macro F1-score was considered important because it evaluates performance across all four workload classes.

## Experimental Results

### Classical Machine Learning – Validation Results

| Model | Accuracy (%) | Macro F1-score (%) |
|---|---:|---:|
| Frequency SVM | 33.83 | 34.56 |
| XGBoost | 34.16 | 35.45 |
| FBCSP + SVM | 35.31 | 35.18 |

### Deep Learning – Validation Results

| Model | Accuracy (%) | Macro F1-score (%) |
|---|---:|---:|
| Baseline EEGNet | 33.00 | 33.57 |
| EEGNet Experiment 1 | 27.89 | 27.37 |
| EEGNet Experiment 2 | 32.18 | 31.25 |
| 1D-CNN | 31.68 | 23.85 |

### Previously Obtained Test Results

| Model | Test Accuracy (%) | Test Macro F1-score (%) |
|---|---:|---:|
| Baseline EEGNet | 30.35 | 30.65 |
| XGBoost | 34.99 | 34.44 |

*Note: These are the recorded results from the experiments. Test results are reported only for models with available test evaluations.*

### Key Observations

- FBCSP + SVM achieved the highest validation accuracy among the evaluated models.
- XGBoost achieved the highest validation macro F1-score.
- Different normalization and model configurations affected classification performance.
- Medium workload classification remained challenging.
- The results demonstrate the difficulty of classifying mental workload across different participants.

## Repository Structure

```text
MENTAL_WORKLOAD_DETECTION/
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── dl_artifact_analysis.py
│   ├── dl_data_audit.py
│   ├── dl_inspect_extreme_windows.py
│   ├── dl_normalization.py
│   ├── dl_preprocessing.py
│   ├── dl_subject_split.py
│   └── dl_tensor_validation.py
│
├── results/
│   ├── figures/
│   └── metrics/
│
├── models/
│
├── notebooks/
│
├── .gitignore
└── README.md
```

*Note: This is a representative structure. Some data files, model checkpoints and generated files are excluded from Git tracking.*

## Technologies Used

| Category | Tools and Libraries |
|---|---|
| Programming Language | Python |
| Signal Processing | NumPy, SciPy, MNE |
| Classical Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Data Analysis | Pandas |
| Visualization | Matplotlib |
| Development Environment | VS Code, Jupyter Notebook, Google Colab |
| Version Control | Git and GitHub |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MENTAL_WORKLOAD_DETECTION
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

Install the required libraries:

```bash
pip install numpy pandas scipy matplotlib scikit-learn mne xgboost torch jupyter
```

### 4. Add the Dataset

Obtain the iNCog-EEG dataset separately and arrange the raw recordings according to the directory structure expected by the preprocessing scripts.

```text
dataset/
└── raw/
    └── iNCog-EEG/
        └── EDF recordings
```

### 5. Run the Preprocessing Pipeline

The preprocessing and analysis scripts are available in the `src/` directory.

Run the relevant scripts according to the required workflow.

### 6. Deep Learning Experiments

The deep learning experiments were developed and executed using Google Colab with data stored in Google Drive.

The corresponding notebooks should be used to reproduce the model training and evaluation experiments.

## Limitations

- EEG signals vary significantly between participants.
- Noise and artifacts can affect signal quality.
- Medium workload is comparatively difficult to distinguish.
- The classification performance requires further improvement.
- The current implementation focuses on recorded EEG data and offline classification rather than a deployed real-time EEG acquisition system.

## Future Scope

- Improve classification performance through advanced feature extraction.
- Explore hybrid machine learning and deep learning approaches.
- Investigate more effective EEG artifact removal techniques.
- Evaluate models on larger and more diverse datasets.
- Explore personalized and subject-adaptive workload classification.
- Extend the experimental pipeline towards real-time EEG acquisition and workload monitoring.

## Acknowledgement

This project was developed as part of the Final Year Project (FYP) under the Electronics and Communication Engineering programme at the **National Institute of Technology Silchar**.

---

## Project Information

**Project Title:** EEG-Based Mental Workload Detection Using Machine Learning and Deep Learning

**Institution:** National Institute of Technology Silchar

**Department:** Electronics and Communication Engineering

**Project Type:** Final Year Project
