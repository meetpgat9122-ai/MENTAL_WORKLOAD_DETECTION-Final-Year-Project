
# EEG-Based Mental Workload Detection Using Machine Learning and Deep Learning

## Overview

This project focuses on detecting and classifying human mental workload using Electroencephalogram (EEG) signals. It explores both classical machine learning and deep learning techniques to analyse EEG recordings and identify different levels of mental workload.

The project uses the **iNCog-EEG dataset** and develops an EEG processing and classification pipeline involving signal preprocessing, feature extraction, model training and performance evaluation.

Four workload levels are considered:

- **NW** – No Workload
- **LW** – Low Workload
- **MW** – Medium Workload
- **HW** – High Workload

The main aim is to investigate how EEG signal characteristics can be used to distinguish between different mental workload conditions.

## Project Objectives

- Analyse EEG signals recorded under different workload conditions.
- Preprocess raw EEG recordings to reduce unwanted frequency components.
- Extract meaningful time-domain, frequency-domain and spatial features.
- Implement classical machine learning and deep learning models.
- Compare different classification approaches.
- Evaluate model performance using accuracy, precision, recall and macro F1-score.
- Explore the challenges of workload classification across different participants.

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

The following 16 named EEG channels were selected:

`Fp1-A1, Fp2-A2, F3-A1, F4-A2, C3-A1, C4-A2, P3-A1, P4-A2, O1-A1, O2-A2, F7-A1, F8-A2, T3-A1, T4-A2, T5-A1, T6-A2`

**Note:** The raw EEG dataset is not included in this repository.

## Methodology

### 1. EEG Data Preprocessing

The raw EEG recordings were processed using Python and signal processing libraries.

The preprocessing steps include:

- Loading EEG recordings in EDF format.
- Selecting 16 named EEG channels.
- Applying a 1–40 Hz FIR band-pass filter.
- Dividing EEG signals into 4-second windows.
- Using 2-second overlap between consecutive windows.
- Inspecting signal amplitude and identifying extreme windows.
- Performing artifact analysis.
- Creating subject-independent training, validation and testing splits.
- Applying channel-wise normalization using training-set statistics.

The preprocessing pipeline generated **4,061 EEG windows**, each containing 16 channels and 800 samples.

### 2. Dataset Splitting

A subject-independent split was used to evaluate the models on participants not included in training.

| Dataset | Participants | EEG Windows |
|---|---:|---:|
| Training | 28 | 2,852 |
| Validation | 6 | 606 |
| Testing | 6 | 603 |
| Total | 40 | 4,061 |

There is no participant overlap between the three subsets.

### 3. Frequency-Domain Feature Extraction

Frequency-domain features were extracted using Welch's Power Spectral Density (PSD) method.

The following frequency bands were considered:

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

A total of **160 features per EEG window** were extracted across the 16 channels.

### 4. Classical Machine Learning

Three classical machine learning approaches were implemented.

| Model | Description |
|---|---|
| Frequency SVM | RBF-kernel Support Vector Machine using frequency-domain features |
| XGBoost | Gradient-boosted decision tree classifier |
| FBCSP + SVM | Filter Bank Common Spatial Pattern feature extraction followed by SVM classification |

#### Filter Bank Common Spatial Pattern (FBCSP)

FBCSP was used to extract spatially discriminative features from EEG signals.

The process involves:

1. Filtering EEG signals into theta, alpha, beta and gamma bands.
2. Applying Common Spatial Pattern (CSP) separately to each frequency band.
3. Extracting spatial features from the filtered signals.
4. Combining the features from all frequency bands.
5. Using an SVM classifier for workload classification.

### 5. Deep Learning

Deep learning models were implemented to learn relevant EEG patterns directly from the preprocessed signal windows.

The following models and experiments were explored:

#### EEGNet

EEGNet is a compact convolutional neural network designed for EEG signal classification.

It uses:
- Temporal convolution
- Depthwise spatial convolution
- Separable convolution
- Fully connected classification layer

#### EEGNet Experiments

Different configurations were evaluated to study the effect of model settings and normalization.

- **Baseline EEGNet:** Initial model configuration.
- **Experiment 1:** Modified dropout rate and learning rate.
- **Experiment 2:** Per-window, per-channel normalization.

#### 1D-CNN

A one-dimensional convolutional neural network was also implemented to learn temporal patterns from EEG signals.

The network uses multiple convolutional layers, batch normalization, ReLU activation, max pooling and dropout before final classification.

## Model Evaluation

The models were evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix

Macro F1-score was considered important because it evaluates performance across all four workload classes.

## Results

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

*Note: These are the recorded validation results from the experiments.*

### Key Observations

- FBCSP + SVM achieved the highest validation accuracy among the evaluated models.
- XGBoost achieved the highest validation macro F1-score.
- EEGNet provided a compact deep learning approach for EEG classification.
- Changes in normalization and training parameters affected model performance.
- Medium workload classification remained challenging.
- The results highlight the difficulty of distinguishing workload levels across different participants.

### Previously Obtained Test Results

The following test results were obtained in the experiments:

| Model | Test Accuracy (%) | Test Macro F1-score (%) |
|---|---:|---:|
| Baseline EEGNet | 30.35 | 30.65 |
| XGBoost | 34.99 | 34.44 |

FBCSP + SVM and the other models have not been included in this test-results table because corresponding test metrics were not established in the recorded results.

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

*Note: This is a representative project structure. Some data files, model checkpoints and generated files are excluded from Git tracking.*

## Technologies Used

| Category | Tools and Libraries |
|---|---|
| Programming Language | Python |
| Signal Processing | NumPy, SciPy, MNE |
| Classical Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Data Analysis | Pandas |
| Visualization | Matplotlib |
| Development | VS Code, Jupyter Notebook, Google Colab |
| Version Control | Git and GitHub |

## Limitations

- EEG signals vary significantly between participants.
- Noise and artifacts can affect signal quality.
- Medium workload is comparatively difficult to classify.
- The classification performance is still limited and requires improvement.
- The current implementation focuses on recorded EEG data and offline classification rather than a deployed real-time EEG acquisition system.

## Future Scope

- Improve classification performance through advanced feature extraction.
- Explore hybrid machine learning and deep learning approaches.
- Investigate more effective EEG artifact removal techniques.
- Experiment with larger and more diverse EEG datasets.
- Explore subject-adaptive and personalized workload classification.
- Extend the system towards real-time EEG acquisition and workload monitoring.

## Acknowledgement

This project was developed as part of the Final Year Project (FYP) under the Electronics and Communication Engineering programme at the **National Institute of Technology Silchar**.

---

