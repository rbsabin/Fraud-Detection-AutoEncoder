# Fraud-Detection-AutoEncoder

## 1. Project Overview

This project develops an anomaly detection model to identify potentially fraudulent credit card transactions. It uses the AutoEncoder algorithm available in the PyOD Python library.

The model is trained using legitimate transactions. It learns patterns from normal transactions and then assigns anomaly scores to transactions in the test dataset. Transactions with unusual patterns can be identified as potential fraud.

Two experiments were conducted to evaluate the model using different data-splitting and threshold-selection approaches.

## 2. Project Objectives

The main objectives of this project are:

- Explore and understand the credit card transaction dataset.
- Identify and remove duplicate records before model development.
- Train an AutoEncoder model using legitimate transactions.
- Evaluate the model using precision, recall, F1-score, ROC-AUC, and Average Precision.
- Compare the results of two experiments.
- Examine how threshold selection affects fraud detection performance.

## 3. Dataset

This project uses the Credit Card Fraud Detection dataset available on Kaggle.

**Dataset source:**

https://www.kaggle.com/datasets/whenamancodes/fraud-detection

Download the dataset and place the CSV file in the following location:

`data/creditcard.csv`

### Dataset Description

The original dataset contains:

- Total transactions: 284,807
- Total columns: 31
- Input features: 30
- Target column: `Class`

The dataset contains transaction time, transaction amount, and 28 PCA-transformed features (`V1` through `V28`).

The target column identifies the transaction type:

- `Class = 0`: Legitimate transaction
- `Class = 1`: Fraudulent transaction

### Data Cleaning

During dataset inspection, 1,081 exact duplicate records were identified.

These duplicate records were removed before model development. The original CSV file was kept unchanged.

After duplicate removal:

- Transactions remaining: 283,726
- Legitimate transactions: 283,253
- Fraudulent transactions: 473
- Missing values: None

The `Class` column was excluded from model training and retained for evaluating the predictions.

## 4. Technologies and Libraries

The project was implemented using the following technologies:

- Python 3.12
- PyOD AutoEncoder
- PyTorch
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

The experiments used Apple's Metal Performance Shaders (MPS) device when available, with CPU as a fallback.

## 5. Project Structure

The main project files are organized as follows:

```text
Fraud-Detection-AutoEncoder/
│
├── data/
│   └── creditcard.csv
│
├── screenshots/
│   ├── experiment1/
│   └── experiment2/
│
├── analyze_duplicates.py
├── inspect_dataset.py
├── train_model.py
├── train_model_v2.py
├── requirements.txt
├── manifest.json
├── README.md
└── .gitignore
```

**File descriptions:**

| File or Folder | Description |
|---|---|
| `inspect_dataset.py` | Inspects the dataset structure, features, and class distribution. |
| `analyze_duplicates.py` | Identifies duplicate records and checks for conflicting labels. |
| `train_model.py` | Implements and evaluates Experiment 1. |
| `train_model_v2.py` | Implements and evaluates Experiment 2 using a validation dataset to select the threshold. |
| `requirements.txt` | Lists the Python dependencies required by the project. |
| `manifest.json` | Provides project and experiment information. |
| `screenshots/` | Stores experiment screenshots and evaluation results. |
| `.gitignore` | Excludes the dataset, generated outputs, and unnecessary files from Git. |

The original dataset and generated output files are excluded from the GitHub repository. They remain available locally.

## 6. Model Implementation

The project uses the AutoEncoder anomaly detection algorithm from PyOD.

An AutoEncoder learns to reconstruct input data. Since it is trained using legitimate transactions, transactions with unusual patterns may produce higher reconstruction errors and anomaly scores.

The `Class` column is not used as an input feature during training. It is used only to evaluate the model's predictions.

### Model Configuration

Both experiments use the following main model settings:

| Parameter | Value |
|---|---|
| Algorithm | PyOD AutoEncoder |
| Hidden neuron layers | `[64, 32]` |
| Learning rate | `0.001` |
| Epochs | `20` |
| Batch size | `256` |
| Optimizer | Adam |
| Random state | `42` |
| Training data | Legitimate transactions |

## 7. Experiments

### Experiment 1: Initial AutoEncoder Model

The first experiment uses a stratified 80% training and 20% testing split.

The model is trained using legitimate transactions from the training portion. The default anomaly threshold is used to classify transactions in the test dataset.

**Dataset split:**

- Training transactions: 226,980
- Legitimate training transactions: 226,602
- Testing transactions: 56,746

**Confusion matrix:**

```text
[[56551,   100],
 [   22,    73]]
```

The model correctly identified 73 fraudulent transactions out of 95 in the test dataset. It also produced 100 false positive predictions.

### Experiment 2: AutoEncoder with Validation-Based Threshold Selection

The second experiment uses three data portions:

- 60% training
- 20% validation
- 20% testing

The validation dataset is used to select an anomaly threshold that maximizes the F1-score. The selected threshold was `11.252717018127441`.

**Dataset split:**

- Training transactions: 170,235
- Legitimate training transactions: 169,951
- Validation transactions: 56,745
- Testing transactions: 56,746

**Validation result:**

- Selected threshold: `11.252717018127441`
- Best validation F1-score: `0.699029126163974`

**Confusion matrix:**

```text
[[56609,    42],
 [   28,    67]]
```

The model correctly identified 67 fraudulent transactions out of 95 in the test dataset. It produced 42 false positive predictions.

## 8. Experiment Results

The following table presents the evaluation results from both completed experiments.

| Evaluation Metric | Experiment 1 | Experiment 2 |
|---|---:|---:|
| Precision | 0.42196531791907516 | 0.6146788990825688 |
| Recall | 0.7684210526315789 | 0.7052631578947368 |
| F1-score | 0.5447761194029851 | 0.6568627450980392 |
| ROC-AUC | 0.9473845865126179 | 0.9477519326550652 |
| Average Precision | 0.5339619364409228 | 0.5328319410999736 |

### Discussion

Experiment 1 achieved higher recall, identifying 73 of the 95 fraudulent transactions in its test dataset. However, it also generated more false positive predictions.

Experiment 2 achieved higher precision and F1-score. It generated fewer false positives, which means fewer legitimate transactions were incorrectly classified as fraudulent. However, it identified fewer fraudulent transactions than Experiment 1.

Experiment 2 provides a better balance between precision and recall based on its F1-score. However, the two experiments use different training proportions, so the results should not be interpreted as a controlled comparison of threshold selection alone.

Accuracy is not emphasized in this project because the dataset is highly imbalanced. Most transactions are legitimate, so accuracy alone does not provide a complete picture of fraud detection performance.

## 9. Screenshots and Output Files

Screenshots and experiment results are organized into separate folders:

**Experiment 1:**

`screenshots/experiment1/`

**Experiment 2:**

`screenshots/experiment2/`

Each folder contains the available training output, confusion matrix, and evaluation metrics.

The full test prediction CSV files are retained locally but excluded from the GitHub repository because of their size.

## 10. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- The Kaggle credit card fraud detection dataset

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Fraud-Detection-AutoEncoder
```

Replace `<YOUR_GITHUB_REPOSITORY_URL>` with the actual repository URL.

### Step 2: Download the Dataset

Download the dataset from:

https://www.kaggle.com/datasets/whenamancodes/fraud-detection

Create a `data` directory and place the downloaded CSV file inside it:

```bash
mkdir -p data
```

The expected file location is:

`data/creditcard.csv`

### Step 3: Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 11. Running the Project

Run the scripts from the project root directory.

**Inspect the dataset:**

```bash
python inspect_dataset.py
```

**Analyze duplicate records:**

```bash
python analyze_duplicates.py
```

**Run Experiment 1:**

```bash
python train_model.py
```

**Run Experiment 2:**

```bash
python train_model_v2.py
```

The training scripts generate evaluation results, confusion matrices, and test predictions in their respective output directories.

## 12. Conclusion

This project demonstrates how an AutoEncoder can be used for credit card fraud detection by learning patterns from legitimate transactions and identifying unusual activity.

The two experiments show that the selected anomaly threshold affects the balance between identifying fraudulent transactions and avoiding false positive predictions.

Experiment 2 achieved the higher F1-score and precision, while Experiment 1 achieved higher recall. These results demonstrate why multiple evaluation metrics are important when working with an imbalanced fraud detection dataset.

## 13. References

Kaggle. (n.d.). *Credit card fraud detection dataset*. https://www.kaggle.com/datasets/whenamancodes/fraud-detection

PyOD. (n.d.). *Python Outlier Detection*. https://pyod.readthedocs.io/

Russell, S., & Norvig, P. (2020). *Artificial intelligence: A modern approach* (4th ed.). Pearson Education.
