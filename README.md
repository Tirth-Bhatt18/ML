# ML Practical Codes — CE362 Machine Learning (2025-26 ODD)

This repository contains complete, commented implementations for **all practicals** of the course
**CSUC301 – Machine Learning** at CHARUSAT (CSPIT / DPIATR), along with an explanations file and a syntax &
library guide.

## Reference

All practicals are based on the course practical list:

> **2025-26-ODD-CE362-ML-PracticalList.pdf**

## Repository Structure

```
ML-Practicals-CE362/
├── README.md                      # This file
├── EXPLANATIONS.md                # Detailed explanation of every practical
├── SYNTAX_AND_LIBRARY_GUIDE.md    # Syntax & library reference guide
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
├── dataset.csv                    # Telco Customer Churn (Practical 1)
├── diabetes.csv                   # Pima Indians Diabetes (Practical 3)
│
├── ALL_PRACTICALS_CODES.ipynb     # <-- COMBINED notebook with ALL codes
│
├── practical_1_eda/               # Practical 1 — EDA on Telco Customer Churn
│   └── practical_1_eda.ipynb
├── practical_2_linear_regression/ # Practical 2 — Linear Regression (from scratch + library)
│   └── practical_2_linear_regression.ipynb
├── practical_3_logistic_regression/# Practical 3 — Logistic Regression (Pima Diabetes)
│   └── practical_3_logistic_regression.ipynb
├── practical_4_classification/    # Practical 4 — KNN, SVM, Decision Tree (+ Random Forest)
│   └── practical_4_knn_svm_dt.ipynb
├── practical_5_clustering/        # Practical 5 — K-Means, DBSCAN (+ Hierarchical self-study)
│   └── practical_5_kmeans_dbscan.ipynb
├── practical_6_neural_network/    # Practical 6 — Feedforward NN (NumPy from scratch + Keras)
│   ├── practical_6_nn_scratch.ipynb
│   └── practical_6_nn_keras.ipynb
├── practical_7_nn_image_text/     # Practical 7 — NN on Image (MNIST) & Text (20 Newsgroups)
│   ├── practical_7_nn_mnist.ipynb
│   └── practical_7_nn_text.ipynb
├── practical_8_cnn/               # Practical 8 — CNN on MNIST vs plain NN
│   └── practical_8_cnn_mnist.ipynb
├── practical_9_rnn_lstm/          # Practical 9 — Simple RNN & LSTM on 20 Newsgroups
│   ├── practical_9_rnn.ipynb
│   └── practical_9_lstm.ipynb
├── practical_10_case_study_1_rl/  # Practical 10 Case Study 1 — RL Warehouse Navigation
│   └── practical_10_rl_warehouse.ipynb
└── practical_10_case_study_2_resume/ # Practical 10 Case Study 2 — AI Resume Screening
    └── practical_10_resume_screening.ipynb
```

## Combined file with all codes

**`ALL_PRACTICALS_CODES.ipynb`** contains the full source code of every practical
(Practicals 1–10 + both Case Studies) in a single Jupyter Notebook. Each section is
preceded by a markdown cell naming the practical.

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/Tirth-Bhatt18/ML.git
   cd ML
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open any notebook in Jupyter Notebook / JupyterLab / VS Code / Google Colab, or run:
   ```bash
   jupyter notebook
   ```

> **Note:** Practical 1 uses `dataset.csv` and Practical 3 uses `diabetes.csv` (both included).
> Deep-learning notebooks (Practicals 6–9) require internet access to download MNIST /
> 20 Newsgroups / Word2Vec data unless cached locally.

## Course Outcomes Covered

- **CO1:** Analyse ML problems using mathematical concepts
- **CO2:** Design, implement & analyse supervised/unsupervised and NN models
- **CO3:** Solve complex pattern recognition tasks
- **CO4:** Evaluate and implement reinforcement learning approaches
- **CO5:** Assess ML models for fairness, interpretability, and data privacy

---

**Prepared by:** Tirth Bhatt  
**Course:** CSUC301 – Machine Learning (2025-26 ODD)  
**Institution:** Charotar University of Science and Technology (CHARUSAT)