# Explanations — All ML Practicals (CE362, 2025-26 ODD)

This file explains every practical in the course **CSUC301 – Machine Learning**. It is a companion to the
code files in this repository and to the reference document:

> **2025-26-ODD-CE362-ML-PracticalList.pdf**

Each section below covers: what the practical does, the algorithm/method, the dataset, key concepts,
evaluation metrics, and the expected deliverables.

---

## Practical 1 — Exploratory Data Analysis (EDA) on Telco Customer Churn

**Objective:** Perform a comprehensive exploratory investigation of a telecom customer dataset to
understand customer behavior patterns and identify factors contributing to customer churn, before
building any predictive model.

**Dataset:** IBM Telco Customer Churn Dataset (`dataset.csv`)
- Contains demographic information, service details, billing information, and churn status.
- Mix of numerical and categorical attributes.

**What the code does:**
- Loads the dataset and reports shape (number of observations and attributes).
- Categorizes attributes into numerical and categorical data types.
- Checks for missing, inconsistent, or invalid entries.
- Identifies attributes requiring preprocessing.
- Analyzes the distribution of customers across demographic groups.
- Identifies customer segments with higher attrition rates.
- Investigates association of services with retention/dissatisfaction.
- Compares churn behavior across contract types and senior citizens.
- Checks class balance (churn vs non-churn) and discusses implications.
- Generates visualizations (count plots, histograms, correlation heatmap).
- Produces top-5 business observations for management.

**Key concepts:** Data understanding, data types, missing values, class imbalance, univariate &
bivariate analysis, data visualization and storytelling.

**Deliverables:** Analytical report summarizing key findings, visual observations, churn patterns,
class imbalance observations, and actionable business recommendations.

---

## Practical 2 — Linear Regression (from scratch + library comparison)

**Objective:** Develop a predictive solution that learns the relationship between building design
characteristics and heating load using fundamental mathematical principles, without relying on
pre-built ML models. Then compare with a library-based implementation.

**Dataset:** UCI Energy Efficiency dataset (768 building instances)
- Features: Relative Compactness, Surface Area, Wall Area, Roof Area, Overall Height, Orientation,
  Glazing Area, Glazing Area Distribution.
- Target: Heating Load (Y1). (Extension: Cooling Load Y2.)

**What the code does (Part A — from scratch, NumPy only):**
- Mathematical modelling: represents relationship as `y = X·w + b`.
- Manually implements weight & bias initialization.
- Implements forward propagation (prediction = X·w + b).
- Implements loss calculation: Mean Squared Error (MSE) = (1/n)Σ(y_pred − y)².
- Implements gradient descent: computes gradients dMSE/dw and dMSE/db, updates weights.
- Trains across iterations; plots loss per iteration to show convergence.
- Investigates effect of feature normalization on prediction performance.
- (Extension) Predicts Cooling Load (Y2).

**What the code does (Part B — library):**
- Uses `sklearn.linear_model.LinearRegression`.
- Compares training time, prediction accuracy (MSE/RMSE/R²), and implementation complexity
  with the manual solution.

**Key concepts:** Ordinary Least Squares, gradient descent, cost function (MSE), feature
normalization, bias-variance, underfitting/overfitting.

---

## Practical 3 — Logistic Regression (Diabetes Risk Prediction)

**Objective:** Develop a binary classification solution to estimate the likelihood of diabetes
occurrence from patient health measurements, handling class imbalance and providing reliable
decision support.

**Dataset:** Pima Indians Diabetes Database (`diabetes.csv`)
- Features: Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree
  Function, Age.
- Target: Outcome (0 = non-diabetic, 1 = diabetic).

**What the code does:**
- Loads and explores the dataset; checks class balance (Outcome distribution).
- Handles invalid/zero entries in medical fields (e.g., Glucose=0, BMI=0) via preprocessing.
- Splits data into train/test (stratified).
- Implements logistic regression using `sklearn.linear_model.LogisticRegression`.
- Trains the model; predicts probabilities and class labels.
- Evaluates using: Confusion Matrix, Accuracy, Precision, Recall, F1-score.
- Investigates the impact of classification thresholds on precision and recall.
- Analyzes incorrectly classified records.
- Visualizes predictive performance (confusion matrix heatmap, ROC curve).
- Discusses false positives vs false negatives in a healthcare setting.

**Key concepts:** Sigmoid function, log-odds, maximum likelihood estimation, decision threshold,
confusion matrix, precision-recall trade-off, class imbalance, ROC-AUC.

**Note:** For a "from scratch" version, one would manually implement the sigmoid hypothesis,
cross-entropy loss `−[y·log(p) + (1−y)·log(1−p)]`, and gradient ascent on log-likelihood. The
repository code uses scikit-learn for reliability and includes comments explaining the underlying math.

---

## Practical 4 — Supervised Classification: KNN, SVM, Decision Tree (+ Random Forest self-study)

**Objective:** Implement and compare three fundamental supervised classification algorithms
— K-Nearest Neighbours (KNN), Support Vector Machine (SVM), and Decision Tree (DT) — on a
numerical dataset, using standard metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC).

**Dataset:** Breast Cancer Wisconsin (Diagnostic) — `sklearn.datasets.load_breast_cancer()`
- 569 samples, 30 numerical features, 2 classes: Malignant (M) / Benign (B).
- Mildly imbalanced (357 Benign, 212 Malignant).

**Part A — KNN:**
- Classifies a test sample by finding the K closest training samples (Euclidean distance) and
  majority voting.
- Lazy learner: no explicit training phase; high memory cost at inference.
- Tunes K via cross-validation (K = 1, 3, 5, ..., 21); plots accuracy vs K.
- Evaluates with Accuracy, Precision, Recall, F1-score, Confusion Matrix.

**Part B — SVM:**
- Finds the optimal hyperplane maximizing the margin between classes.
- Support vectors are points on the margin boundary.
- For non-linearly separable data, uses the kernel trick to map features to higher-dimensional
  space.
- Uses `sklearn.svm.SVC` with kernels: RBF (default), linear, poly.
- Tunes C (regularisation) and γ (gamma) via GridSearchCV (5-fold CV).
- Evaluates with the same metrics.

**Part C — Decision Tree:**
- Recursively splits the dataset on the feature/threshold that best separates classes.
- Uses Gini impurity or Information Gain (Entropy) as split criterion.
- Uses `sklearn.tree.DecisionTreeClassifier`.
- Tunes `max_depth` to control overfitting; visualizes tree via `plot_tree()`.
- Reports feature importance.

**Self-Study — Random Forest:**
- Ensemble of N independent Decision Trees on bootstrap samples (bagging + random subspace).
- Final prediction = majority vote.
- Reduces variance, resists overfitting, provides built-in feature importance.
- Compares RF accuracy with KNN, SVM, DT.

**Evaluation measures:** Confusion Matrix (TP, TN, FP, FN), Accuracy, Precision, Recall, F1,
Specificity, ROC Curve & AUC, k-Fold Stratified Cross-Validation.

**Preprocessing:** StandardScaler (Z-score) — mandatory for KNN & SVM; train_test_split
(test_size=0.2, random_state=42) identical for all algorithms.

---

## Practical 5 — Unsupervised Clustering: K-Means & DBSCAN (+ Hierarchical self-study)

**Objective:** Implement and compare two clustering algorithms on a numerical dataset without using
class labels during training. Evaluate cluster quality using internal measures (Silhouette, Elbow,
DBI) and external measures (ARI, NMI — true labels only for post-hoc validation).

**Dataset:** Iris — `sklearn.datasets.load_iris()`
- 150 samples, 4 numerical features, 3 true classes (Setosa, Versicolor, Virginica).
- True labels withheld during clustering; used only after clustering for ARI/NMI.

**Part A — K-Means:**
- Partitions data into K clusters by iteratively assigning points to nearest centroid and
  recomputing centroids.
- Initializes centroids with K-Means++.
- Chooses optimal K via: (i) Elbow Method — plot SSE/inertia vs K (2 to 10); (ii) Silhouette
  Score vs K.
- Evaluates with SSE, Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index.
- Visualizes clusters via 2D PCA scatter plot with centroids marked.
- Limitation: assumes spherical clusters, sensitive to outliers, K must be specified.

**Part B — DBSCAN:**
- Defines clusters as dense regions separated by low-density regions; sparse points = noise.
- Key concepts: ε (eps = neighbourhood radius), MinPts (min points for a core point), Core Point,
  Border Point, Noise Point.
- Algorithm: for each unvisited point, retrieve ε-neighbourhood; if ≥ MinPts → core point,
  expand cluster via density-reachability; else noise.
- Uses `sklearn.cluster.DBSCAN(eps=ε, min_samples=MinPts)`.
- Tunes ε via K-Distance Graph (sorted distance to Kth nearest neighbour; knee = optimal ε).
- MinPts rule of thumb: 2 × n_features.
- Evaluates with Silhouette Score (ignoring noise), DBI, ARI, NMI.
- Advantage: arbitrary-shaped clusters, automatic outlier detection, no K needed.

**Self-Study — Hierarchical Clustering:**
- Agglomerative (bottom-up): each point starts as its own cluster; iteratively merges closest
  clusters; result = dendrogram.
- Uses `sklearn.cluster.AgglomerativeClustering(n_clusters=K, linkage='ward')` and
  `scipy.cluster.hierarchy.dendrogram()`.
- Linkage methods: Single (min distance), Complete (max distance), Average (avg distance), Ward
  (minimises within-cluster variance).
- Cuts dendrogram at chosen height to get K clusters.

**Comparison table:** Model | Silhouette | DBI | ARI | NMI | # Clusters | Best Params (K-Means, DBSCAN, Hierarchical).

---

## Practical 6 — Feedforward Neural Network (from scratch NumPy + Keras/TensorFlow)

**Objective:** Implement a feedforward NN for classification on a numerical dataset — first from
scratch using NumPy, then using Keras/TensorFlow — and compare both.

**Dataset:** Numerical dataset (e.g., Iris `load_iris()`, or Breast Cancer Wisconsin).

**Part A — NN from scratch (NumPy only, no ML/DL libraries):**
- Fixed architecture: Input → Hidden Layer 1 (ReLU, 4 neurons) → Hidden Layer 2 (ReLU, 3 neurons)
  → Output (Sigmoid/Softmax).
- Manually codes: weight & bias initialization, forward propagation, activations (ReLU, Sigmoid,
  Softmax), loss (Cross-Entropy / MSE), backpropagation, gradient descent weight update.
- Draws/labels architecture diagram (neurons, weights, biases, activations per layer).
- Trains on dataset; plots loss and accuracy per epoch.
- Traces a single data point through the network (manual forward pass calculation).

**Part B — NN with library (Keras Sequential API):**
- Identical architecture using `tf.keras.Sequential`.
- Same dataset and train/test split as Part A.
- Compares training time, accuracy, loss, and ease of implementation.

**Key concepts:** Forward propagation, activation functions (ReLU addresses vanishing gradient vs
Sigmoid), backpropagation (chain rule), gradient descent, learning rate (too high = divergence,
too low = slow convergence), MSE vs Cross-Entropy, epochs/batch size/iterations.

**Post-lab:** Configurable hidden layers, Dropout layer, Adam/SGD/RMSprop optimizers, confusion
matrix & classification report, weight initialization methods (Zero/Random/Xavier/He).

---

## Practical 7 — NN on Two Modalities: Image (MNIST) & Text (20 Newsgroups)

**Objective:** Implement and evaluate a NN separately on image data and text data; analyze NN
performance on each modality.

**Part A — Image (MNIST Handwritten Digits):**
- 70,000 samples (60k train / 10k test), 28×28 grayscale, 10 classes (digits 0–9).
- Source: `keras.datasets.mnist.load_data()`.
- Preprocessing: normalize pixels to [0,1] (/255.0), flatten 28×28 → 784-d vector, one-hot encode.
- Architecture: Input (784) → Hidden 1 (32, ReLU) → Hidden 2 (16, ReLU) → Output (10, Softmax).
- Categorical Cross-Entropy loss, Adam optimizer.
- Plots training & validation loss/accuracy per epoch.
- Records test accuracy, precision, recall, F1-score; saves for CNN comparison (Practical 8).

**Part B — Text (20 Newsgroups):**
- 18,846 documents across 20 categories.
- Source: `sklearn.datasets.fetch_20newsgroups(subset='all', remove=('headers','footers','quotes'))`.
- Preprocessing: TF-IDF vectorization (max_features=5000, stop_words='english'), normalize,
  one-hot encode labels.
- Same architecture: Input → Hidden 1 (32, ReLU) → Hidden 2 (16, ReLU) → Output (20, Softmax).
- Categorical Cross-Entropy, Adam.
- Records test metrics; saves as NN baseline for RNN/LSTM comparison (Practical 9).

**Key concepts:** Flattening loses spatial structure; Softmax for multi-class; Categorical
Cross-Entropy; limitations of plain NN on spatial (image) and sequential (text) data — motivates
CNN and RNN/LSTM.

---

## Practical 8 — CNN for MNIST vs Plain NN (Practical 7 Part A)

**Objective:** Design and implement a CNN for MNIST image classification and compare with the plain
NN from Practical 7 Part A (accuracy, training behavior, parameter efficiency, spatial feature
capture).

**Dataset:** MNIST (same as Practical 7 Part A).

**CNN Architecture (fixed):**
- Conv Layer 1: 32 filters, 3×3 kernel, ReLU → MaxPooling 2×2
- Conv Layer 2: 64 filters, 3×3 kernel, ReLU → MaxPooling 2×2
- Flatten: 5×5×64 = 1600-d vector
- Dense Hidden 1: 32 neurons, ReLU
- Dense Hidden 2: 16 neurons, ReLU
- Output: 10 neurons, Softmax
- Compile: Adam, Categorical Cross-Entropy, Accuracy.

**Preprocessing for CNN:** Reshape to (28, 28, 1) — retain spatial structure (do NOT flatten);
normalize /255.0; one-hot labels; identical train/test split as P7 Part A.

**Comparison:** Test Accuracy, Precision, Recall, F1-score, # trainable parameters, training time
per epoch. CNN vs NN table.

**Key concepts:** CNN exploits spatial structure & parameter sharing (translation invariance);
convolution, pooling, receptive field; ReLU after Conv introduces non-linearity (without it,
network = linear); more filters = more features but more params; Dropout & data augmentation
reduce overfitting.

**Post-lab:** Visualize feature maps (Conv Layer 1 activations); Dropout(0.25) after MaxPooling &
Dropout(0.5) before output; Data Augmentation (ImageDataGenerator: rotation ±10°, shift ±10%);
CIFAR10 color-image extension.

---

## Practical 9 — Simple RNN & LSTM for Text Classification (20 Newsgroups + Word2Vec)

**Objective:** Implement and evaluate Simple RNN and LSTM for text classification on 20 Newsgroups
using Word2Vec embeddings; compare against plain NN baseline (Practical 7 Part B).

**Word2Vec Preprocessing:**
- Tokenize documents; build vocabulary from training corpus.
- Load pre-trained Google News Word2Vec vectors (300-d).
- Pad/truncate each document to fixed sequence length T = 200 tokens; shape per sample (200, 300).
- Word2Vec preserves semantic similarity (king − man + woman ≈ queen) and word order.

**Part A — Simple RNN:**
- Architecture: Embedding (Word2Vec, 300-d) → SimpleRNN (64 units, tanh) → Dense H1 (3, ReLU)
  → Dense H2 (4, ReLU) → Output (20, Softmax).
- Hidden state: hₜ = tanh(Wₓ·eₜ + Wₕ·hₜ₋₁ + b). Only final hₜ passed to classifier.
- Adam, Categorical Cross-Entropy.
- Limitation: vanishing gradient for long sequences.

**Part B — LSTM:**
- Architecture: Embedding (300-d) → LSTM (64 units) → Dense H1 (3, ReLU) → Dense H2 (4, ReLU)
  → Output (20, Softmax).
- LSTM gates: Forget (fₜ), Input (iₜ), Cell update (cₜ), Output (oₜ).
- Cell state cₜ = long-term memory; hidden hₜ = short-term memory.
- Additive gradient flow solves vanishing gradient.

**Comparison (NN vs RNN vs LSTM):** Same dataset & split; Test Accuracy, Precision, Recall,
F1-score, training time, # trainable parameters.

**Key concepts:** Word2Vec advantage over TF-IDF for sequential tasks; why only final hₜ used;
sequence length T effect; Bidirectional LSTM; LSTM gates; t-SNE visualization of embeddings.

---

## Practical 10 — Case Studies

### Case Study 1 — Autonomous Warehouse Robot Navigation (Reinforcement Learning)

**Objective:** Develop an autonomous agent that learns an optimal navigation strategy in a
grid-based warehouse through repeated interaction (no historical "correct routes" — RL).

**Environment:** Grid warehouse with cells: S (Start), G (Delivery), C (Charging), O (Obstacle),
R (Restricted), E (Empty).

**Actions:** Move Up / Down / Left / Right.

**Rewards:**
| Event | Reward |
|-------|--------|
| Reach Delivery Station | +100 |
| Reach Charging Station | +20 |
| Move to Empty Cell | −1 |
| Enter High-Traffic Zone | −10 |
| Hit Obstacle | −20 |
| Enter Restricted Area | −50 |

**Tasks:**
1. Environment analysis (locations attracting/avoiding agent; shortest path vs highest reward).
2. Learning behaviour (performance across episodes; convergence; exploration patterns).
3. Reward engineering (effect of obstacle penalty, charging reward; reward sensitivity).
4. Exploration vs exploitation (too low = suboptimal policy; too high = slow convergence).
5. Policy evaluation (avg reward/episode; steps to destination; restricted-area visits).

**Visualizations:** Episode vs Total Reward; Episode vs Steps; State-value heatmap; Action-value
heatmap; Optimal policy visualization; Exploration rate vs performance.

**Advanced:** Dynamic obstacles — does the learned policy remain effective? Retraining needed?
Adaptation to changing environments?

**Algorithm:** Q-Learning (model-free RL) — Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') − Q(s,a)].
ε-greedy exploration decayed over episodes.

---

### Case Study 2 — AI Resume Screening & Gap Analysis System (Agentic AI)

**Objective:** Design an agentic AI system that evaluates a candidate's resume against a job
profile and generates an assessment report (matching skills, gaps, recommendations).

**Inputs:** Candidate Resume (PDF) + Job Profile (PDF/Text).

**Agent Architecture (5 agents):**
1. **Resume Analysis Agent** — extracts candidate info (education, skills, projects,
   certifications, experience); outputs structured candidate summary.
2. **Job Requirement Analysis Agent** — extracts required skills, preferred skills, experience,
   responsibilities; outputs structured job profile.
3. **Matching Agent** — compares resume vs job profile; identifies matching skills; calculates
   suitability score; outputs skill matching report.
4. **Gap Analysis Agent** — identifies missing skills, project experience, certifications;
   outputs gap analysis report.
5. **Recommendation Agent** — generates recommendations for resume improvement, skill
   enhancement, project additions, experience improvement; outputs improvement roadmap.

**Expected outputs:** Candidate Profile Summary; Job Profile Summary; Skill Matching Report
(matching/missing skills, suitability score); Gap Analysis Report (technical/experience/project
gaps); Resume Improvement Recommendations (high priority).

**Key concepts:** Information extraction, skill categorization, similarity/matching scoring,
gap analysis, agentic workflow, LLM-based reasoning (optional via transformers).

---

## How to Use This File

Read each section alongside its corresponding code file in this repository. Every code file
contains inline comments explaining each step. Fill in result tables (marked `___`) with values
obtained from your runs, and write the short analyses described in each practical's "Post
Laboratory Work" section.
