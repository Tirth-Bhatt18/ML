# Syntax & Library Guide — ML Practicals (CE362, 2025-26 ODD)

This guide summarizes the Python syntax and libraries used across all practical code files. Use it as a
quick reference while reading or modifying the code.

---

## 1. Python Basics (used everywhere)

### Variables & data types
```python
x = 10                     # int
y = 3.14                   # float
name = "ML"                # str
flag = True                # bool
lst = [1, 2, 3]            # list (ordered, mutable)
tup = (1, 2, 3)            # tuple (ordered, immutable)
s = {1, 2, 3}              # set (unordered, unique)
d = {"key": "value"}       # dict (key-value mapping)
```

### Control flow
```python
if condition:
    # block
elif condition2:
    # block
else:
    # block

for i in range(5):         # 0..4
    print(i)

for item in iterable:
    print(item)

while condition:
    # block
```

### Functions
```python
def func_name(param1, param2=default):
    """Docstring explaining what the function does."""
    result = param1 + param2
    return result

# lambda (anonymous) function
square = lambda x: x ** 2
```

### List / dict comprehensions
```python
squares = [x**2 for x in range(10)]
even_squares = [x**2 for x in range(10) if x % 2 == 0]
mapping = {x: x**2 for x in range(5)}
```

### Exception handling
```python
try:
    risky_operation()
except FileNotFoundError as e:
    print("File not found:", e)
except Exception as e:
    print("Error:", e)
finally:
    cleanup()
```

---

## 2. NumPy — numerical computing

**Import:** `import numpy as np`

### Array creation
```python
arr = np.array([1, 2, 3])                    # 1-D array
mat = np.array([[1, 2], [3, 4]])             # 2-D array
zeros = np.zeros((3, 4))                     # 3x4 matrix of zeros
ones = np.ones((2, 5))                       # 2x5 matrix of ones
eye = np.eye(4)                              # 4x4 identity matrix
rng = np.random.rand(3, 3)                   # uniform [0,1)
randn = np.random.randn(3, 3)                # standard normal
arange = np.arange(0, 10, 2)                 # [0, 2, 4, 6, 8]
linspace = np.linspace(0, 1, 5)              # 5 points from 0 to 1
```

### Attributes
```python
arr.shape        # dimensions
arr.dtype        # data type
arr.ndim         # number of axes
arr.size         # total elements
arr.T            # transpose
arr.reshape(3, 4)  # new shape (must match size)
```

### Indexing & slicing
```python
arr[0]           # first element
arr[1:4]         # slice elements 1..3
mat[0, 1]        # row 0, col 1
mat[0, :]        # entire row 0
mat[:, 1]        # entire column 1
mat[mat > 0]     # boolean masking: all positive values
```

### Math operations (element-wise by default)
```python
a + b, a - b, a * b, a / b, a ** 2
np.add(a, b), np.subtract(a, b), np.multiply(a, b), np.divide(a, b)
np.sum(arr), np.mean(arr), np.std(arr), np.var(arr)
np.min(arr), np.max(arr), np.argmin(arr), np.argmax(arr)
np.dot(a, b)             # dot product / matrix multiply
a @ b                    # matrix multiplication (Python 3.5+)
np.matmul(a, b)
np.transpose(arr)
np.linalg.inv(mat)       # matrix inverse
np.linalg.det(mat)       # determinant
np.linalg.eig(mat)       # eigenvalues/eigenvectors
```

### Linear algebra (used in Linear Regression from scratch)
```python
# Normal equation: w = (X^T X)^{-1} X^T y
XTX_inv = np.linalg.inv(X.T @ X)
w = XTX_inv @ X.T @ y

# Pseudo-inverse (safer when X^T X is singular)
w = np.linalg.pinv(X.T @ X) @ X.T @ y
```

### Random seed (reproducibility)
```python
np.random.seed(42)
```

---

## 3. Pandas — data manipulation

**Import:** `import pandas as pd`

### Load data
```python
df = pd.read_csv("file.csv")
df = pd.read_excel("file.xlsx")
df = pd.read_csv("file.csv", sep="\t")   # custom delimiter
```

### Inspect
```python
df.head()          # first 5 rows
df.tail()          # last 5 rows
df.shape           # (rows, cols)
df.info()          # data types, non-null counts
df.describe()      # statistical summary
df.columns         # column names
df.dtypes          # data type per column
df.isnull().sum()  # missing values per column
df.duplicated().sum()  # duplicate rows
df.nunique()       # unique count per column
df.value_counts()  # frequency of values (for a column: df['col'].value_counts())
```

### Cleaning
```python
df.dropna()                    # drop rows with any NaN
df.dropna(subset=['col1'])     # drop rows where col1 is NaN
df.fillna(0)                   # fill NaN with 0
df.fillna(df['col'].mean())    # fill with column mean
df.drop_duplicates()           # remove duplicate rows
df.rename(columns={'old': 'new'})  # rename column
df['col'] = df['col'].astype(int)  # type casting
df = df[df['col'] > 0]         # filter rows
```

### Selection
```python
df[['col1', 'col2']]           # multiple columns
df.loc[0:4, 'col1']            # label-based indexing (rows 0-4, col1)
df.iloc[0:5, 1:3]              # position-based indexing
df.query("age > 25")           # query with string expression
df.sort_values('col', ascending=False)
df.groupby('col1')['col2'].mean()   # groupby aggregation
df.pivot_table(values='col2', index='col1', aggfunc='mean')
df.merge(df2, on='key')        # join/merge two dataframes
df.join(df2)                   # join on index
pd.concat([df1, df2])          # stack dataframes
df.apply(func, axis=1)         # apply function row-wise
df['new'] = df['a'] + df['b']  # create new column
```

### Categorical handling
```python
pd.get_dummies(df['col'])      # one-hot encoding
df['col'] = df['col'].astype('category')
df['col'].cat.codes            # encode categories as integers
```

---

## 4. Matplotlib — plotting

**Import:** `import matplotlib.pyplot as plt`

### Basic plots
```python
plt.plot(x, y)                                 # line plot
plt.scatter(x, y, c='red', label='points')     # scatter plot
plt.bar(categories, values)                    # bar chart
plt.hist(data, bins=10)                        # histogram
plt.pie(values, labels=labels)                 # pie chart
```

### Customization
```python
plt.figure(figsize=(8, 6))
plt.title("Plot Title", fontsize=14)
plt.xlabel("X Axis Label")
plt.ylabel("Y Axis Label")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='best')
plt.tight_layout()
plt.savefig("plot.png", dpi=300)
plt.show()
plt.clf()          # clear current figure
plt.close()        # close figure (free memory)
```

### Subplots
```python
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(x, y)
axes[0, 1].scatter(x, y)
```

### Annotations
```python
plt.annotate('text', xy=(x, y), xytext=(x+1, y+1),
             arrowprops=dict(arrowstyle='->'))
plt.axvline(x=5, color='r', linestyle='--', label='threshold')
plt.axhline(y=0, color='k', linestyle='-')
```

---

## 5. Seaborn — statistical visualization

**Import:** `import seaborn as sns`

```python
sns.set_style("whitegrid")
sns.set_palette("husl")

sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues')
sns.countplot(x='category', data=df)
sns.histplot(data=df, x='col', kde=True)
sns.boxplot(x='group', y='value', data=df)
sns.scatterplot(x='x', y='y', hue='category', data=df)
sns.pairplot(df, hue='target')
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
```

---

## 6. Scikit-learn — machine learning

**Import pattern:** `from sklearn.module import ClassName`

### Data splitting
```python
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')

param_grid = {'C': [0.1, 1, 10], 'gamma': [0.001, 0.01]}
grid = GridSearchCV(model, param_grid, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)
print(grid.best_params_, grid.best_score_)
```

### Preprocessing
```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder

scaler = StandardScaler()          # Z-score: (x - mean) / std
X_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

scaler = MinMaxScaler()            # scale to [0, 1]
X_scaled = scaler.fit_transform(X_train)

le = LabelEncoder()
y_encoded = le.fit_transform(y)    # string labels -> integers
```

### Metrics
```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score
)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]   # probabilities for class 1

print(accuracy_score(y_test, y_pred))
print(precision_score(y_test, y_pred))
print(recall_score(y_test, y_pred))
print(f1_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(roc_auc_score(y_test, y_prob))

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# Clustering metrics (internal - no labels needed)
sil = silhouette_score(X, labels)
dbi = davies_bouldin_score(X, labels)
chi = calinski_harabasz_score(X, labels)

# Clustering metrics (external - needs true labels)
ari = adjusted_rand_score(y_true, y_pred)
nmi = normalized_mutual_info_score(y_true, y_pred)
```

---

## 7. Scikit-learn — Supervised models used in Practicals

### Linear Regression (Practical 2 library part)
```python
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(model.coef_, model.intercept_)   # slope & intercept
```

### Logistic Regression (Practical 3)
```python
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
```

### K-Nearest Neighbours (Practical 4)
```python
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier(n_neighbors=5)   # K=5
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

### Support Vector Machine (Practical 4)
```python
from sklearn.svm import SVC
model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
# kernels: 'linear', 'rbf', 'poly', 'sigmoid'
```

### Decision Tree (Practical 4)
```python
from sklearn.tree import DecisionTreeClassifier, plot_tree
model = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(model.feature_importances_)
plot_tree(model, feature_names=feature_names, class_names=class_names, filled=True)
```

### Random Forest (Practical 4 self-study)
```python
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print(model.feature_importances_)
```

### K-Means (Practical 5)
```python
from sklearn.cluster import KMeans
model = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
labels = model.fit_predict(X)
print(model.cluster_centers_)   # centroids
print(model.inertia_)           # SSE
```

### DBSCAN (Practical 5)
```python
from sklearn.cluster import DBSCAN
model = DBSCAN(eps=0.5, min_samples=5)
labels = model.fit_predict(X)
# label == -1 indicates noise point
```

### Hierarchical Clustering (Practical 5 self-study)
```python
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

model = AgglomerativeClustering(n_clusters=3, linkage='ward')
labels = model.fit_predict(X)

Z = linkage(X, method='ward')
dendrogram(Z)
```

### PCA (dimensionality reduction / visualization)
```python
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)
print(pca.explained_variance_ratio_)
```

---

## 8. Scikit-learn — Datasets used in Practicals

```python
from sklearn.datasets import (
    load_iris, load_breast_cancer, load_wine,
    fetch_20newsgroups, make_moons, make_circles, make_blobs
)

iris = load_iris()                    # Practical 5, 6
X, y = iris.data, iris.target
feature_names = iris.feature_names
target_names = iris.target_names

cancer = load_breast_cancer()         # Practical 4
X, y = cancer.data, cancer.target

newsgroups = fetch_20newsgroups(
    subset='all', remove=('headers', 'footers', 'quotes')
)
# newsgroups.data = text, newsgroups.target = labels

moons = make_moons(n_samples=300, noise=0.05)   # Practical 5 non-convex demo
circles = make_circles(n_samples=300, noise=0.05, factor=0.5)
blobs = make_blobs(n_samples=300, centers=4)
```

---

## 9. TensorFlow / Keras — deep learning (Practicals 6, 7, 8, 9)

**Import:** `import tensorflow as tf` / `from tensorflow import keras` / `from tensorflow.keras import layers, models`

### Sequential model
```python
model = keras.Sequential([
    layers.Dense(32, activation='relu', input_shape=(784,)),
    layers.Dense(16, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(X_train, y_train,
                    epochs=10, batch_size=32,
                    validation_split=0.2, verbose=1)

loss, acc = model.evaluate(X_test, y_test, verbose=0)
y_prob = model.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)
```

### Common layers
```python
layers.Dense(units, activation='relu|sigmoid|softmax')   # fully connected
layers.Dropout(rate=0.3)                                 # regularization
layers.Flatten()                                         # flatten input
layers.Reshape((28, 28, 1))                              # reshape for CNN
layers.Conv2D(filters=32, kernel_size=(3,3), activation='relu', input_shape=(28,28,1))
layers.MaxPooling2D(pool_size=(2,2))
layers.SimpleRNN(units=64, activation='tanh')
layers.LSTM(units=64)
layers.Bidirectional(layers.LSTM(64))
layers.Embedding(input_dim=vocab_size, output_dim=300, input_length=200)
```

### Optimizers
```python
keras.optimizers.Adam(learning_rate=0.001)
keras.optimizers.SGD(learning_rate=0.01)
keras.optimizers.RMSprop(learning_rate=0.001)
```

### Loss functions
```python
'categorical_crossentropy'   # multi-class, one-hot labels
'sparse_categorical_crossentropy'  # multi-class, integer labels
'binary_crossentropy'        # binary classification
'mse'                        # regression
```

### Callbacks
```python
from tensorflow.keras.callbacks import EarlyStopping
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
model.fit(..., callbacks=[early_stop])
```

### Save / load model
```python
model.save("model.h5")
model = keras.models.load_model("model.h5")
```

### MNIST loader
```python
from tensorflow.keras.datasets import mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()
# X shape: (60000, 28, 28); y shape: (60000,)
```

### to_categorical (one-hot)
```python
from tensorflow.keras.utils import to_categorical
y_onehot = to_categorical(y, num_classes=10)
```

---

## 10. Gensim — Word2Vec (Practical 9)

**Import:** `from gensim.models import Word2Vec` / `from gensim.models import KeyedVectors`

```python
# Train Word2Vec on a corpus (list of tokenized documents)
model = Word2Vec(sentences, vector_size=300, window=5, min_count=1, workers=4)

# Load pre-trained Google News vectors (binary format)
wv = KeyedVectors.load_word2vec_format('GoogleNews-vectors-negative300.bin', binary=True)
vector = wv['word']                    # 300-d vector for a word
wv.most_similar('king', topn=5)        # similar words
```

### Keras Embedding with pre-trained Word2Vec
```python
embedding_matrix = np.zeros((vocab_size, 300))
for word, i in word_index.items():
    if word in wv:
        embedding_matrix[i] = wv[word]

embedding_layer = layers.Embedding(
    input_dim=vocab_size,
    output_dim=300,
    weights=[embedding_matrix],
    input_length=200,
    trainable=False   # freeze pre-trained embeddings
)
```

---

## 11. SciPy — hierarchical clustering (Practical 5 self-study)

**Import:** `from scipy.cluster.hierarchy import linkage, dendrogram`

```python
Z = linkage(X, method='ward')   # methods: 'single', 'complete', 'average', 'ward'
dendrogram(Z)
plt.show()
```

---

## 12. Common workflow pattern (copy-paste template)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load
df = pd.read_csv("data.csv")

# 2. Clean
df = df.dropna()

# 3. Split features/target
X = df.drop("target", axis=1).values
y = df["target"].values

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Train model
model = SomeClassifier()
model.fit(X_train, y_train)

# 7. Predict & evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 8. Plot
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d')
plt.show()
```

---

## 13. Installation

```bash
pip install -r requirements.txt
```

If TensorFlow/Keras is heavy for your environment, install only what you need:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy
# deep learning practicals only:
pip install tensorflow keras gensim
```

---

**Tip:** Every code file in this repository is heavily commented line-by-line. If a function or class is unclear, cross-reference it with the matching section in this guide and in `EXPLANATIONS.md`.
