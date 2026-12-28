# Introduction to ML with Python: 3D Visual Edition

A study fork of the code for **Introduction to Machine Learning with Python** by [Andreas Mueller](https://github.com/amueller) and Sarah Guido. Original repository: [amueller/introduction_to_ml_with_python](https://github.com/amueller/introduction_to_ml_with_python). The book, notebooks and `mglearn` library are their work. This edition adds a flat file layout, extra tools and 360° visuals. The book itself is not included.

## Quick start

    pip install -r requirements.txt
    jupyter notebook
    pytest -q
    python mg_cli.py list-figures

`import mglearn` works as before: `mglearn.py` loads the `mg_*.py` modules.

## Notebooks

| File | Topic |
|---|---|
| 01-introduction | Basics, Iris |
| 02-supervised-learning | k-NN, linear models, trees, SVM, neural nets |
| 03-unsupervised-learning | Scaling, PCA, NMF, clustering |
| 04-representing-data-feature-engineering | Encoding, binning, feature selection |
| 05-model-evaluation-and-improvement | Cross-validation, grid search, metrics |
| 06-algorithm-chains-and-pipelines | Pipelines |
| 07-working-with-text-data | Bag of words, TF-IDF, topics |
| 08-conclusion | Next steps |
| 09-boosting | Boosting |
| 10-chemistry-examples | ML on chemistry problems |

## 360° 3D diagrams, charts and graphs

### ML pipeline diagram

![ML pipeline diagram](viz3d_pipeline.gif)

### k-NN probability surface

![k-NN probability surface](viz3d_knn.gif)

### RBF SVM decision function

![RBF SVM decision function](viz3d_svm.gif)

### Linear regression plane

![Linear regression plane](viz3d_regression.gif)

### Gradient descent

![Gradient descent](viz3d_gradient.gif)

### PCA of Iris

![PCA of Iris](viz3d_pca.gif)

### k-Means clustering

![k-Means clustering](viz3d_kmeans.gif)

### Grid search surface

![Grid search surface](viz3d_gridsearch.gif)

### Model accuracy chart

![Model accuracy chart](viz3d_models.gif)

### Arrhenius surface

![Arrhenius surface](viz3d_arrhenius.gif)

### Ideal gas surface

![Ideal gas surface](viz3d_idealgas.gif)

| Model (breast cancer data, 5-fold CV) | Accuracy |
|---|---|
| Logistic regression | 98.07% |
| SVM | 97.36% |
| k-NN | 96.49% |
| Random forest | 96.31% |
| Gradient boosting | 96.31% |
| Decision tree | 91.74% |

## Numerical equations

**Linear regression and least squares**

$$\hat{y}=w^\top x+b,\qquad J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2$$

**Ridge and Lasso**

$$J_{ridge}=\sum_i (y_i-\hat y_i)^2+\alpha\lVert w\rVert_2^2,\qquad J_{lasso}=\frac{1}{2n}\sum_i (y_i-\hat y_i)^2+\alpha\lVert w\rVert_1$$

**Gradient descent**

$$w_{t+1}=w_t-\eta\,\nabla J(w_t)$$

**Logistic regression**

$$P(y=1\mid x)=\frac{1}{1+e^{-(w^\top x+b)}}$$

**k-NN distance**

$$d(x,x')=\sqrt{\sum_{j=1}^{p}(x_j-x'_j)^2}$$

**RBF kernel**

$$K(x,x')=\exp\left(-\gamma\lVert x-x'\rVert^2\right)$$

**Gini impurity**

$$G=1-\sum_{k}p_k^2$$

**Standardization and min-max scaling**

$$z=\frac{x-\mu}{\sigma},\qquad x'=\frac{x-x_{min}}{x_{max}-x_{min}}$$

**PCA**

$$C=\frac{1}{n-1}X^\top X,\qquad Cv=\lambda v \quad (X\ \text{centred})$$

**k-Means objective**

$$\min\sum_{k=1}^{K}\sum_{x_i\in C_k}\lVert x_i-\mu_k\rVert^2$$

**Classification metrics**

$$\text{Precision}=\frac{TP}{TP+FP},\quad \text{Recall}=\frac{TP}{TP+FN},\quad F_1=\frac{2PR}{P+R}$$

**TF-IDF (scikit-learn default, before normalization)**

$$\text{tfidf}(t,d)=\text{tf}(t,d)\left(\ln\frac{1+n}{1+\text{df}(t)}+1\right)$$

## Chemical equations

**Combustion of propane** (balanced in notebook 10)

$$\mathrm{C_3H_8 + 5\,O_2 \rightarrow 3\,CO_2 + 4\,H_2O}$$

**Acid-base buffer**

$$\mathrm{CH_3COOH \rightleftharpoons CH_3COO^- + H^+}$$

**Daniell cell** (an example 2-electron cell with E° ≈ 1.10 V)

$$\mathrm{Zn(s) + Cu^{2+}(aq) \rightarrow Zn^{2+}(aq) + Cu(s)}$$

## Physical chemistry formulas

| Law | Formula |
|---|---|
| Arrhenius | $k=Ae^{-E_a/RT}$ |
| Ideal gas | $PV=nRT$ |
| Molar mass | $M=\sum_e n_e m_e$ |
| Beer-Lambert | $A=\varepsilon\ell c$ |
| Henderson-Hasselbalch | $\mathrm{pH}=\mathrm{p}K_a+\log_{10}\dfrac{[\mathrm{A^-}]}{[\mathrm{HA}]}$ |
| Van't Hoff | $\ln K=-\dfrac{\Delta H^\circ}{RT}+\dfrac{\Delta S^\circ}{R}$ |
| Nernst | $E=E^\circ-\dfrac{RT}{nF}\ln Q$ |

## GitHub Actions and Android

GitHub runs workflows only from `.github/workflows/`, so in this flat layout they are stored as inactive `workflow-*.yml` files. To enable one, on GitHub choose **Add file → Create new file**, name it `.github/workflows/tests.yml` and paste the contents.

The Android app source is in `android-app-source.zip`. The APK workflow unzips it before building.

## More

- Punjabi summary: [README.pa.md](README.pa.md)
- Text chapter: download the [aclImdb dataset](http://ai.stanford.edu/~amaas/data/sentiment/) separately into `data/aclImdb`.
