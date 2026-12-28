# ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਪਾਇਥਨ ਨਾਲ: ਪੰਜਾਬੀ ਸਾਰ

ਇਹ ਰਿਪੋਜ਼ਟਰੀ Andreas Mueller ਅਤੇ Sarah Guido ਦੀ ਕਿਤਾਬ "Introduction to Machine Learning with Python" ਦਾ ਕੋਡ ਹੈ।
ਹੇਠਾਂ ਹਰ ਅਧਿਆਏ ਦਾ ਛੋਟਾ ਸਾਰ ਹੈ, ਅਤੇ ਇਹ ਦੱਸਿਆ ਗਿਆ ਹੈ ਕਿ ਕਿਹੜੀ ਨੋਟਬੁੱਕ ਦੇਖਣੀ ਹੈ।

## ਅਧਿਆਏ ਅਤੇ ਸਾਰ

1. **ਜਾਣ-ਪਛਾਣ** (`01-introduction.ipynb`): ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਕੀ ਹੈ, ਅਤੇ ਸਿਖਲਾਈ ਅਤੇ ਟੈਸਟ ਡੇਟਾ ਕਿਉਂ ਵੱਖ ਰੱਖੇ ਜਾਂਦੇ ਹਨ।
2. **ਸੁਪਰਵਾਈਜ਼ਡ ਲਰਨਿੰਗ** (`02-supervised-learning.ipynb`): k-NN, ਲੀਨੀਅਰ ਮਾਡਲ, ਫ਼ੈਸਲੇ ਦੇ ਰੁੱਖ, ਅਤੇ ਓਵਰਫ਼ਿਟਿੰਗ ਬਾਰੇ।
3. **ਅਨਸੁਪਰਵਾਈਜ਼ਡ ਲਰਨਿੰਗ** (`03-unsupervised-learning.ipynb`): ਕਲੱਸਟਰਿੰਗ (k-Means, DBSCAN), ਅਤੇ PCA ਵਰਗੀ ਡਾਈਮੈਨਸ਼ਨ ਘਟਾਉਣ ਦੀ ਤਕਨੀਕ।
4. **ਡੇਟਾ ਨੂੰ ਦਰਸਾਉਣਾ ਅਤੇ ਫੀਚਰ ਇੰਜੀਨੀਅਰਿੰਗ** (`04-...ipynb`): ਸ਼੍ਰੇਣੀਆਂ ਨੂੰ One-Hot ਵਿੱਚ ਬਦਲਣਾ, ਬਿਨਿੰਗ, ਅਤੇ ਨਵੇਂ ਫੀਚਰ ਬਣਾਉਣਾ।
5. **ਮਾਡਲ ਦਾ ਮੁਲਾਂਕਣ ਅਤੇ ਸੁਧਾਰ** (`05-...ipynb`): ਕ੍ਰਾਸ-ਵੈਲੀਡੇਸ਼ਨ, GridSearchCV, ਅਤੇ ਸਹੀ ਮੈਟ੍ਰਿਕ ਚੁਣਨਾ।
6. **ਐਲਗੋਰਿਦਮ ਚੇਨ ਅਤੇ ਪਾਈਪਲਾਈਨ** (`06-...ipynb`): ਕਦਮਾਂ ਨੂੰ ਇਕੱਠੇ ਜੋੜਨਾ, ਤਾਂ ਕਿ ਡੇਟਾ ਲੀਕ ਨਾ ਹੋਵੇ।
7. **ਟੈਕਸਟ ਡੇਟਾ** (`07-...ipynb`): Bag of Words, TF-IDF, ਅਤੇ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ। ਇਸ ਲਈ aclImdb ਡੇਟਾ ਵੱਖਰਾ ਡਾਊਨਲੋਡ ਕਰਨਾ ਪੈਂਦਾ ਹੈ।
9. **ਬੂਸਟਿੰਗ** (`09-boosting.ipynb`): ਗਰੇਡੀਐਂਟ ਬੂਸਟਡ ਰੁੱਖ, ਜਿੱਥੇ ਹਰ ਨਵਾਂ ਰੁੱਖ ਪਿਛਲਿਆਂ ਦੀਆਂ ਗਲਤੀਆਂ ਸੁਧਾਰਦਾ ਹੈ। XGBoost ਵਾਲਾ ਹਿੱਸਾ ਸਿਰਫ਼ ਉਦੋਂ ਚੱਲਦਾ ਹੈ ਜਦੋਂ ਉਹ ਪੈਕੇਜ ਇੰਸਟਾਲ ਹੋਵੇ।
8. **ਸਿੱਟਾ** (`08-conclusion.ipynb`): ਅੱਗੇ ਕੀ ਪੜ੍ਹਨਾ ਹੈ ਅਤੇ ਕਿਹੜੇ ਸਾਧਨ ਵਰਤਣੇ ਹਨ।

## ਇਸ ਰਿਪੋਜ਼ਟਰੀ ਦੇ ਸਾਧਨ

**ਆਪਣੇ CSV ਨਾਲ ਮਾਡਲ ਟ੍ਰੇਨ ਕਰੋ:**

    python mg_cli.py train ਮੇਰਾ_ਡੇਟਾ.csv --target ਕਾਲਮ_ਦਾ_ਨਾਮ --model forest

ਮਾਡਲ ਵਿਕਲਪ: `knn`, `logreg`, `tree`, `forest`। ਜੇ ਟੀਚਾ ਕਾਲਮ ਸ਼ਬਦਾਂ ਵਿੱਚ ਹੈ ਜਾਂ ਥੋੜ੍ਹੀਆਂ ਪੂਰੀਆਂ ਗਿਣਤੀਆਂ ਹਨ, ਤਾਂ ਇਹ ਸ਼੍ਰੇਣੀਕਰਨ ਹੈ। ਨਹੀਂ ਤਾਂ ਰੀਗ੍ਰੈਸ਼ਨ।

**ਬ੍ਰਾਊਜ਼ਰ ਡੈਮੋ:** `index.html` ਨੂੰ ਬਰਾਊਜ਼ਰ ਵਿੱਚ ਖੋਲ੍ਹੋ ਅਤੇ k-NN ਨੂੰ ਕੈਨਵਸ 'ਤੇ ਅਜ਼ਮਾਓ।

**ਚਿੱਤਰ ਬਣਾਓ:** `python mg_cli.py draw plot_pca`

**ਨੋਟਬੁੱਕਾਂ ਦੀ ਜਾਂਚ:** `python check_notebooks.py --skip-network`

## ਸ਼ੁਰੂ ਕਰਨ ਲਈ

    pip install -r requirements.txt
    pytest -q

ਅੰਗਰੇਜ਼ੀ ਵਿੱਚ ਪੂਰੀ ਜਾਣਕਾਰੀ ਲਈ `README.md` ਦੇਖੋ।

## v5 ਦੇ ਨਵੇਂ ਫੀਚਰ

* `compare`: ਤੁਹਾਡੇ CSV 'ਤੇ 6 ਮਾਡਲਾਂ ਦੀ ਤੁਲਨਾ।
* `report`: ਚਾਰਟਾਂ ਵਾਲੀ HTML ਰਿਪੋਰਟ।
* `predict`: ਸੇਵ ਕੀਤੇ ਮਾਡਲ ਨਾਲ ਨਵੇਂ ਡੇਟਾ ਦਾ ਅਨੁਮਾਨ।
* **ਫ਼ੋਨ ਤੋਂ:** GitHub 'ਤੇ CSV ਅੱਪਲੋਡ ਕਰੋ, Actions → "Train on my CSV" → Run workflow, ਫਿਰ `ml-report` ਡਾਊਨਲੋਡ ਕਰੋ।

## v6 ਦੇ ਨਵੇਂ ਫੀਚਰ

* `inspect`: CSV ਦੇ ਕਾਲਮਾਂ ਦੀ ਜਾਂਚ।
* `tune`: ਮਾਡਲ ਲਈ ਬਿਹਤਰ ਸੈਟਿੰਗਾਂ ਲੱਭਣਾ।
* `cluster`: ਮਿਲਦੀਆਂ-ਜੁਲਦੀਆਂ ਕਤਾਰਾਂ ਦੇ ਗਰੁੱਪ ਬਣਾਉਣਾ।
* ਵੈੱਬ ਡੈਮੋ ਵਿੱਚ k-Means।

## v7

    python mg_cli.py text reviews.csv --column text --target mood --out model.joblib
    python mg_cli.py outliers data.csv

Actions → "Train on my CSV": pick a task (report, inspect, compare, tune, text,
cluster, outliers) and download the `ml-results` artifact.

## v8: 3D (360°)

Open `3d.html` for a demo, or build charts from your own data:

    python mg_cli.py plot3d data.csv --target label --out chart3d.html

From a phone, choose task `plot3d` in Actions → "Train on my CSV".

## v9

    python mg_cli.py forecast sales.csv --column sales --date day --steps 14

`plot3d` now also shows 3D feature importance.

## v10

    python mg_cli.py menu                    # ਸਵਾਲ-ਜਵਾਬ ਵਾਲਾ ਮੀਨੂ (Termux)
    python mg_cli.py clean data.csv --keep label

## v11

    python mg_cli.py serve      # ਫਿਰ ਬਰਾਊਜ਼ਰ ਵਿੱਚ http://127.0.0.1:8000 ਖੋਲ੍ਹੋ

## v12

ਬਰਾਊਜ਼ਰ ਐਪ (`serve`) ਵਿੱਚ ਹੁਣ report, 3D, inspect, compare, cluster, outliers ਅਤੇ forecast ਹਨ।

## v13

    python mg_cli.py fill data.csv --target price   # ਖਾਲੀ price ਮੁੱਲ ਭਰੋ

ਬਰਾਊਜ਼ਰ ਐਪ ਅਤੇ `menu` ਵਿੱਚ ਵੀ ਉਪਲਬਧ।

## v15

Actions → "Train on my CSV": `fill` ਅਤੇ `clean` task ਵੀ।

## v16

ਬਰਾਊਜ਼ਰ ਐਪ ਵਿੱਚ "ਜੇ-ਤਾਂ ਅਨੁਮਾਨ": ਮੁੱਲ ਲਿਖੋ ਅਤੇ ਅਨੁਮਾਨ ਦੇਖੋ।

## v17

`plot3d` ਵਿੱਚ 3D correlation ਬਾਰ।

## v18

`plot3d` ਵਿੱਚ 3D k-Means ਕਲੱਸਟਰ।

## v19

`learn.html`: 3D gradient descent, 3D network, ਅੱਖਰ ਪਛਾਣ, ਕੁਇਜ਼। Actions: "Build APK" (ਵੈੱਬ ਡੈਮੋ) ਅਤੇ Pages।

## v20

ਐਪ ਵਿੱਚ ਪੰਜਾਬੀ/English ਬਟਨ; ਅੱਖਰ ਪਛਾਣ ਵਿੱਚ undo ਅਤੇ reset।

## v21

ਕੁਇਜ਼ ਵਿੱਚ 21 ਸਵਾਲ, ਰਲਵਾਂ ਕ੍ਰਮ ਅਤੇ ਸਭ ਤੋਂ ਵਧੀਆ ਸਕੋਰ।

## v22

3D gradient descent ਵਿੱਚ momentum ਦੀ ਤੁਲਨਾ (ਸੰਤਰੀ: GD, ਹਰਾ: momentum)।

## v23

3D network ਵਿੱਚ XOR ਸਿਖਲਾਈ (ਹਰਾ: ਧਨ weight, ਲਾਲ: ਰਿਣ weight)।
