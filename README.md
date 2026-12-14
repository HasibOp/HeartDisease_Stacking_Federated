# Heart Disease Prediction: Stacking Ensemble + Federated Learning + SHAP

Implementation of the paper *"Centralized stacking ensemble and Federated Learning Models for Heart Disease Prediction with SHAP"* on the UCI Heart Disease dataset (920 records, 4 institutions, 13 features).

**Live app:** https://heartdiseasestackingfederated.streamlit.app/

The project has two parts:
- [MAIN-HeartDisease_Stacking_Federated.ipynb](MAIN-HeartDisease_Stacking_Federated.ipynb): the full notebook.
- [app.py](app.py): a Streamlit web app with the same pipeline (tables, plots, SHAP and a prediction form).

## Streamlit app

Run it locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The UCI data files are included in [data/](data/), so the app needs no upload. The models train on first load (about a minute) and are then cached.

It is deployed on Streamlit Community Cloud from this repo (branch `main`, main file `app.py`).

## Overview

### Phase 1: Centralized stacking ensemble
- Preprocessing: median imputation of missing values (`?`), then `StandardScaler`
- 80:20 stratified train/test split
- Base learners: Random Forest, Extra Trees, Gradient Boosting, Logistic Regression
- Meta-learner: Ridge Classifier, trained on 10-fold out-of-fold predictions of the base learners
- Outputs: Table I metrics, confusion matrix

### Phase 2: Federated learning (FedAvg)
- 4 clients: Cleveland, Hungarian, Switzerland, VA Long Beach
- Each client preprocesses and splits its own data (80:20 stratified)
- Model: MLP `13 -> 64 -> 32 -> 2` (ReLU, dropout 0.2), Adam (lr 1e-3), batch size 16
- 3 local epochs per round, 17 rounds (about 50 epochs in total), aggregated with FedAvg: `w = sum(n_k / N * w_k)`
- Evaluated on the composite test set of all four clients
- Outputs: Table III metrics, confusion matrix, ROC curve

### Extras
- Table II: loss comparison (Ridge, binary cross-entropy, hinge) between the centralized and federated models
- SHAP (`KernelExplainer`) summary and bar plots for the centralized stacking model

## Assumptions

Where the paper does not specify a detail, the notebook assumes the following:
- The number of communication rounds is not given. The paper gives 50 total epochs and 3 local epochs per round, so R = 17.
- The "Overall" column in Tables I and III is the support-weighted average.
- Preprocessing follows Algorithm 1 (preprocess, then split).

## Data

The four `processed.*.data` files from the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) are included in [data/](data/) for the Streamlit app. For the notebook, provide either the downloaded zip or these four files:

- `processed.cleveland.data`
- `processed.hungarian.data`
- `processed.switzerland.data`
- `processed.va.data`

Put them in the same folder as the notebook. In Google Colab, the data cell opens an upload prompt instead.

## Requirements

Python 3, with: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `torch`, `shap`.

The first notebook cell runs `pip install shap`. The notebook is written to run in Google Colab, and the upload fallback in the data cell needs it. Locally, put the data files next to the notebook and the upload step is skipped.

## Usage

1. Open the notebook in Google Colab or Jupyter.
2. Provide the dataset files (see above).
3. Run all cells in order.
