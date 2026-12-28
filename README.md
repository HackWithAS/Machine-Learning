# Machine Learning examples

Eight small, independent examples for exploring regression, classification,
one-hot encoding, K-fold splitting and clustering. Each script uses an embedded
toy dataset; the printed predictions are examples, not a model accuracy claim.

Install the tested package versions into a virtual environment and run a
specific script from this directory:

```sh
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -r requirements.txt
python House-Price-Prediction.py
```

Run the offline smoke test for all scripts:

```sh
python check_examples.py
```

The linear regression example normally opens a chart. Run it with
`python Linear-Regression.py --no-plot` to print the fit without importing
Matplotlib; the smoke checker uses that mode, so no display or Matplotlib
font cache is needed.

Run the portability and numeric regression tests:

```sh
python -m unittest -v test_examples
```

## Evaluation note

The K-fold example displays **zero-based row indices**, not predictions or
accuracy scores. In a real evaluation, split first and fit preprocessing
(such as one-hot encoding or scaling) only on each training fold, often in
a scikit-learn pipeline. Choose a splitter that matches the dataset
(e.g., stratified folds for classification or time-aware splits for ordered
observations). These tiny toy datasets are not evidence of real-world model
performance.
