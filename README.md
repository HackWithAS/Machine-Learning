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

The linear regression plotting example normally opens a chart. The smoke test
uses a non-interactive Matplotlib backend so it can run without a desktop.
