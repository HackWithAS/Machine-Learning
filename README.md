# Machine Learning examples

Eight small, independent examples for exploring regression, classification,
one-hot encoding, K-fold splitting and clustering. Each script uses an embedded
toy dataset; the printed predictions are examples, not a model accuracy claim.

## Run locally

Use Python 3.11+ (with wheels compatible with the pinned packages) in an isolated
environment. From this repository's root, create and activate the environment:

```sh
python -m venv .venv
```

On macOS/Linux: `source .venv/bin/activate`.
On Windows PowerShell: `.\.venv\Scripts\Activate.ps1`.
If activation is unavailable, invoke the environment's Python directly instead.
Install the pinned packages and choose an example:

```sh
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
font cache is needed. The smoke checker promotes standard Python warnings to errors and
flags printed warning categories (including base, convergence and runtime warnings),
and continues through remaining examples after a process launch failure. It
limits the toy runs to one OpenMP/joblib CPU.

Run the portability and numeric regression tests:

```sh
python -m unittest -v test_examples
```

The unit tests check the meaning of all eight toy examples, including the
regression predictions, correct one-hot encoding, fold coverage, and whether
K-means groups the points correctly regardless of cluster label order. They
validate these examples only, not generalization to real data.

## Example map

| Script | Demonstration |
| --- | --- |
| [Dummy-Variable.py](Dummy-Variable.py) | One-hot encoding of a city column |
| [House-Price-Prediction.py](House-Price-Prediction.py) | Price regression using size and bedroom count |
| [KFold.py](KFold.py) | Train/test index splits for ten values |
| [Linear-Regression.py](Linear-Regression.py) | Slope, intercept and optional fitted-line plot |
| [Logistics-Regression.py](Logistics-Regression.py) | Binary pass/fail classification from study hours |
| [Multi-Linear-Regression.py](Multi-Linear-Regression.py) | Toy rainfall regression from temperature and humidity |
| [Supervised-learning.py](Supervised-learning.py) | Single-feature regression |
| [Unsupervised-Learning.py](Unsupervised-Learning.py) | Two K-means clusters on six points |

All data is embedded in the examples. No downloads, dataset credentials, or API
keys are needed at runtime. A productive study sequence is encoding → regression
→ classification → evaluation → clustering.

## Evaluation note

The K-fold example displays **zero-based row indices**, not predictions or
accuracy scores. In a real evaluation, split first and fit preprocessing
(such as one-hot encoding or scaling) only on each training fold, often in
a scikit-learn pipeline. Choose a splitter that matches the dataset
(e.g., stratified folds for classification or time-aware splits for ordered
observations). These tiny toy datasets are not evidence of real-world model
performance.
