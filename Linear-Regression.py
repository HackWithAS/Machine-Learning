"""Fit a small least-squares regression and optionally display its chart."""
import argparse
import numpy as np
from sklearn.linear_model import LinearRegression


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true",
                        help="print the fit without importing Matplotlib")
    args = parser.parse_args(argv)

    # Sample dataset (X = independent variable, y = dependent variable).
    X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
    y = np.array([2, 4, 5, 4, 5])

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    print("Slope (m):", model.coef_)
    print("Intercept (b):", model.intercept_)

    if not args.no_plot:
        # Import plotting only when requested. Headless numeric tests do not
        # need a GUI, font cache, or writable Matplotlib config directory.
        import matplotlib.pyplot as plt

        plt.scatter(X, y)
        plt.plot(X, y_pred)
        plt.xlabel("X")
        plt.ylabel("y")
        plt.title("Linear Regression Example")
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
