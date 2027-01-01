# Import libraries
import pandas as pd
from sklearn.linear_model import LinearRegression

# Data
data = {
    "Size": [1000, 1500, 2000, 2500, 3000],
    "Bedrooms": [2, 3, 3, 4, 4],
    "Price": [200000, 300000, 350000, 400000, 500000]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Input features
X = df[["Size", "Bedrooms"]]
# Target price
y = df["Price"]

# Create model
model = LinearRegression()

# Fit the model
model.fit(X, y)

# Predict price
prediction = model.predict(pd.DataFrame({"Size": [1800], "Bedrooms": [3]}))

print("Predicted House Price:", prediction)
