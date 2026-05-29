
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample dataset
data = {
    "Area_sqft": [1000, 1500, 2000, 2500, 3000, 3500, 4000],
    "Distance_from_city": [15, 12, 10, 8, 6, 5, 3],
    "Price": [500000, 700000, 900000, 1200000, 1500000, 1800000, 2200000]
}

df = pd.DataFrame(data)

X = df[["Area_sqft", "Distance_from_city"]]
y = df["Price"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
new_land = pd.DataFrame({
    "Area_sqft": [2800],
    "Distance_from_city": [7]
})

predicted_price = model.predict(new_land)

print("Predicted Land Price:", predicted_price[0])
