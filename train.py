from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import joblib

print("loading datasets")

data = fetch_california_housing()

X = pd.DataFrame(data.data, columns = data.feature_names)
Y = data.target

print(f"total record: {X.shape[0]}")

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

                                                    
# trainning a model
model = RandomForestRegressor(n_estimators=100, random_state=42)


Y_Pred = model.fit(X_train, Y_train).predict(X_test)
mae = mean_squared_error(Y_test, Y_Pred)
r2 = r2_score(Y_test, Y_Pred)

print(f"Mean Squared Error: ${mae * 100000:,.0f}")
print(f"R^2 Score: {r2}")

joblib.dump(model, "house_model.joblib")
joblib.dump(list(X.columns), "house_model_columns.joblib")