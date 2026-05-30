import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/house_model.pkl")

print("House Price Prediction System")

area = int(input("Enter area in sqft: "))
bedrooms = int(input("Enter bedrooms: "))
bathrooms = int(input("Enter bathrooms: "))
age = int(input("Enter house age: "))
location = input("Enter location Kolkata/Bangalore/Mumbai/Hyderabad: ")
parking = int(input("Enter parking count: "))

total_rooms = bedrooms + bathrooms

new_data = pd.DataFrame({
    "Area": [area],
    "Bedrooms": [bedrooms],
    "Bathrooms": [bathrooms],
    "Age": [age],
    "Location": [location],
    "Parking": [parking],
    "Total_Rooms": [total_rooms]
})

predicted_price = model.predict(new_data)

print("\nPredicted House Price: ₹", round(predicted_price[0], 2))