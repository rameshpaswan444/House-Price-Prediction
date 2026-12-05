# from pathlib import Path
# import pandas as pd
# import joblib

# # Project root
# BASE_DIR = Path(__file__).resolve().parent.parent

# # Model path
# MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"

# # Load the trained pipeline
# model = joblib.load(MODEL_PATH)

# print("Model loaded successfully!")


# # New house
# new_house = pd.DataFrame({
#     "Area": [1700],
#     "Bedrooms": [5],
#     "Bathrooms": [2],
#     "Age": [5],
#     "Location": ["Pokhara"]
# })


# # Make prediction
# prediction = model.predict(new_house)

# print(f"Predicted House Price: Rs. {prediction[0]:,.2f}")

from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


new_houses = pd.DataFrame({
    "Area": [1700, 1000, 2300],
    "Bedrooms": [4, 2, 5],
    "Bathrooms": [2, 1, 3],
    "Age": [5, 10, 3],
    "Location": ["Pokhara", "Butwal", "Kathmandu"]
})


predictions = model.predict(new_houses)


for i, price in enumerate(predictions):
    print(
        f"House {i + 1}: "
        f"Predicted Price = Rs. {price:,.2f}"
    )