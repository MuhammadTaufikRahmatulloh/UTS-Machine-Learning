import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load data
df = pd.read_csv('booking_hotel.csv', encoding='latin1')

# Select features as in app
features = ['lead_time', 'stays_in_weekend_nights', 'stays_in_week_nights', 'adults', 'children', 'meal', 'is_canceled']
data = df[features].copy()

# Fill NA
data = data.fillna(0)

# One-hot encode
X = pd.get_dummies(data.drop('is_canceled', axis=1), drop_first=True)
y = data['is_canceled']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'rf_hotel_is_canceled.joblib')
print('Model retrained and saved to rf_hotel_is_canceled.joblib')
