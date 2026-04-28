import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# Load dataset
data = pd.read_csv("../data/dataset.csv")
data.columns = data.columns.str.strip()

# Fill missing
data.fillna("None", inplace=True)

# 🔥 Collect all unique symptoms
symptoms = set()

for col in data.columns[1:]:
    symptoms.update(data[col].unique())

symptoms.discard("None")
symptoms = list(symptoms)

# 🔥 Create feature matrix
X = []

for _, row in data.iterrows():
    row_symptoms = set(row[1:])
    features = [1 if s in row_symptoms else 0 for s in symptoms]
    X.append(features)

# Convert to DataFrame
X = pd.DataFrame(X, columns=symptoms)

# Target
y = data["Disease"]

# Encode target
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 🔥 XGBoost model
model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1
)

# Train
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

# Save everything
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(encoder, open("encoder.pkl", "wb"))
pickle.dump(symptoms, open("symptoms.pkl", "wb"))

print("Model ready (XGBoost)!")