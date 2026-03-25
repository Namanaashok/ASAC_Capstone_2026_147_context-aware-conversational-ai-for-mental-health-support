import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# load dataset
data = pd.read_csv("test_data.csv")

# import your sentiment function
from sentiment_analyzer import detect_emotion   # adjust if function name is different

predictions = []

for sentence in data["text"]:
    emotion = detect_emotion(sentence)
    predictions.append(emotion)

data["predicted_emotion"] = predictions

y_true = data["actual_emotion"]
y_pred = data["predicted_emotion"]

print("Accuracy:", accuracy_score(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))