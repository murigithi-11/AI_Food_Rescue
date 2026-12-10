
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)
CORS(app)

X = [
    [10, 2], [5, 1], [8, 3], [12, 2],
    [6, 4], [10, 1], [5, 5], [8, 1]
]
y = ["Low", "High", "Low", "High",
     "Low", "High", "Low", "High"]

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

@app.route("/")
def home():
    return send_file("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    quantity = float(data["quantity"])
    days = float(data["days"])
    result = model.predict([[quantity, days]])
    return jsonify({"prediction": result[0]})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
