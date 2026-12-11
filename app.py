from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Dashboard data
dashboard_data = {
    "attention_score": 95,
    "driver_status": "Attentive",
    "risk_level": "Low",
    "active_alerts": 0,
    "monitoring_active": True,
    "alerts": []
}


# 1. Home API
@app.route("/")
def home():
    return jsonify({
        "message": "IntelliDrive Backend Running Successfully",
        "status": "Online"
    })


# 2. Health check
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "Online",
        "message": "Backend connected successfully"
    })


# 3. Get dashboard information
@app.route("/api/dashboard", methods=["GET"])
def get_dashboard():
    return jsonify(dashboard_data)


# 4. Update driver monitoring data
@app.route("/api/monitoring", methods=["POST"])
def update_monitoring():

    data = request.get_json(silent=True) or {}

    if "attention_score" in data:
        score = data["attention_score"]

        if not isinstance(score, (int, float)) or isinstance(score, bool) or not 0 <= score <= 100:
            return jsonify({"error": "Invalid attention score"}), 400

        dashboard_data["attention_score"] = score

    if "driver_status" in data:
        dashboard_data["driver_status"] = data["driver_status"]

    if "risk_level" in data:
        dashboard_data["risk_level"] = data["risk_level"]

    return jsonify({
        "message": "Monitoring data updated",
        "data": dashboard_data
    })


# 5. Receive driver alerts
@app.route("/api/alert", methods=["POST"])
def receive_alert():

    data = request.get_json(silent=True) or {}

    level = data.get("level")
    message = data.get("message")

    if level not in (1, 2, 3) or not isinstance(level, int) or not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Invalid alert data"}), 400

    alert = {
        "level": level,
        "message": message.strip(),
        "time": datetime.now().strftime("%H:%M:%S")
    }

    dashboard_data["alerts"].insert(0, alert)
    dashboard_data["active_alerts"] = len(dashboard_data["alerts"])

    return jsonify({
        "message": "Driver alert received",
        "alert": alert,
        "active_alerts": dashboard_data["active_alerts"]
    })


# 6. Start or stop monitoring
@app.route("/api/session", methods=["POST"])
def update_session():

    data = request.get_json(silent=True) or {}

    active = data.get("active")

    if not isinstance(active, bool):
        return jsonify({"error": "Active must be true or false"}), 400

    dashboard_data["monitoring_active"] = active

    return jsonify({
        "message": "Monitoring session updated",
        "monitoring_active": active
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
