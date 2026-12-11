
// ==========================================
// INTELLIDRIVE - DASHBOARD JAVASCRIPT
// Flask Backend Integration
// ==========================================

// 1. BACKEND CONFIGURATION

const API_URL = "http://127.0.0.1:5000";

let monitoringActive = null;
let dashboardData = null;
let connectionWarningShown = false;
let notificationPanelOpen = false;


// 2. HTML ELEMENTS

const navLinks = document.querySelectorAll(".nav-link");

const stopButton = document.querySelector(".stop-button");
const liveText = document.querySelector(".live-text");

const statCards = document.querySelectorAll(
    ".stats-grid .stat-card"
);

const attentionScore = statCards[0]?.querySelector("h2");
const driverStatus = statCards[1]?.querySelector("h2");
const riskLevel = statCards[2]?.querySelector("h2");
const alertCount = statCards[3]?.querySelector("h2");

const riskCircleScore = document.querySelector(
    ".risk-circle h2"
);

const riskLabel = document.querySelector(".risk-low");

const riskDescription = document.querySelector(
    ".risk-details p"
);

const alertLevels = document.querySelectorAll(
    ".alert-panel .alert-level"
);

const historyBody = document.querySelector(
    ".history-panel tbody"
);

const notificationButton = document.querySelector(
    ".icon-button"
);


// 3. SIDEBAR NAVIGATION

const sections = [
    document.querySelector(".main-content"),
    document.querySelector(".camera-panel"),
    document.querySelector(".analysis-panel"),
    document.querySelector(".analysis-panel"),
    document.querySelector(".alert-panel"),
    document.querySelector(".history-panel"),
    document.querySelector(".risk-panel"),
    null
];

navLinks.forEach((link, index) => {

    link.addEventListener("click", function(event) {

        event.preventDefault();

        navLinks.forEach(item => {
            item.classList.remove("active");
        });

        this.classList.add("active");

        const target = sections[index];

        if (target) {
            target.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });
        } else {
            alert("Settings section will be added soon!");
        }

    });

});


// 4. NOTIFICATION PANEL

const notificationPanel = document.createElement("div");

notificationPanel.id = "notification-panel";

notificationPanel.style.cssText = `
    display: none;
    position: fixed;
    top: 85px;
    right: 25px;
    width: 320px;
    max-height: 400px;
    overflow-y: auto;
    padding: 20px;
    background: #111c2e;
    color: white;
    border: 1px solid #26364d;
    border-radius: 12px;
    z-index: 9999;
    box-shadow: 0 10px 30px rgba(0,0,0,0.4);
`;

const notificationTitle = document.createElement("h3");
notificationTitle.textContent = "Safety Notifications";

const notificationMessage = document.createElement("div");
notificationMessage.id = "notification-message";

const closeNotification = document.createElement("button");
closeNotification.textContent = "Close";
closeNotification.style.cssText = `
    margin-top: 12px;
    padding: 8px 15px;
    cursor: pointer;
`;

notificationPanel.append(
    notificationTitle,
    notificationMessage,
    closeNotification
);

document.body.appendChild(notificationPanel);

if (notificationButton) {

    notificationButton.addEventListener("click", () => {

        notificationPanelOpen = !notificationPanelOpen;

        notificationPanel.style.display =
            notificationPanelOpen ? "block" : "none";

    });

}

closeNotification.addEventListener("click", () => {

    notificationPanelOpen = false;
    notificationPanel.style.display = "none";

});


// 5. FETCH DASHBOARD DATA FROM FLASK

async function fetchDashboardData() {

    try {

        const response = await fetch(
            `${API_URL}/api/dashboard`
        );

        if (!response.ok) {
            throw new Error("Dashboard API request failed");
        }

        const data = await response.json();

        dashboardData = data;

        monitoringActive = data.monitoring_active;

        updateDashboard(data);

        connectionWarningShown = false;

    } catch (error) {

        if (!connectionWarningShown) {
            console.error(
                "IntelliDrive backend connection failed:",
                error
            );

            connectionWarningShown = true;
        }

    }

}


// 6. UPDATE DASHBOARD ELEMENTS

function updateDashboard(data) {

    // Attention Score

    if (attentionScore) {

        const score = Number(data.attention_score);

        attentionScore.replaceChildren();

        attentionScore.append(
            document.createTextNode(String(score))
        );

        const maximum = document.createElement("span");
        maximum.textContent = "/100";

        attentionScore.appendChild(maximum);

    }


    // Driver Status

    if (driverStatus) {

        driverStatus.textContent = data.driver_status;

    }


    // Risk Level

    if (riskLevel) {

        riskLevel.textContent = data.risk_level;

    }


    // Active Alerts

    if (alertCount) {

        const count = Number(data.active_alerts) || 0;

        alertCount.textContent = String(count).padStart(2, "0");

        const alertDescription = statCards[3]?.querySelector("p");

        if (alertDescription) {

            alertDescription.textContent =
                count === 0
                    ? "No active warnings"
                    : `${count} active warning(s)`;

        }

    }


    // Risk Assessment Score

    if (riskCircleScore) {

        riskCircleScore.textContent = data.attention_score;

    }


    // Risk Assessment Label

    if (riskLabel) {

        riskLabel.textContent =
            `${String(data.risk_level).toUpperCase()} RISK`;

    }


    // Risk Description

    if (riskDescription) {

        riskDescription.textContent =
            `Current driver status: ${data.driver_status}. ` +
            `Risk level: ${data.risk_level}.`;

    }


    // Monitoring Session Status

    updateSessionDisplay(data.monitoring_active);


    // Update Alert Levels

    updateAlertLevels(data.alerts || []);


    // Update Notification Panel

    updateNotifications(data.alerts || []);


    // Update History Table

    updateHistory(data.alerts || []);

}


// 7. START / STOP MONITORING SESSION

function updateSessionDisplay(active) {

    monitoringActive = active;

    if (liveText) {

        liveText.textContent = active
            ? "● Monitoring Active"
            : "● Monitoring Stopped";

        liveText.style.color = active
            ? "#22c55e"
            : "#ef4444";

    }

    if (stopButton) {

        stopButton.textContent = active
            ? "Stop Session"
            : "Start Session";

    }

}


if (stopButton) {

    stopButton.addEventListener("click", async function() {

        if (monitoringActive === null) {
            alert("Please wait for the backend connection.");
            return;
        }

        const newStatus = !monitoringActive;

        stopButton.disabled = true;

        try {

            const response = await fetch(
                `${API_URL}/api/session`,
                {
                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify({
                        active: newStatus
                    })

                }
            );

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.error || "Session update failed");
            }

            updateSessionDisplay(result.monitoring_active);

            await fetchDashboardData();

        } catch (error) {

            console.error("Session error:", error);

            alert("Unable to update monitoring session.");

        } finally {

            stopButton.disabled = false;

        }

    });

}


// 8. UPDATE EMERGENCY ALERT LEVELS

function updateAlertLevels(alerts) {

    alertLevels.forEach((item, index) => {

        const status = item.querySelector(".level-status");

        if (!status) return;

        const triggered = alerts.some(
            alert => alert.level === index + 1
        );

        status.textContent = triggered
            ? "Triggered"
            : "Standby";

        status.style.color = triggered
            ? "#ef4444"
            : "";

    });

}


// 9. UPDATE NOTIFICATIONS

function updateNotifications(alerts) {

    notificationMessage.replaceChildren();

    if (!alerts.length) {

        const emptyMessage = document.createElement("p");

        emptyMessage.textContent =
            "No new safety notifications.";

        notificationMessage.appendChild(emptyMessage);

        return;

    }

    alerts.forEach(alert => {

        const entry = document.createElement("p");

        const title = document.createElement("strong");

        title.textContent =
            `Level ${alert.level}: ${alert.message}`;

        const time = document.createElement("small");

        time.textContent = alert.time;

        entry.append(title, document.createElement("br"), time);

        entry.style.borderBottom = "1px solid #26364d";
        entry.style.padding = "10px 0";

        notificationMessage.appendChild(entry);

    });

}


// 10. UPDATE MONITORING HISTORY

function updateHistory(alerts) {

    if (!historyBody) return;

    historyBody.replaceChildren();

    if (!alerts.length) {

        const row = document.createElement("tr");

        const cell = document.createElement("td");

        cell.colSpan = 5;

        cell.textContent = "No backend alerts received yet.";

        row.appendChild(cell);

        historyBody.appendChild(row);

        return;

    }

    alerts.forEach(alert => {

        const row = document.createElement("tr");

        const risk = alert.level === 1
            ? "Low"
            : alert.level === 2
                ? "Medium"
                : "High";

        const values = [
            "Driver Alert",
            alert.time,
            alert.message,
            risk,
            "Triggered"
        ];

        values.forEach((value, index) => {

            const cell = document.createElement("td");

            if (index === 3) {

                const tag = document.createElement("span");

                tag.className =
                    `risk-tag ${risk.toLowerCase()}`;

                tag.textContent = value;

                cell.appendChild(tag);

            } else {

                cell.textContent = value;

            }

            row.appendChild(cell);

        });

        historyBody.appendChild(row);

    });

}


// 11. SEND DRIVER ALERT TO FLASK

async function addDriverAlert(level, message) {

    if (!Number.isInteger(level) || level < 1 || level > 3) {

        console.error("Alert level must be 1, 2 or 3.");

        return;

    }

    if (typeof message !== "string" || !message.trim()) {

        console.error("Alert message cannot be empty.");

        return;

    }

    if (!monitoringActive) {

        console.warn("Monitoring is stopped.");

        return;

    }

    try {

        const response = await fetch(
            `${API_URL}/api/alert`,
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    level: level,
                    message: message
                })

            }
        );

        const result = await response.json();

        if (!response.ok) {

            throw new Error(result.error || "Alert submission failed");

        }

        console.log("IntelliDrive Alert Received:", result);

        await fetchDashboardData();

    } catch (error) {

        console.error("Unable to send driver alert:", error);

    }

}


// 12. SEND MONITORING DATA TO FLASK

async function updateMonitoringData(data) {

    try {

        const response = await fetch(
            `${API_URL}/api/monitoring`,
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(data)

            }
        );

        const result = await response.json();

        if (!response.ok) {

            throw new Error(result.error || "Monitoring update failed");

        }

        await fetchDashboardData();

        return result;

    } catch (error) {

        console.error("Monitoring data error:", error);

        return null;

    }

}


// 13. INITIALIZE DASHBOARD

async function initializeDashboard() {

    console.log("IntelliDrive Dashboard Loaded.");

    console.log("Connecting to Flask Backend...");

    await fetchDashboardData();

    console.log(
        "Dashboard initialization completed."
    );

}


// 14. MAKE FUNCTIONS AVAILABLE FOR AI INTEGRATION

window.addDriverAlert = addDriverAlert;

window.updateMonitoringData = updateMonitoringData;

window.fetchDashboardData = fetchDashboardData;


// 15. AUTOMATIC DASHBOARD REFRESH

initializeDashboard();

setInterval(() => {

    fetchDashboardData();

}, 3000);
