
// ==================================
// INTELLIDRIVE - DASHBOARD JAVASCRIPT
// ==================================

// 1. SIDEBAR NAVIGATION


const navLinks = document.querySelectorAll(".nav-link");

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


// 2. MONITORING SESSION

const stopButton = document.querySelector(".stop-button");
const liveText = document.querySelector(".live-text");

let monitoringActive = true;

stopButton.addEventListener("click", function() {

    if (monitoringActive) {

        monitoringActive = false;

        liveText.textContent = "● Monitoring Stopped";
        liveText.style.color = "#ef4444";

        stopButton.textContent = "Start Session";

    } else {

        monitoringActive = true;

        liveText.textContent = "● Monitoring Active";
        liveText.style.color = "#22c55e";

        stopButton.textContent = "Stop Session";
    }

});


// 3. NOTIFICATION BUTTON

const notificationButton = document.querySelector(".icon-button");

notificationButton.addEventListener("click", function() {

    alert("IntelliDrive: No new safety notifications.");

});


// 4. CONSOLE MESSAGE

console.log("IntelliDrive Dashboard Loaded Successfully!");
console.log("Waiting for AI monitoring connection...");


// ======================================
// 5. INTELLIDRIVE ALERT SYSTEM
// ======================================

// Store notifications
let notifications = [];

// Create notification panel
const notificationPanel = document.createElement("div");

notificationPanel.id = "notification-panel";

notificationPanel.style.cssText = `
    display: none;
    position: fixed;
    top: 85px;
    right: 25px;
    width: 320px;
    padding: 20px;
    background: #111c2e;
    color: white;
    border: 1px solid #26364d;
    border-radius: 12px;
    z-index: 9999;
    box-shadow: 0 10px 30px rgba(0,0,0,0.4);
`;

notificationPanel.innerHTML = `
    <h3>Notifications</h3>
    <p id="notification-message">
        No new safety notifications.
    </p>
    <button id="clear-notifications">
        Clear Notifications
    </button>
`;

document.body.appendChild(notificationPanel);


// Open and close notification panel
notificationButton.addEventListener("click", function() {

    notificationPanel.style.display =
        notificationPanel.style.display === "none"
        ? "block"
        : "none";

});


// Clear notifications
document.getElementById("clear-notifications")
.addEventListener("click", function() {

    notifications = [];

    document.getElementById("notification-message")
    .textContent = "No new safety notifications.";

    notificationPanel.style.display = "none";

});


// Active alert count
const alertCount = document.querySelector(
    ".stats-grid .stat-card:nth-child(4) h2"
);


// Emergency alert levels
const alertLevels = document.querySelectorAll(
    ".alert-panel .alert-level"
);


// Add a new driver alert
function addDriverAlert(level, message) {

    const alert = {
        level: level,
        message: message,
        time: new Date().toLocaleTimeString()
    };

    notifications.unshift(alert);

    // Update notification panel
    document.getElementById("notification-message")
    .innerHTML = notifications.map(item =>
        `<p>Level ${item.level}: ${item.message}
        <br><small>${item.time}</small></p>`
    ).join("");

    // Update active alert count
    alertCount.textContent = notifications.length;

    // Update emergency alert status
    alertLevels.forEach((item, index) => {

        const status = item.querySelector(".level-status");

        if (index + 1 === level) {
            status.textContent = "Triggered";
            status.style.color = "#ef4444";
        }

    });

    // Add event to monitoring history
    const historyBody = document.querySelector(
        ".history-panel tbody"
    );

    const newRow = historyBody.insertRow(0);

    newRow.innerHTML = `
        <td>Driver Alert</td>
        <td>${alert.time}</td>
        <td>${message}</td>
        <td><span class="risk-tag low">Alert</span></td>
        <td>Triggered</td>
    `;

    console.log("New IntelliDrive Alert:", alert);
}


// Reset alert levels
function resetDriverAlerts() {

    notifications = [];

    alertCount.textContent = "00";

    alertLevels.forEach(item => {

        const status = item.querySelector(".level-status");

        status.textContent = "Standby";
        status.style.color = "";

    });

    document.getElementById("notification-message")
    .textContent = "No new safety notifications.";

    notificationPanel.style.display = "none";
}

console.log("IntelliDrive Alert System Initialized!");
