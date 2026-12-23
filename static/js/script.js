const searchInput = document.getElementById("symptom-search");
const symptomItems = document.querySelectorAll(".symptom-item");

searchInput.addEventListener("input", function () {

    const searchValue = searchInput.value.toLowerCase();

    symptomItems.forEach(function (item) {

        const symptomName = item.textContent.toLowerCase();

        if (symptomName.includes(searchValue)) {
            item.style.display = "flex";
        } else {
            item.style.display = "none";
        }

    });

});

const checkboxes = document.querySelectorAll(
    '.symptom-item input[type="checkbox"]'
);

const selectedList = document.getElementById("selected-symptoms");
const selectedCount = document.getElementById("selected-count");
const suggestedContainer = document.getElementById("suggested-symptoms");
const clearButton = document.getElementById("clear-button");

function formatSymptomLabel(symptom) {
    return symptom
        .replace(/_/g, " ")
        .replace(/\b\w/g, function (char) {
            return char.toUpperCase();
        });
}

function getSelectedSymptoms() {
    const selected = [];
    checkboxes.forEach(function (checkbox) {
        if (checkbox.checked) {
            selected.push(checkbox.value);
        }
    });
    return selected;
}

async function updateSuggestions(selected) {
    try {
        const response = await fetch("/suggest_symptoms", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ symptoms: selected })
        });
        if (!response.ok) return;
        const data = await response.json();
        renderSuggestions(data.suggestions || []);
    } catch (err) {
        console.error("Failed to load symptom suggestions:", err);
    }
}

function renderSuggestions(suggestions) {
    suggestedContainer.innerHTML = "";
    suggestions.forEach(function (symptom) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "symptom-chip";
        btn.textContent = "+ " + formatSymptomLabel(symptom);
        btn.addEventListener("click", function () {
            checkboxes.forEach(function (cb) {
                if (cb.value === symptom && !cb.checked) {
                    cb.checked = true;
                }
            });
            syncSelectedUI();
        });
        suggestedContainer.appendChild(btn);
    });
}

function syncSelectedUI() {
    const selected = getSelectedSymptoms();
    selectedList.innerHTML = "";
    selectedCount.textContent = selected.length;

    selected.forEach(function (symptom) {
        const chip = document.createElement("span");
        chip.className = "selected-chip";

        const label = document.createElement("span");
        label.textContent = formatSymptomLabel(symptom);

        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.setAttribute("aria-label", "Remove " + formatSymptomLabel(symptom));
        removeBtn.textContent = "×";
        removeBtn.addEventListener("click", function () {
            checkboxes.forEach(function (cb) {
                if (cb.value === symptom) {
                    cb.checked = false;
                }
            });
            syncSelectedUI();
        });

        chip.appendChild(label);
        chip.appendChild(removeBtn);
        selectedList.appendChild(chip);
    });

    updateSuggestions(selected);
}

checkboxes.forEach(function (checkbox) {
    checkbox.addEventListener("change", syncSelectedUI);
});

clearButton.addEventListener("click", function () {
    checkboxes.forEach(function (cb) {
        cb.checked = false;
    });
    predictionResult.innerHTML = "";
    syncSelectedUI();
});

// Load initial common symptoms on page load
syncSelectedUI();

const predictButton = document.getElementById("predict-button");
const predictionResult = document.getElementById("prediction-result");

predictButton.addEventListener("click", async function () {

    const selectedSymptoms = getSelectedSymptoms();

    if (selectedSymptoms.length < 3) {
        predictionResult.innerHTML = `
            <div class="warning-box">
                Please select at least 3 symptoms (${selectedSymptoms.length}/3 selected)
                for a reliable prediction. Use the search box or suggested symptoms above.
            </div>
        `;
        return;
    }

    const response = await fetch("/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            symptoms: selectedSymptoms
        })
    });

    const data = await response.json();

    if (!response.ok) {
        predictionResult.innerHTML = `<div class="warning-box">${data.error || "Prediction failed."}</div>`;
        return;
    }

    const statusBanner = data.confident
        ? `<h2>Predicted Disease: ${data.prediction}</h2>`
        : `<div class="warning-box"><strong>Inconclusive:</strong> ${data.warning}</div>`;

    predictionResult.innerHTML = `
        ${statusBanner}
        <div class="result-list">
            <h3>Top 5 Possible Predictions</h3>
            ${data.top_predictions.map(item => `
                <div class="result-row">
                    <span>${item.disease}</span>
                    <strong>${item.probability}%</strong>
                </div>
            `).join("")}
        </div>
    `;
});