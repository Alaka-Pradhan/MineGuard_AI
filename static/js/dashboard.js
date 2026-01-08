// Global variables
let riskChart = null;
let featureChart = null;
let assessmentHistory = [];

// DOM Elements
const assessmentForm = document.getElementById('assessment-form');
const riskVisualization = document.getElementById('risk-visualization');
const featureImportance = document.getElementById('feature-importance');
const historyTable = document.getElementById('history-table');
const historyBody = document.getElementById('history-body');
const historyModal = new bootstrap.Modal(document.getElementById('historyModal'));
const historyTab = document.getElementById('history-tab');
const newAssessmentTab = document.getElementById('new-assessment-tab');

// Stats elements
const totalAssessmentsEl = document.getElementById('total-assessments');
const lowRiskCountEl = document.getElementById('low-risk-count');
const medRiskCountEl = document.getElementById('med-risk-count');
const highRiskCountEl = document.getElementById('high-risk-count');

// Initialize the dashboard
document.addEventListener('DOMContentLoaded', function() {
    // Load assessment history from localStorage
    loadHistory();
    updateStats();
    
    // Setup event listeners
    setupEventListeners();
    
    // Check model status
    checkModelStatus();
});

function setupEventListeners() {
    // Form submission
    if (assessmentForm) {
        assessmentForm.addEventListener('submit', handleAssessmentSubmit);
    }
    
    // History tab click
    if (historyTab) {
        historyTab.addEventListener('click', function(e) {
            e.preventDefault();
            historyModal.show();
        });
    }
    
    // New assessment tab click
    if (newAssessmentTab) {
        newAssessmentTab.addEventListener('click', function(e) {
            e.preventDefault();
            window.scrollTo({ top: 0, behavior: 'smooth' });
        });
    }
}

async function checkModelStatus() {
    try {
        const response = await fetch('/api/model-info');
        if (response.ok) {
            const data = await response.json();
            const statusEl = document.getElementById('model-status');
            if (data.status === 'ready') {
                statusEl.className = 'badge bg-success';
                statusEl.textContent = 'Ready';
            } else {
                statusEl.className = 'badge bg-warning';
                statusEl.textContent = 'Not Ready';
            }
        }
    } catch (error) {
        console.error('Error checking model status:', error);
    }
}

async function handleAssessmentSubmit(e) {
    e.preventDefault();
    
    // Show loading state
    const assessBtn = document.getElementById('assess-btn');
    const originalBtnText = assessBtn.innerHTML;
    assessBtn.disabled = true;
    assessBtn.innerHTML = '<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span> Assessing...';
    
    try {
        // Get form data with all required fields in the exact order expected by the model
        const formData = {};
        
        // Helper function to safely get and parse float values
        const getFloat = (id, defaultValue) => {
            const value = document.getElementById(id)?.value;
            const parsed = parseFloat(value);
            return isNaN(parsed) ? defaultValue : parsed;
        };

        // Numerical features
        formData['Rainfall_mm_last_24h'] = getFloat('rainfall', 0);
        formData['Vibration_mm_s'] = getFloat('vibration', 0);
        formData['Vibration_g'] = 0;
        formData['Slope_before_deg'] = getFloat('slope', 0);
        formData['Slope_after_deg'] = 0;
        formData['Crack_length_before_m'] = getFloat('crack-length', 0);
        formData['Crack_length_after_m'] = 0;
        formData['Crack_width_before_cm'] = getFloat('crack-width', 0);
        formData['Crack_width_after_cm'] = 0;
        formData['Groundwater_level_m'] = 0;
        formData['Temperature_C'] = 25;
        formData['Humidity_%'] = 50;
        formData['Wind_speed_m_s'] = 0;
        formData['Latitude'] = getFloat('latitude', 21.2514);
        formData['Longitude'] = getFloat('longitude', 81.6296);
        
        // Categorical features
        formData['Rainfall_Category'] = 'Light';
        formData['Blasting_activity'] = 'No';
        formData['Weather_conditions'] = 'Clear';
        formData['Rock_type'] = document.getElementById('rock-type').value || 'sandstone';
        
        // Log the data being sent for debugging
        console.log("Sending data to server:", formData);
        
        // Make API request
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(formData)
        });
        
        if (!response.ok) {
            let errorMessage = 'Failed to get prediction';
            try {
                const errorData = await response.json();
                errorMessage = errorData.error || JSON.stringify(errorData);
            } catch (e) {
                errorMessage = `HTTP ${response.status}: ${response.statusText}`;
            }
            throw new Error(errorMessage);
        }
        
        const result = await response.json();
        
        // Add to history
        addToHistory({
            ...formData,
            ...result,
            timestamp: new Date().toISOString()
        });
        
        // Update UI
        updateRiskVisualization(result);
        updateFeatureImportance(result.feature_importance || {});
        updateStats();
        
    } catch (error) {
        console.error('Error:', error);
        showAlert('Error: ' + error.message, 'danger');
    } finally {
        // Reset button state
        assessBtn.disabled = false;
        assessBtn.innerHTML = originalBtnText;
    }
}

function updateRiskVisualization(prediction) {
    const { risk_level, probability } = prediction;
    const riskLevels = {
        'low': { label: 'Low Risk', color: '#28a745' },
        'medium': { label: 'Medium Risk', color: '#ffc107' },
        'high': { label: 'High Risk', color: '#dc3545' }
    };
    
    const risk = riskLevels[risk_level] || riskLevels['low'];
    
    // Create gauge
    riskVisualization.innerHTML = `
        <div class="gauge-container">
            <div class="gauge">
                <div class="gauge-fill" style="background: conic-gradient(
                    #28a745 0% 33%,
                    #ffc107 33% 66%,
                    #dc3545 66% 100%
                );">
                </div>
                <div class="gauge-cover" style="color: ${risk.color};">
                    <span class="h1 mb-0">${(probability * 100).toFixed(1)}%</span>
                    <small class="d-block">${risk.label}</small>
                </div>
            </div>
        </div>
        <div class="mt-4 text-center">
            <h4 class="mb-3">Risk Assessment</h4>
            <p class="lead">The current assessment indicates <strong class="text-${risk_level === 'high' ? 'danger' : risk_level === 'medium' ? 'warning' : 'success'}">${risk.label}</strong> conditions.</p>
            <div class="alert alert-${risk_level === 'high' ? 'danger' : risk_level === 'medium' ? 'warning' : 'success'}">
                <i class="bi ${risk_level === 'high' ? 'bi-exclamation-triangle-fill' : risk_level === 'medium' ? 'bi-exclamation-circle-fill' : 'bi-check-circle-fill'}"></i>
                ${getRiskMessage(risk_level, probability)}
            </div>
        </div>
    `;
    
    // Animate gauge
    setTimeout(() => {
        const gaugeFill = document.querySelector('.gauge-fill');
        if (gaugeFill) {
            gaugeFill.style.transform = `rotate(${0.5 + (probability * 0.5)}turn)`;
        }
    }, 100);
}

function getRiskMessage(riskLevel, probability) {
    const messages = {
        'low': 'Conditions appear stable. No immediate action required, but continue regular monitoring.',
        'medium': 'Exercise caution. Increased monitoring recommended. Review safety protocols.',
        'high': 'Immediate action required! Evacuate the area if necessary and implement emergency protocols.'
    };
    return messages[riskLevel] || 'No specific risk information available.';
}

function updateFeatureImportance(features) {
    if (!features || Object.keys(features).length === 0) {
        featureImportance.innerHTML = '<p class="text-muted">No feature importance data available.</p>';
        return;
    }
    
    // Sort features by importance
    const sortedFeatures = Object.entries(features)
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[0]));
    
    // Create feature importance bars
    let html = '<div class="feature-importance-container">';
    
    sortedFeatures.forEach(([feature, importance]) => {
        const width = Math.min(100, Math.abs(importance) * 100) + '%';
        const color = importance >= 0 ? '#0d6efd' : '#dc3545';
        const direction = importance >= 0 ? 'positive' : 'negative';
        const icon = importance >= 0 ? '↑' : '↓';
        
        html += `
            <div class="mb-2">
                <div class="d-flex justify-content-between mb-1">
                    <small class="text-muted">${formatFeatureName(feature)}</small>
                    <small class="fw-bold" style="color: ${color};">${Math.abs(importance).toFixed(2)} ${icon}</small>
                </div>
                <div class="feature-bar">
                    <div class="feature-fill" style="width: ${width}; background-color: ${color};">
                        ${(importance * 100).toFixed(1)}%
                    </div>
                </div>
            </div>
        `;
    });
    
    html += '</div>';
    featureImportance.innerHTML = html;
}

function formatFeatureName(feature) {
    // Convert snake_case to Title Case with spaces
    return feature
        .split('_')
        .map(word => word.charAt(0).toUpperCase() + word.slice(1))
        .join(' ');
}

function addToHistory(assessment) {
    // Add to in-memory array
    assessmentHistory.unshift(assessment);
    
    // Keep only the last 100 assessments
    if (assessmentHistory.length > 100) {
        assessmentHistory = assessmentHistory.slice(0, 100);
    }
    
    // Save to localStorage
    localStorage.setItem('rockfallAssessmentHistory', JSON.stringify(assessmentHistory));
    
    // Update history table
    updateHistoryTable();
}

function loadHistory() {
    const savedHistory = localStorage.getItem('rockfallAssessmentHistory');
    if (savedHistory) {
        try {
            assessmentHistory = JSON.parse(savedHistory);
            updateHistoryTable();
        } catch (e) {
            console.error('Error loading history:', e);
        }
    }
}

function updateHistoryTable() {
    if (!historyBody) return;
    
    // Clear existing rows
    historyBody.innerHTML = '';
    
    if (assessmentHistory.length === 0) {
        const row = document.createElement('tr');
        row.innerHTML = '<td colspan="4" class="text-center text-muted">No assessment history available</td>';
        historyBody.appendChild(row);
        return;
    }
    
    // Add rows for each assessment
    assessmentHistory.forEach((assessment, index) => {
        const row = document.createElement('tr');
        const riskClass = `text-${assessment.risk_level === 'high' ? 'danger' : assessment.risk_level === 'medium' ? 'warning' : 'success'}`;
        
        row.innerHTML = `
            <td>${formatDate(assessment.timestamp)}</td>
            <td><span class="badge ${riskClass}">${assessment.risk_level.toUpperCase()}</span></td>
            <td>${(assessment.probability * 100).toFixed(1)}%</td>
            <td>
                <button class="btn btn-sm btn-outline-primary view-details" data-index="${index}">
                    <i class="bi bi-eye"></i> View
                </button>
            </td>
        `;
        
        // Add click handler for view details
        row.querySelector('.view-details').addEventListener('click', () => showAssessmentDetails(assessment));
        
        historyBody.appendChild(row);
    });
}

function showAssessmentDetails(assessment) {
    let details = '<div class="row">';
    
    // Basic info
    details += `
        <div class="col-md-6">
            <h5>Assessment Details</h5>
            <table class="table table-sm">
                <tr>
                    <th>Time</th>
                    <td>${formatDateTime(assessment.timestamp)}</td>
                </tr>
                <tr>
                    <th>Risk Level</th>
                    <td><span class="badge bg-${assessment.risk_level === 'high' ? 'danger' : assessment.risk_level === 'medium' ? 'warning' : 'success'}">${assessment.risk_level.toUpperCase()}</span></td>
                </tr>
                <tr>
                    <th>Probability</th>
                    <td>${(assessment.probability * 100).toFixed(1)}%</td>
                </tr>
            </table>
        </div>
    `;
    
    // Parameters
    details += `
        <div class="col-md-6">
            <h5>Parameters</h5>
            <table class="table table-sm">
    `;
    
    const paramNames = {
        'Rainfall_mm_last_24h': 'Rainfall (mm/24h)',
        'Vibration_mm_s': 'Vibration (mm/s)',
        'Slope_before_deg': 'Slope Angle (deg)',
        'Crack_length_before_m': 'Crack Length (m)',
        'Crack_width_before_cm': 'Crack Width (cm)',
        'Rock_type': 'Rock Type',
        'Latitude': 'Latitude',
        'Longitude': 'Longitude'
    };
    
    for (const [key, value] of Object.entries(assessment)) {
        if (key in paramNames) {
            details += `
                <tr>
                    <th>${paramNames[key] || key}</th>
                    <td>${value}</td>
                </tr>
            `;
        }
    }
    
    details += '</table></div></div>';
    
    // Show modal with details
    const modal = new bootstrap.Modal(document.createElement('div'));
    modal._element.innerHTML = `
        <div class="modal-dialog modal-lg">
            <div class="modal-content">
                <div class="modal-header">
                    <h5 class="modal-title">Assessment Details</h5>
                    <button type="button" class="btn-close" data-bs-dismiss="modal" aria-label="Close"></button>
                </div>
                <div class="modal-body">
                    ${details}
                </div>
                <div class="modal-footer">
                    <button type="button" class="btn btn-secondary" data-bs-dismiss="modal">Close</button>
                </div>
            </div>
        </div>
    `;
    
    document.body.appendChild(modal._element);
    modal.show();
    
    // Clean up when modal is closed
    modal._element.addEventListener('hidden.bs.modal', () => {
        document.body.removeChild(modal._element);
    });
}

function updateStats() {
    if (!totalAssessmentsEl) return;
    
    const total = assessmentHistory.length;
    const lowRisk = assessmentHistory.filter(a => a.risk_level === 'low').length;
    const medRisk = assessmentHistory.filter(a => a.risk_level === 'medium').length;
    const highRisk = assessmentHistory.filter(a => a.risk_level === 'high').length;
    
    totalAssessmentsEl.textContent = total;
    lowRiskCountEl.textContent = lowRisk;
    medRiskCountEl.textContent = medRisk;
    highRiskCountEl.textContent = highRisk;
}

function formatDate(dateString) {
    const date = new Date(dateString);
    return date.toLocaleDateString('en-US', { 
        year: 'numeric', 
        month: 'short', 
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit'
    });
}

function formatDateTime(dateString) {
    const date = new Date(dateString);
    return date.toLocaleString('en-US', { 
        year: 'numeric', 
        month: 'long', 
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit'
    });
}

function showAlert(message, type = 'info') {
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type} alert-dismissible fade show`;
    alertDiv.role = 'alert';
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
    `;
    
    // Add to the top of the page
    const container = document.querySelector('.container-fluid');
    if (container) {
        container.insertBefore(alertDiv, container.firstChild);
    }
    
    // Auto-dismiss after 5 seconds
    setTimeout(() => {
        const bsAlert = new bootstrap.Alert(alertDiv);
        bsAlert.close();
    }, 5000);
}

// Export functions for testing
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        formatFeatureName,
        getRiskMessage,
        updateRiskVisualization,
        updateFeatureImportance
    };
}