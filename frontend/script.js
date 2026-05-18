const uploadArea = document.getElementById('upload-area');
const fileInput = document.getElementById('file-input');
const uploadPlaceholder = document.getElementById('upload-placeholder');
const previewContainer = document.getElementById('preview-container');
const imagePreview = document.getElementById('image-preview');
const classifyBtn = document.getElementById('classify-btn');
const resetBtn = document.getElementById('reset-btn');
const scanner = document.getElementById('scanner');
const resultsPanel = document.getElementById('results-panel');
const loadingState = document.getElementById('loading-state');
const predictionsDiv = document.getElementById('predictions');
const historySection = document.getElementById('history-section');
const historyGrid = document.getElementById('history-grid');

let currentFile = null;
const API_URL = 'http://127.0.0.1:8000/predict';
const HISTORY_URL = 'http://127.0.0.1:8000/history';

// Fetch and Render History
async function fetchHistory() {
    try {
        const response = await fetch(HISTORY_URL);
        if (!response.ok) return;
        const data = await response.json();
        const history = data.history;
        
        if (history && history.length > 0) {
            historySection.classList.remove('hidden');
            historyGrid.innerHTML = '';
            
            history.forEach(item => {
                const historyEl = document.createElement('div');
                historyEl.className = 'history-item';
                
                if (item.predictions === null) {
                    historyEl.innerHTML = `
                        <img src="${item.image_url}" alt="Not an animal" class="history-image" loading="lazy" style="filter: grayscale(100%); opacity: 0.7;">
                        <div class="history-info">
                            <div class="history-species" style="color: #ff9800; font-size: 0.9rem;">Not an Animal</div>
                            <div class="history-confidence">N/A</div>
                        </div>
                    `;
                } else {
                    const topPrediction = item.predictions[0];
                    const percentage = (topPrediction.confidence * 100).toFixed(1);
                    historyEl.innerHTML = `
                        <img src="${item.image_url}" alt="${topPrediction.class}" class="history-image" loading="lazy">
                        <div class="history-info">
                            <div class="history-species">${topPrediction.class}</div>
                            <div class="history-confidence">${percentage}%</div>
                        </div>
                    `;
                }
                historyGrid.appendChild(historyEl);
            });
        }
    } catch (error) {
        console.error('Failed to fetch history:', error);
    }
}

window.addEventListener('DOMContentLoaded', fetchHistory);

// Drag & Drop Events
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});

uploadArea.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload a valid image file.');
        return;
    }
    
    currentFile = file;
    const reader = new FileReader();
    
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        uploadPlaceholder.classList.add('hidden');
        previewContainer.classList.remove('hidden');
        classifyBtn.disabled = false;
        resetBtn.classList.remove('hidden');
    };
    
    reader.readAsDataURL(file);
}

resetBtn.addEventListener('click', () => {
    currentFile = null;
    fileInput.value = '';
    imagePreview.src = '';
    uploadPlaceholder.classList.remove('hidden');
    previewContainer.classList.add('hidden');
    classifyBtn.disabled = true;
    resetBtn.classList.add('hidden');
    resultsPanel.classList.add('hidden');
    scanner.classList.add('hidden');
});

classifyBtn.addEventListener('click', async () => {
    if (!currentFile) return;

    // UI State
    scanner.classList.remove('hidden');
    resultsPanel.classList.remove('hidden');
    loadingState.classList.remove('hidden');
    predictionsDiv.innerHTML = '';
    classifyBtn.disabled = true;

    const formData = new FormData();
    formData.append('file', currentFile);

    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`Server responded with ${response.status}`);
        }

        const data = await response.json();
        
        if (data.predictions === null) {
            displayResults(null, data.message);
        } else {
            displayResults(data.predictions);
        }
        
        // Refresh history to show the newly classified image
        fetchHistory();
    } catch (error) {
        console.error('Error during classification:', error);
        loadingState.classList.add('hidden');
        predictionsDiv.innerHTML = `<p style="color: #ff4d4d; font-weight: 600;">Error: Could not connect to the backend API. Please ensure the server is running.</p>`;
    } finally {
        scanner.classList.add('hidden');
        loadingState.classList.add('hidden');
        classifyBtn.disabled = false;
    }
});

function displayResults(predictions, message = null) {
    predictionsDiv.innerHTML = '';
    
    if (predictions === null) {
        predictionsDiv.innerHTML = `
            <div style="text-align: center; padding: 1.5rem; background: rgba(255, 152, 0, 0.1); border: 1px solid rgba(255, 152, 0, 0.3); border-radius: 12px;">
                <i class="fa-solid fa-triangle-exclamation" style="font-size: 2.5rem; color: #ff9800; margin-bottom: 10px;"></i>
                <h3 style="color: #ff9800; margin-bottom: 5px;">${message || 'No animal detected.'}</h3>
                <p style="color: var(--text-muted); font-size: 0.95rem;">
                    Please upload an image containing a recognizable animal.
                </p>
            </div>
        `;
        return;
    }

    if (!predictions || predictions.length === 0) {
        predictionsDiv.innerHTML = '<p>No predictions could be made.</p>';
        return;
    }

    predictions.forEach((pred, index) => {
        const percentage = (pred.confidence * 100).toFixed(2);
        
        const item = document.createElement('div');
        item.className = 'prediction-item';
        
        item.innerHTML = `
            <div class="prediction-header">
                <span class="species-name">${pred.class}</span>
                <span class="confidence-score">${percentage}%</span>
            </div>
            <div class="progress-bar-bg">
                <div class="progress-bar-fill" id="bar-${index}"></div>
            </div>
        `;
        
        predictionsDiv.appendChild(item);
        
        // Animate the bar
        setTimeout(() => {
            const bar = document.getElementById(`bar-${index}`);
            if (bar) bar.style.width = `${percentage}%`;
        }, 100);
    });
}
