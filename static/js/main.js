document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const uploadZone = document.getElementById("upload-zone");
    const fileInput = document.getElementById("file-input");
    const browseBtn = document.getElementById("browse-btn");
    const sampleGallery = document.getElementById("sample-gallery");
    
    const awaitingState = document.getElementById("awaiting-state");
    const loaderState = document.getElementById("prediction-loader");
    const resultState = document.getElementById("prediction-result");
    
    const previewImg = document.getElementById("preview-img");
    const confidencePercentage = document.getElementById("confidence-percentage");
    const confidenceBarFill = document.getElementById("confidence-bar-fill");
    
    const resultPlant = document.getElementById("result-plant");
    const resultStatus = document.getElementById("result-status");
    const resultCondition = document.getElementById("result-condition");
    const resultDescription = document.getElementById("result-description");
    const resultRemedies = document.getElementById("result-remedies");
    const resetBtn = document.getElementById("reset-btn");

    // Initialize gallery on load
    fetchSamples();

    // Trigger file browser on button click
    browseBtn.addEventListener("click", () => {
        fileInput.click();
    });

    // Handle file selection
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            uploadFile(e.target.files[0]);
        }
    });

    // Drag and Drop Events
    ["dragenter", "dragover"].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.add("dragover");
        }, false);
    });

    ["dragleave", "dragend", "drop"].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.remove("dragover");
        }, false);
    });

    uploadZone.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            uploadFile(files[0]);
        }
    });

    // Reset button
    resetBtn.addEventListener("click", showAwaiting);

    // Fetch and display sample gallery images
    async function fetchSamples() {
        try {
            const response = await fetch("/samples");
            if (!response.ok) throw new Error("Failed to load samples");
            const samples = await response.json();
            
            if (samples.length === 0) {
                sampleGallery.innerHTML = '<div class="gallery-placeholder">No test samples found.</div>';
                return;
            }

            sampleGallery.innerHTML = "";
            samples.forEach(sampleName => {
                const sampleItem = document.createElement("div");
                sampleItem.className = "sample-item";
                sampleItem.title = `Click to test ${sampleName}`;
                
                const img = document.createElement("img");
                img.src = `/static/samples/${sampleName}`;
                img.alt = sampleName;
                
                sampleItem.appendChild(img);
                sampleGallery.appendChild(sampleItem);
                
                // Add click listener
                sampleItem.addEventListener("click", () => {
                    diagnoseSample(sampleName);
                });
            });
        } catch (err) {
            console.error("Error fetching samples:", err);
            sampleGallery.innerHTML = '<div class="gallery-placeholder">Error loading samples.</div>';
        }
    }

    // Process a local gallery sample
    async function diagnoseSample(sampleName) {
        showLoader();
        
        const formData = new FormData();
        formData.append("sample_name", sampleName);
        
        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formData
            });
            
            const data = await response.json();
            if (data.error) {
                alert(data.error);
                showAwaiting();
            } else {
                displayResult(data);
            }
        } catch (err) {
            console.error("Inference failed:", err);
            alert("Connection error. Could not reach diagnostic server.");
            showAwaiting();
        }
    }

    // Process an uploaded custom file
    async function uploadFile(file) {
        if (!file.type.startsWith("image/")) {
            alert("Please upload a valid image file (PNG, JPG, JPEG).");
            return;
        }
        
        showLoader();
        
        const formData = new FormData();
        formData.append("image", file);
        
        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formData
            });
            
            const data = await response.json();
            if (data.error) {
                alert(data.error);
                showAwaiting();
            } else {
                displayResult(data);
            }
        } catch (err) {
            console.error("Upload failed:", err);
            alert("Connection error. Could not upload leaf photo.");
            showAwaiting();
        }
    }

    // Switch Panel States
    function showAwaiting() {
        awaitingState.classList.remove("hidden");
        loaderState.classList.add("hidden");
        resultState.classList.add("hidden");
        fileInput.value = ""; // clear file upload input
    }

    function showLoader() {
        awaitingState.classList.add("hidden");
        loaderState.classList.remove("hidden");
        resultState.classList.add("hidden");
    }

    function showResult() {
        awaitingState.classList.add("hidden");
        loaderState.classList.add("hidden");
        resultState.classList.remove("hidden");
    }

    // Update results panel with predictions
    function displayResult(data) {
        showResult();
        
        // Image preview
        previewImg.src = data.image_url;
        
        // Confidence percentage text counter animation
        const targetConfidence = Math.round(data.confidence * 100);
        animateConfidenceCounter(targetConfidence);
        
        // Plant and condition
        resultPlant.textContent = data.plant;
        resultCondition.textContent = data.display_name;
        resultDescription.textContent = data.description;
        
        // Status Badge styling
        resultStatus.textContent = data.status;
        resultStatus.className = "status-badge"; // Reset classes
        if (data.status.toLowerCase() === "healthy") {
            resultStatus.classList.add("healthy");
        } else {
            resultStatus.classList.add("diseased");
        }
        
        // Remedies list
        resultRemedies.innerHTML = "";
        data.remedies.forEach(remedy => {
            const li = document.createElement("li");
            li.textContent = remedy;
            resultRemedies.appendChild(li);
        });
    }

    // Animate the confidence bar and label count
    function animateConfidenceCounter(target) {
        let current = 0;
        confidenceBarFill.style.width = "0%";
        
        // Animate bar width first
        setTimeout(() => {
            confidenceBarFill.style.width = `${target}%`;
        }, 100);
        
        // Animate numeric text
        const interval = setInterval(() => {
            if (current >= target) {
                current = target;
                clearInterval(interval);
            }
            confidencePercentage.textContent = `${current}%`;
            
            // Increment speed
            if (target - current > 10) {
                current += 3;
            } else {
                current += 1;
            }
        }, 15);
    }
});
