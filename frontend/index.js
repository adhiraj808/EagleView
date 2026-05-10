document.addEventListener('DOMContentLoaded', () => {
    const navLive = document.getElementById('nav-live');
    const navUpload = document.getElementById('nav-upload');
    const liveContainer = document.getElementById('live-container');
    const uploadContainer = document.getElementById('upload-container');
    const viewTitle = document.getElementById('view-title');
    const viewSubtitle = document.getElementById('view-subtitle');
    const videoStream = document.getElementById('video-stream');
    const fileInput = document.getElementById('file-input');
    const processedImage = document.getElementById('processed-image');
    const detectionDetails = document.getElementById('detection-details');
    const pauseBtn = document.getElementById('pause-btn');
    const systemStatus = document.getElementById('system-status');
    const metaMode = document.getElementById('meta-mode');
    const metaConfidence = document.getElementById('meta-confidence');

    let isPaused = false;
    
    const setMetaConfidence = (value) => {
        metaConfidence.innerText = value;
    };

    const resolveMaxConfidence = (data) => {
        const maxConfidence = Number(data.max_confidence);
        if (Number.isFinite(maxConfidence)) {
            return `${(maxConfidence * 100).toFixed(1)}%`;
        }

        if (Array.isArray(data.weapon_scores) && data.weapon_scores.length > 0) {
            const score = data.weapon_scores.reduce((highest, item) => {
                const confidencePct = Number(item.confidence_pct);
                const confidence = Number(item.confidence);

                if (Number.isFinite(confidencePct)) {
                    return Math.max(highest, confidencePct);
                }

                if (Number.isFinite(confidence)) {
                    return Math.max(highest, confidence * 100);
                }

                return highest;
            }, -1);

            if (score >= 0) {
                return `${score.toFixed(1)}%`;
            }
        }

        return '--';
    };

    const buildThreatTags = (data) => {
        if (Array.isArray(data.weapon_scores) && data.weapon_scores.length > 0) {
            return data.weapon_scores
                .map(item => {
                    const confidencePct = Number(item.confidence_pct);
                    const confidence = Number(item.confidence);
                    const label = item.label || "Unknown";

                    if (Number.isFinite(confidencePct)) {
                        return `<span class="threat-tag">${label} (${confidencePct.toFixed(1)}%)</span>`;
                    }

                    if (Number.isFinite(confidence)) {
                        return `<span class="threat-tag">${label} (${(confidence * 100).toFixed(1)}%)</span>`;
                    }

                    return `<span class="threat-tag">${label}</span>`;
                })
                .join("");
        }

        if (Array.isArray(data.weapons)) {
            return data.weapons.map(w => `<span class="threat-tag">${w}</span>`).join("");
        }

        return "";
    };

    // Navigation Logic
    navLive.addEventListener('click', () => {
        navLive.classList.add('active');
        navUpload.classList.remove('active');
        liveContainer.style.display = 'block';
        uploadContainer.style.display = 'none';
        viewTitle.innerText = 'Active Radar';
        viewSubtitle.innerText = 'Neural-accelerated threat detection and tracking';
        metaMode.innerText = 'Live Feed';
        setMetaConfidence('--');
        detectionDetails.innerHTML = '<span style="color: var(--text-dim)">Scanning tactical sectors...</span>';
        if (!isPaused) videoStream.src = '/video_feed';
        pauseBtn.style.display = 'flex';
    });

    navUpload.addEventListener('click', () => {
        navUpload.classList.add('active');
        navLive.classList.remove('active');
        liveContainer.style.display = 'none';
        uploadContainer.style.display = 'flex';
        viewTitle.innerText = 'Deep Forensic';
        viewSubtitle.innerText = 'Neural pattern recognition on static data samples';
        metaMode.innerText = 'Upload Scan';
        setMetaConfidence('--');
        detectionDetails.innerHTML = '<span style="color: var(--text-dim)">Inject target data for deep analysis...</span>';
        videoStream.src = ''; 
        pauseBtn.style.display = 'none';
        processedImage.style.display = 'none';
        document.querySelector('.dropzone-container').style.display = 'flex';
    });

    // Pause / Resume Logic
    pauseBtn.addEventListener('click', () => {
        isPaused = !isPaused;
        const btnText = pauseBtn.querySelector('span');
        const btnIcon = pauseBtn.querySelector('i');

        if (isPaused) {
            videoStream.src = ''; 
            btnText.innerText = 'Resume';
            btnIcon.className = 'fas fa-play';
            pauseBtn.classList.replace('btn-secondary', 'btn-primary');
            systemStatus.classList.add('offline');
            systemStatus.innerHTML = '<i class="fas fa-satellite-dish"></i> Link Suspended';
        } else {
            videoStream.src = '/video_feed';
            btnText.innerText = 'Suspend';
            btnIcon.className = 'fas fa-pause';
            pauseBtn.classList.replace('btn-primary', 'btn-secondary');
            systemStatus.classList.remove('offline');
            systemStatus.innerHTML = '<i class="fas fa-satellite"></i> Satellite Link Active';
        }
    });

    // File Upload Logic
    fileInput.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;

        setMetaConfidence('Analyzing...');
        detectionDetails.innerHTML = '<i class="fas fa-atom fa-spin"></i> Initializing Neural Reconstruction...';
        
        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/upload', { method: 'POST', body: formData });
            const data = await response.json();

            if (data.success) {
                processedImage.src = data.image;
                processedImage.style.display = 'block';
                document.querySelector('.dropzone-container').style.display = 'none';

                if (data.detected) {
                    const tags = buildThreatTags(data);
                    setMetaConfidence(resolveMaxConfidence(data));
                    detectionDetails.innerHTML = `
                        <div class="log-entry log-alert">
                            <div class="alert-heading">
                                <i class="fas fa-biohazard"></i> POSITIVE IDENTIFICATION: HARMFUL OBJECT
                            </div>
                            <div class="threat-list">${tags}</div>
                            <div style="margin-top: 1rem; color: var(--text-dim); font-size: 0.8rem;">
                                Recommendation: Immediate intervention required.
                            </div>
                        </div>
                    `;
                } else {
                    setMetaConfidence('--');
                    detectionDetails.innerHTML = `
                        <div class="log-entry" style="background: rgba(16, 185, 129, 0.05); border-color: rgba(16, 185, 129, 0.2);">
                            <div class="alert-heading" style="color: var(--success)">
                                <i class="fas fa-shield-check"></i> SCAN RESULTS: CLEAR
                            </div>
                            <p style="color: var(--text-dim)">No high-probability threat signatures detected in the data stream.</p>
                        </div>
                    `;
                }
            }
        } catch (error) {
            setMetaConfidence('--');
            detectionDetails.innerHTML = '<span style="color: var(--danger)">CRITICAL: Kernel Panic // Link to Neural Core severed.</span>';
        }
    });

    // Terminate System
    document.getElementById('stop-btn').addEventListener('click', () => {
        videoStream.src = '';
        viewTitle.innerText = 'OFFLINE';
        viewSubtitle.innerText = 'All EagleView operational links have been terminated';
        metaMode.innerText = 'Offline';
        setMetaConfidence('--');
        systemStatus.classList.add('offline');
        systemStatus.innerHTML = '<i class="fas fa-power-off"></i> Core Offline';
    });
});
