// ── DOM Elements ────────────────────────────────────
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const filenameEl = document.getElementById('filename');
const generateBtn = document.getElementById('generateBtn');
const stagesEl = document.getElementById('stages');
const resultCard = document.getElementById('resultCard');
const resultFilename = document.getElementById('resultFilename');
const resultMeta = document.getElementById('resultMeta');
const reportText = document.getElementById('reportText');
const historyList = document.getElementById('historyList');

let selectedFile = null;
const CHUNK_SIZE = 2 * 1024 * 1024;

// ── Drop Zone Events ────────────────────────────────
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) selectFile(file);
});

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) selectFile(file);
});

// ── File Selection ──────────────────────────────────
function selectFile(file) {
    const name = file.name;
    if (!name.endsWith('.nii.gz') && !name.endsWith('.npz')) {
        alert('.nii.gz veya .npz dosyasi secin.');
        return;
    }
    selectedFile = file;
    const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
    filenameEl.textContent = `${name} (${sizeMB} MB)`;
    filenameEl.style.display = 'block';
    generateBtn.disabled = false;
}

// ── Stage UI Helpers ────────────────────────────────
function resetStages() {
    stagesEl.style.display = 'none';
    stagesEl.innerHTML = '';
}

function addStage(id, label) {
    stagesEl.style.display = 'block';
    const div = document.createElement('div');
    div.className = 'stage';
    div.id = `stage-${id}`;
    div.innerHTML = `
        <div class="stage-spinner"></div>
        <span class="stage-label">${label}</span>
        <span class="stage-time" id="time-${id}"></span>
    `;
    stagesEl.appendChild(div);
}

function updateStageLabel(id, label) {
    const el = document.querySelector(`#stage-${id} .stage-label`);
    if (el) el.textContent = label;
}

function updateStageTime(id, text) {
    const el = document.getElementById(`time-${id}`);
    if (el) el.textContent = text;
}

function completeStage(id, timeText) {
    const div = document.getElementById(`stage-${id}`);
    if (!div) return;
    div.classList.add('done');
    const spinner = div.querySelector('.stage-spinner');
    if (spinner) spinner.textContent = '\u2713';
    if (timeText) updateStageTime(id, timeText);
}

function failStage(id, msg) {
    const div = document.getElementById(`stage-${id}`);
    if (!div) return;
    div.classList.add('error');
    const spinner = div.querySelector('.stage-spinner');
    if (spinner) spinner.textContent = '\u2717';
    updateStageTime(id, msg);
}

function forceRepaint() {
    return new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
}

function startTimer(id) {
    let s = 0;
    return setInterval(() => { s++; updateStageTime(id, s + 's'); }, 1000);
}

// ── Chunked Upload ──────────────────────────────────
async function uploadFileChunked(file) {
    const totalChunks = Math.ceil(file.size / CHUNK_SIZE);
    const uploadId = Date.now().toString(36) + Math.random().toString(36).substr(2, 5);
    const t0 = Date.now();
    const totalMB = (file.size / 1024 / 1024).toFixed(1);

    for (let i = 0; i < totalChunks; i++) {
        const start = i * CHUNK_SIZE;
        const end = Math.min(start + CHUNK_SIZE, file.size);
        const chunk = file.slice(start, end);

        const fd = new FormData();
        fd.append('file', chunk, `chunk_${i}`);
        fd.append('upload_id', uploadId);
        fd.append('chunk_index', i.toString());
        fd.append('total_chunks', totalChunks.toString());
        fd.append('filename', file.name);

        const res = await fetch('/api/upload_chunk', { method: 'POST', body: fd });
        if (!res.ok) throw new Error('Upload failed: ' + res.status);

        const pct = Math.round(((i + 1) / totalChunks) * 100);
        const sec = ((Date.now() - t0) / 1000).toFixed(0);
        const upMB = Math.min(((i + 1) * CHUNK_SIZE / 1024 / 1024), parseFloat(totalMB)).toFixed(1);
        updateStageLabel('upload', `Dosya yukleniyor... ${pct}% (${upMB}/${totalMB} MB)`);
        updateStageTime('upload', sec + 's');
        await forceRepaint();
    }

    return { uploadId, totalChunks, uploadTime: ((Date.now() - t0) / 1000).toFixed(1) };
}

// ── Generate Report ─────────────────────────────────
generateBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    generateBtn.disabled = true;
    resultCard.classList.remove('active');
    resetStages();

    addStage('upload', 'Dosya yukleniyor... 0%');
    addStage('preprocess', 'On isleme yapiliyor...');
    addStage('inference', 'Rapor uretiliyor...');

    try {
        // ── Step 1: Upload chunks ─────────────────────
        const { uploadId, totalChunks, uploadTime } = await uploadFileChunked(selectedFile);
        completeStage('upload', uploadTime + 's');
        await forceRepaint();

        // ── Step 2: Preprocess (separate API call) ────
        const prepTimer = startTimer('preprocess');

        const prepFd = new FormData();
        prepFd.append('upload_id', uploadId);
        prepFd.append('filename', selectedFile.name);
        prepFd.append('total_chunks', totalChunks.toString());

        const prepRes = await fetch('/api/preprocess', { method: 'POST', body: prepFd });
        clearInterval(prepTimer);

        if (!prepRes.ok) {
            const err = await prepRes.json();
            throw new Error(err.detail || 'Preprocessing failed');
        }

        const prepData = await prepRes.json();
        completeStage('preprocess', prepData.preprocess_time_sec + 's');
        await forceRepaint();

        // ── Step 3: Inference (separate API call) ─────
        const infTimer = startTimer('inference');

        const infFd = new FormData();
        infFd.append('upload_id', uploadId);

        const infRes = await fetch('/api/inference', {
            method: 'POST',
            body: infFd,
            signal: AbortSignal.timeout(300000),
        });
        clearInterval(infTimer);

        if (!infRes.ok) {
            const err = await infRes.json();
            throw new Error(err.detail || 'Inference failed');
        }

        const data = await infRes.json();
        completeStage('inference', data.inference_time_sec + 's');

        // Show result
        resultFilename.textContent = data.filename;
        resultMeta.textContent = [
            `${data.num_slices} slice`,
            `${data.file_size_mb} MB`,
            `On isleme: ${prepData.preprocess_time_sec}s`,
            `Inference: ${data.inference_time_sec}s`,
        ].join('  |  ');
        reportText.textContent = data.report;
        resultCard.classList.add('active');

    } catch (err) {
        failStage('upload', '');
        resultFilename.textContent = 'Hata';
        resultMeta.textContent = '';
        reportText.textContent = 'Hata: ' + err.message;
        resultCard.classList.add('active');
    } finally {
        generateBtn.disabled = false;
        loadHistory();
    }
});

// ── Load History ────────────────────────────────────
async function loadHistory() {
    try {
        const res = await fetch('/api/history');
        const data = await res.json();
        historyList.innerHTML = '';

        if (data.total === 0) {
            historyList.innerHTML = '<p style="color: var(--text-dim); font-size: 0.9rem;">Henuz rapor uretilmedi.</p>';
            return;
        }

        data.reports.forEach((item) => {
            const div = document.createElement('div');
            div.className = 'history-item';
            div.innerHTML = `
                <div class="hi-top">
                    <div class="hi-info">
                        <div class="hi-filename">${item.filename}</div>
                        <div class="hi-date">${item.generated_at}</div>
                    </div>
                    <button class="btn-delete" title="Sil">x</button>
                </div>
                <div class="hi-preview">${item.report.substring(0, 120)}...</div>
            `;

            // Click on item to view report
            div.querySelector('.hi-info').addEventListener('click', () => {
                resultFilename.textContent = item.filename;
                resultMeta.textContent = item.generated_at;
                reportText.textContent = item.report;
                resultCard.classList.add('active');
                window.scrollTo({ top: 0, behavior: 'smooth' });
            });

            // Delete button
            div.querySelector('.btn-delete').addEventListener('click', async (e) => {
                e.stopPropagation();
                try {
                    const res = await fetch(`/api/history/${item.id}`, { method: 'DELETE' });
                    if (res.ok) {
                        div.remove();
                    }
                } catch (err) {
                    console.error('Silinemedi:', err);
                }
            });

            historyList.appendChild(div);
        });
    } catch (err) {
        console.error('Gecmis yuklenemedi:', err);
    }
}

loadHistory();