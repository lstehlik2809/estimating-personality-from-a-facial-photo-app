// Browser port of estimating-personality-from-a-facial-photo.py
// Pipeline (mirrors DeepFace.represent with Facenet512): detect face -> level the eyes -> crop ->
// letterbox to 160x160 -> scale to [0, 1] -> FaceNet-512 -> L2-normalise -> cosine similarity.

import { example } from './example.js';
import { compare, selectedCrops, editorBounds, fromFrame, toFrame } from './comparison.mjs?v=4';

const ORT_DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';
const MP_WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const MODEL_URL = 'models/facenet512.onnx';
const DETECTOR_URL = 'models/blaze_face_short_range.tflite';
const INPUT_SIZE = 160;
const MAX_SIDE = 1280; // photos are downscaled to this before detection

// The crop is a square placed from the two eye positions. These proportions were measured from the
// boxes that DeepFace's default OpenCV detector (used by the Python script) puts on the same faces.
const CROP = { sidePerEyeDistance: 2.7, eyeLineFromTop: 0.39 };

// "A" composites average people high in the trait, "B" composites people low in it.
// Neuroticism is reported reversed, as emotional stability, exactly like the original script.
const TRAITS = [
  { key: 'Agr', name: 'Agreeableness', reversed: false },
  { key: 'Con', name: 'Conscientiousness', reversed: false },
  { key: 'Ext', name: 'Extraversion', reversed: false },
  { key: 'Neu', name: 'Emotional stability', reversed: true },
  { key: 'Ope', name: 'Openness', reversed: false },
];

const $ = (id) => document.getElementById(id);
const els = {
  tabUpload: $('tab-upload'), tabCamera: $('tab-camera'),
  panelUpload: $('panel-upload'), panelCamera: $('panel-camera'),
  dropzone: $('dropzone'), fileInput: $('file-input'),
  video: $('video'), camMsg: $('cam-msg'), camStart: $('cam-start'), camShoot: $('cam-shoot'), camStop: $('cam-stop'),
  photoCanvas: $('photo-canvas'), editor: $('editor'),
  cropper: $('cropper'), cropSource: $('crop-source'), cropBox: $('crop-box'),
  vfGuide: $('vf-guide'),
  run: $('run'), runNote: $('run-note'),
  progress: $('progress'), progressFill: $('progress-fill'), progressLabel: $('progress-label'),
  error: $('error'), results: $('results'), traits: $('traits'), cropCanvas: $('crop-canvas'),
};

const state = {
  hasPhoto: false, gender: 'M', sample: true, mode: 'base', manual: false, busy: false, stream: null,
  auto: null, area: null, crop: null,
};
let photoId = 0;
let sessionPromise = null;
let detectorPromise = null;
const compositeCache = {}; // gender -> { Agr_MA: Float32Array, ... }

let intake = 0, cameraRequest = 0;
const theme = $('theme');
function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  theme.textContent = dark ? 'Light mode' : 'Dark mode';
}
setTheme(matchMedia('(prefers-color-scheme: dark)').matches);
theme.onclick = () => setTheme(document.documentElement.dataset.theme !== 'dark');

function updateCropControls() {
  const { manual } = state;
  const label = manual ? 'My crop' : 'Auto';
  if ($('base-label').textContent === label && els.run.dataset.mode === state.mode) return;
  els.run.dataset.mode = state.mode;
  $('base-caption').textContent = $('base-label').textContent = label;
  $('base-info').textContent = manual
    ? 'My crop uses the frame you chose.'
    : 'Auto finds and crops the face for you.';
  els.run.textContent = state.mode === 'both' ? 'Compare both crops'
    : state.mode === 'tight' ? 'Use tighter crop' : 'Compare my photo';
}

function invalidate() {
  updateCropControls();
  $('entry').hidden = state.sample || state.hasPhoto;
  els.run.hidden = state.sample;
  els.editor.hidden = !state.hasPhoto;
  els.results.hidden = state.hasPhoto;
  $('input-title').textContent = state.sample ? 'Example photo' : state.hasPhoto ? 'What FaceNet sees' : 'Your photo';
  $('edit').hidden = true;
  $('pair').hidden = $('chart').hidden = true;
  $('context').textContent = state.sample ? 'Loading the example…'
    : 'Choose a file or take a photo. You can adjust the automatic crop before comparing.';
  $('finding').textContent = '';
  els.traits.replaceChildren();
  $('data').replaceChildren();
  $('numbers').open = false;
  for (const canvas of [els.cropCanvas, $('tight-canvas')]) canvas.width = INPUT_SIZE;
  if (state.crop) renderCrop();
}

function photoMode(sample) {
  intake++;
  photoId++;
  selectTab('upload');
  state.sample = sample;
  // Keep the crop options next to the live preview, including on mobile.
  if (sample) $('composites').after($('crop-options'));
  else $('composites').before($('crop-options'));
  state.manual = false;
  state.mode = 'base';
  document.querySelector('input[name="mode"][value="base"]').checked = true;
  state.hasPhoto = false;
  drag = null;
  state.auto = state.area = state.crop = null;
  els.cropBox.hidden = true;
  $('frame-help').textContent = '';
  els.fileInput.value = '';
  els.photoCanvas.width = els.cropSource.width = 0;
  $('reset').hidden = sample;
  $('own').hidden = !sample;
  showError(null);
  invalidate();
  refreshRunButton();
  if (sample) showExample();
}

$('edit').onclick = () => {
  invalidate();
  els.cropBox.focus({preventScroll:true});
  els.editor.scrollIntoView({block:matchMedia('(max-width: 900px)').matches ? 'start' : 'nearest'});
};
$('replace').onclick = $('own').onclick = () => { photoMode(false); els.tabUpload.focus(); };
$('reset').onclick = () => { photoMode(true); $('own').focus(); };

// ---------- UI: tabs ----------
function selectTab(which) {
  const upload = which === 'upload';
  els.tabUpload.setAttribute('aria-selected', String(upload));
  els.tabCamera.setAttribute('aria-selected', String(!upload));
  els.tabUpload.tabIndex = upload ? 0 : -1;
  els.tabCamera.tabIndex = upload ? -1 : 0;
  els.panelUpload.hidden = !upload;
  els.panelCamera.hidden = upload;
  if (upload) stopCamera();
}
els.tabUpload.addEventListener('click', () => selectTab('upload'));
els.tabCamera.addEventListener('click', () => selectTab('camera'));
for (const tab of [els.tabUpload, els.tabCamera]) {
  tab.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    const other = tab === els.tabUpload ? els.tabCamera : els.tabUpload;
    other.focus();
    other.click();
  });
}

// ---------- UI: photo intake ----------
// Keep the original pixels for inference. The editing canvas is a levelled
// view of the same pixels, not another input to the embedding model.
function setPhoto(source, width, height) {
  const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
  const photo = els.photoCanvas;
  photo.width = Math.max(1, Math.round(width * scale));
  photo.height = Math.max(1, Math.round(height * scale));
  photo.getContext('2d').drawImage(source, 0, 0, photo.width, photo.height);
  state.hasPhoto = true;
  showError(null);
  invalidate();
  detectFrame();
  $('editor-title').focus({preventScroll:true});
  els.editor.scrollIntoView({block:matchMedia('(max-width: 900px)').matches ? 'start' : 'nearest'});
}

const MIN_CROP = 0.12;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function paintEditor(face) {
  const area = state.area = editorBounds(els.photoCanvas, face);
  const canvas = els.cropSource;
  canvas.width = area.width;
  canvas.height = area.height;
  els.cropper.style.setProperty('--ratio', area.width / area.height);
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, area.width, area.height);
  ctx.translate(-area.x, -area.y);
  if (face) {
    ctx.translate(face.pivot.x, face.pivot.y);
    ctx.rotate(-face.angle);
    ctx.translate(-face.pivot.x, -face.pivot.y);
  }
  ctx.drawImage(els.photoCanvas, 0, 0);
}

async function detectFrame() {
  const id = ++photoId;
  state.auto = state.crop = null;
  els.cropBox.hidden = $('inset').hidden = $('inset-help').hidden = true;
  $('restore').hidden = false;
  $('restore').disabled = true;
  $('frame-help').textContent = 'Finding your face…';
  $('input-title').textContent = 'Preparing preview…';
  paintEditor(null);
  refreshRunButton();
  try {
    const detector = await getDetector();
    if (id !== photoId) return;
    state.auto = findFace(detector, els.photoCanvas);
    if (state.auto) {
      paintEditor(state.auto);
      restoreAuto();
    } else {
      state.crop = {x:.1, y:.1, w:.8, h:.8};
      $('restore').hidden = true;
      applyFrame();
    }
  } catch {
    if (id !== photoId) return;
    $('input-title').textContent = 'Your photo';
    $('frame-help').textContent = 'The face detector could not load. Check your connection and try again.';
    $('restore').textContent = 'Retry auto crop';
    $('restore').disabled = false;
  }
}

function restoreAuto() {
  state.manual = false;
  state.crop = toFrame(state.auto.box, state.area);
  $('restore').textContent = 'Reset to Auto';
  $('restore').hidden = false;
  showError(null);
  renderCrop();
  refreshRunButton();
}
$('restore').onclick = () => {
  if (!state.auto) return detectFrame();
  restoreAuto();
  els.cropBox.focus({preventScroll:true});
};

function currentFrame() {
  if (!state.manual) return state.auto;
  return { ...state.auto, angle: state.auto?.angle ?? 0, box: fromFrame(state.crop, state.area) };
}

function currentCrops() {
  return selectedCrops(state.mode, currentFrame()).map(face => cropFace(els.photoCanvas, face));
}

function showPreviews(crops) {
  const indices = cropIndices();
  [els.cropCanvas, $('tight-canvas')].forEach((el,i) => {
    const pos = indices.indexOf(i);
    el.parentElement.hidden = pos < 0;
    el.width = INPUT_SIZE;
    if (pos >= 0) el.getContext('2d').drawImage(crops[pos], 0, 0);
  });
  $('pair').hidden = false;
}

function applyFrame() {
  state.manual = true;
  showError(null);
  renderCrop();
  refreshRunButton();
}

function renderCrop() {
  $('input-title').textContent = 'What FaceNet sees';
  updateCropControls();
  const { x, y, w, h } = state.crop;
  const place = (el,x,y,w,h) => Object.assign(el.style,
    {left:x*100+'%', top:y*100+'%', width:w*100+'%', height:h*100+'%'});
  els.cropBox.hidden = false;
  place(els.cropBox, x,y,w,h);
  $('inset').hidden = $('inset-help').hidden = state.mode === 'base';
  place($('inset'), x+w*.05, y+h*.05, w*.9, h*.9);
  $('restore').disabled = !state.manual;
  const message = (!state.auto ? 'No face found. Frame your face manually.' :
    state.manual ? 'You’re using your own crop.' : 'The white frame is the automatic crop.') +
    ' Drag it to move it or drag a corner to resize it.';
  if ($('frame-help').textContent !== message) $('frame-help').textContent = message;
  showPreviews(currentCrops());
}

let drag = null;
els.cropBox.addEventListener('pointerdown', (e) => {
  if (drag || !e.isPrimary || e.button !== 0) return;
  drag = {
    handle: e.target.dataset.h || 'move', x: e.clientX, y: e.clientY,
    start: { ...state.crop }, rect: els.cropper.getBoundingClientRect(),
  };
  els.cropBox.setPointerCapture(e.pointerId);
  e.preventDefault();
});
els.cropBox.addEventListener('pointermove', (e) => {
  if (!drag || !e.isPrimary || state.busy) return;
  const dx = (e.clientX - drag.x) / drag.rect.width;
  const dy = (e.clientY - drag.y) / drag.rect.height;
  const s = drag.start;
  if (!dx && !dy && !state.manual) return;
  if (drag.handle === 'move') {
    state.crop = { ...s, x: clamp(s.x + dx, 0, 1 - s.w), y: clamp(s.y + dy, 0, 1 - s.h) };
  } else {
    let l = s.x, t = s.y, r = s.x + s.w, b = s.y + s.h;
    if (drag.handle.includes('w')) l = clamp(s.x + dx, 0, r - MIN_CROP);
    if (drag.handle.includes('e')) r = clamp(s.x + s.w + dx, l + MIN_CROP, 1);
    if (drag.handle.includes('n')) t = clamp(s.y + dy, 0, b - MIN_CROP);
    if (drag.handle.includes('s')) b = clamp(s.y + s.h + dy, t + MIN_CROP, 1);
    state.crop = { x: l, y: t, w: r - l, h: b - t };
  }
  applyFrame();
});
for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) els.cropBox.addEventListener(type, () => { drag = null; });

els.cropBox.addEventListener('keydown', (e) => {
  const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (!dir) return;
  e.preventDefault();
  const step = 0.02, c = state.crop;
  if (e.shiftKey) {
    c.w = clamp(c.w + dir[0] * step, MIN_CROP, 1 - c.x);
    c.h = clamp(c.h + dir[1] * step, MIN_CROP, 1 - c.y);
  } else {
    c.x = clamp(c.x + dir[0] * step, 0, 1 - c.w);
    c.y = clamp(c.y + dir[1] * step, 0, 1 - c.h);
  }
  applyFrame();
});

async function loadFile(file) {
  if (!file || state.busy) return;
  const id = ++intake;
  els.fileInput.value = '';
  if (!file.type.startsWith('image/')) {
    showError('That file is not an image. Please choose a JPG, PNG or WebP photo.');
    return;
  }
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
    if (id !== intake) { bitmap.close(); return; }
    setPhoto(bitmap, bitmap.width, bitmap.height);
    bitmap.close();
  } catch {
    if (id !== intake) return;
    showError('This image could not be opened. Please try a different file.');
  }
}

els.fileInput.addEventListener('change', () => loadFile(els.fileInput.files[0]));
for (const type of ['dragenter', 'dragover']) {
  els.dropzone.addEventListener(type, (e) => { e.preventDefault(); els.dropzone.classList.add('is-over'); });
}
for (const type of ['dragleave', 'drop']) {
  els.dropzone.addEventListener(type, (e) => { e.preventDefault(); els.dropzone.classList.remove('is-over'); });
}
els.dropzone.addEventListener('drop', (e) => loadFile(e.dataTransfer.files[0]));

// ---------- UI: camera ----------
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    els.camMsg.textContent = 'This browser does not give web pages access to a camera.';
    return;
  }
  els.camMsg.textContent = 'Waiting for permission to use the camera…';
  const request = ++cameraRequest;
  els.camStart.disabled = true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false,
    });
    if (request !== cameraRequest) { stream.getTracks().forEach(t => t.stop()); return; }
    state.stream = stream;
    els.video.srcObject = stream;
    await els.video.play();
    if (request !== cameraRequest) return;
    els.camMsg.hidden = true;
    els.vfGuide.hidden = false;
    els.camStart.hidden = true;
    els.camShoot.hidden = false;
    els.camStop.hidden = false;
  } catch (err) {
    if (request !== cameraRequest) return;
    stopCamera();
    const denied = err?.name === 'NotAllowedError' || err?.name === 'SecurityError';
    const missing = err?.name === 'NotFoundError' || err?.name === 'OverconstrainedError';
    els.camMsg.hidden = false;
    els.camMsg.textContent = denied
      ? 'Camera access was blocked. Allow it in the browser’s site settings, then try again.'
      : missing ? 'No camera was found on this device.'
      : 'The camera could not be started. It may be in use by another app.';
  }
}

window.addEventListener('pagehide', stopCamera);
function stopCamera() {
  cameraRequest++;
  els.camStart.disabled = false;
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  els.video.srcObject = null;
  els.vfGuide.hidden = true;
  els.camMsg.hidden = false;
  els.camMsg.textContent = 'The camera is off.';
  els.camStart.hidden = false;
  els.camShoot.hidden = true;
  els.camStop.hidden = true;
}

els.camStart.addEventListener('click', startCamera);
els.camStop.addEventListener('click', stopCamera);
els.camShoot.addEventListener('click', () => {
  const v = els.video;
  if (!v.videoWidth) return;
  // The preview is mirrored for comfort; the captured photo is not, so it matches a normal photograph.
  intake++;
  setPhoto(v, v.videoWidth, v.videoHeight);
  stopCamera();

});

// ---------- Reference set and crop selection ----------
document.querySelectorAll('input[name="gender"], input[name="mode"]').forEach(input => {
  input.addEventListener('change', () => {
    state[input.name] = input.value;
    showError(null);
    if (state.sample) showExample();
    else if (!$('chart').hidden) run(input);
    else invalidate();
  });
});

function refreshRunButton() {
  $('inputs').inert = state.busy;
  $('reset').disabled = state.busy;
  els.editor.inert = state.busy;
  els.run.disabled = !state.crop || state.busy;
  els.runNote.textContent = state.sample
    ? 'The example uses precomputed results. Your own photo stays in your browser.'
    : 'Your photo stays in this browser. The first comparison downloads FaceNet (about 45 MB) and its software.';
}

function showError(message) {
  els.error.hidden = !message;
  els.error.textContent = message || '';
}

function setProgress(fraction, label) {
  els.progress.hidden = false;
  els.progressFill.style.transform = `scaleX(${Math.max(0, Math.min(1, fraction))})`;
  els.progressLabel.textContent = label;
}

// Yields to the browser so the progress bar can repaint (a timer, so it also works in a background tab).
const nextFrame = () => new Promise((r) => setTimeout(r, 16));

// ---------- Models ----------
async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed (${res.status}) for ${url}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(Math.min(1, received / total), received);
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { out.set(chunk, offset); offset += chunk.length; }
  return out;
}

async function loadRuntime() {
  if (window.ort) return;
  await new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = ORT_DIST + 'ort.min.js';
    script.onload = resolve;
    script.onerror = reject;
    document.head.append(script);
  });
}

function getSession(onProgress = () => {}) {
  sessionPromise ??= (async () => {
    await loadRuntime();
    ort.env.wasm.wasmPaths = ORT_DIST;
    const bytes = await fetchWithProgress(MODEL_URL, onProgress);
    return ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  })().catch((err) => { sessionPromise = null; throw err; });
  return sessionPromise;
}

function getDetector() {
  detectorPromise ??= (async () => {
    const { FaceDetector, FilesetResolver } = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
    const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
    return FaceDetector.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: DETECTOR_URL, delegate: 'CPU' },
      runningMode: 'IMAGE',
      minDetectionConfidence: 0.5,
    });
  })().catch((err) => { detectorPromise = null; throw err; });
  return detectorPromise;
}

// ---------- Face detection, alignment, crop ----------
function largestFace(detections) {
  let best = null;
  for (const d of detections) {
    const b = d.boundingBox;
    if (!b || !d.keypoints || d.keypoints.length < 2) continue;
    if (!best || b.width * b.height > best.boundingBox.width * best.boundingBox.height) best = d;
  }
  return best;
}

// Returns { box: {x, y, w, h}, angle } in the coordinates of `canvas`, or null when no face is found.
// Tightly cropped faces (like the composites) are retried with a margin, which the detector needs.
function findFace(detector, canvas) {
  for (const pad of [0, 0.5]) {
    let target = canvas;
    let ox = 0, oy = 0;
    if (pad) {
      ox = Math.round(canvas.width * pad);
      oy = Math.round(canvas.height * pad);
      target = document.createElement('canvas');
      target.width = canvas.width + 2 * ox;
      target.height = canvas.height + 2 * oy;
      const ctx = target.getContext('2d');
      ctx.fillStyle = '#808080';
      ctx.fillRect(0, 0, target.width, target.height);
      ctx.drawImage(canvas, ox, oy);
    }
    const face = largestFace(detector.detect(target).detections);
    if (!face) continue;
    const [eyeA, eyeB] = face.keypoints; // subject's right eye, then left eye (normalised coordinates)
    const ax = eyeA.x * target.width - ox, ay = eyeA.y * target.height - oy;
    const bx = eyeB.x * target.width - ox, by = eyeB.y * target.height - oy;
    const side = Math.hypot(bx - ax, by - ay) * CROP.sidePerEyeDistance;
    const cx = (ax + bx) / 2, cy = (ay + by) / 2;
    return {
      box: { x: cx - side / 2, y: cy - side * CROP.eyeLineFromTop, w: side, h: side },
      pivot: { x: cx, y: cy },
      angle: Math.atan2(by - ay, bx - ax),
    };
  }
  return null;
}

// Rotates the image about the face centre so the eyes are level, crops the box, and letterboxes it
// into a 160x160 black square (DeepFace's resize-with-padding).
function cropFace(canvas, face) {
  const out = document.createElement('canvas');
  out.width = INPUT_SIZE;
  out.height = INPUT_SIZE;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  const { x, y, w, h } = face.box;
  const scale = INPUT_SIZE / Math.max(w, h);
  ctx.save();
  ctx.beginPath();
  ctx.rect((INPUT_SIZE - w * scale) / 2, (INPUT_SIZE - h * scale) / 2, w * scale, h * scale);
  ctx.clip();
  ctx.imageSmoothingQuality = 'high';
  const pivot = face.pivot ?? { x: x + w / 2, y: y + h / 2 };
  ctx.translate((INPUT_SIZE - w * scale) / 2, (INPUT_SIZE - h * scale) / 2);
  ctx.scale(scale, scale);
  ctx.translate(pivot.x - x, pivot.y - y);
  ctx.rotate(-face.angle);
  ctx.translate(-pivot.x, -pivot.y);
  ctx.drawImage(canvas, 0, 0);
  ctx.restore();
  return out;
}

// ---------- Embedding ----------
async function embed(session, faceCanvas) {
  const { data } = faceCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const input = new Float32Array(INPUT_SIZE * INPUT_SIZE * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    // Channel order is blue, green, red: that is what DeepFace.represent feeds this model.
    input[j] = data[i + 2] / 255;
    input[j + 1] = data[i + 1] / 255;
    input[j + 2] = data[i] / 255;
  }
  const tensor = new ort.Tensor('float32', input, [1, INPUT_SIZE, INPUT_SIZE, 3]);
  const output = await session.run({ [session.inputNames[0]]: tensor });
  const vec = Float32Array.from(output[session.outputNames[0]].data);
  let norm = 0;
  for (const v of vec) norm += v * v;
  norm = Math.sqrt(norm);
  return vec.map((v) => v / norm);
}

const cosine = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Could not load ${src}`));
    img.src = src;
  });
}

async function embedComposite(session, detector, name) {
  const img = await loadImage(`images/${name}.png`);
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  canvas.getContext('2d').drawImage(img, 0, 0);
  const face = findFace(detector, canvas)
    ?? { box: { x: 0, y: 0, w: canvas.width, h: canvas.height }, angle: 0 };
  return embed(session, cropFace(canvas, face));
}

// ---------- Run ----------
async function run(control) {
  if (state.busy || !state.hasPhoto || !state.gender || !state.crop) return;
  intake++;
  stopCamera();
  drag = null;
  state.busy = true;
  refreshRunButton();
  showError(null);
  if (control) {
    // Keep the controls in place while recomputing after a radio change.
    $('chart').style.visibility = 'hidden';
    $('pair').style.visibility = 'hidden';
    $('context').textContent = 'Comparing your photo…';
  }
  const gender = state.gender;

  try {
    const crops = currentCrops();
    const detector = await getDetector();
    if (state.manual && !findFace(detector, cropFace(els.photoCanvas, currentFrame()))) {
      throw new UserError('No face was found in the frame. Include the whole face or choose a different photo.');
    }
    setProgress(0.02, 'Loading the face-recognition model…');
    const session = await getSession((p, bytes) =>
      setProgress(0.02 + 0.5 * p, `Downloading the model… ${(bytes / 1048576).toFixed(0)} MB`));
    setProgress(0.55, 'Comparing your photo…');
    await nextFrame();
    const vectors = [];
    for (const crop of crops) vectors.push(await embed(session, crop));

    const names = TRAITS.flatMap((t) => [`${t.key}_${gender}A`, `${t.key}_${gender}B`]);
    compositeCache[gender] ??= {};
    const cache = compositeCache[gender];
    let done = 0;
    for (const name of names) {
      setProgress(0.6 + 0.4 * (done / names.length), `Comparing with composite faces… ${done + 1} of ${names.length}`);
      if (!cache[name]) {
        await nextFrame();
        cache[name] = await embedComposite(session, detector, name);
      }
      done++;
    }

    const similarities = vec => Object.fromEntries(names.map(name =>
      [name.replace('_' + gender, ''), cosine(vec, cache[name])]));
    renderResults(vectors.map(similarities), crops);
    if (!control) {
      els.results.focus({ preventScroll: true });
      els.results.scrollIntoView({block:'nearest'});
    }
    els.progress.hidden = true;
  } catch (err) {
    els.progress.hidden = true;
    invalidate();
    console.error(err);
    showError(err instanceof UserError ? err.message
      : 'Something went wrong while loading the models or analysing the photo. Check your connection and try again.');
  } finally {
    $('chart').style.visibility = '';
    $('pair').style.visibility = '';
    state.busy = false;
    refreshRunButton();
    control?.focus({ preventScroll: true });
  }
}

class UserError extends Error {}

els.run.addEventListener('click', () => run());

// ---------- Results ----------
const fmt = value => value.toFixed(3).replace('-0.000', '0.000');
const signed = value => {
  if (value !== 0 && Math.abs(value) < .0005) return (value > 0 ? '+' : '−') + Math.abs(value).toPrecision(1);
  return (value > 0 ? '+' : value < 0 ? '−' : '') + fmt(Math.abs(value));
};
function cropIndices() {
  return state.mode === 'both' ? [0, 1] : [state.mode === 'base' ? 0 : 1];
}
const examples = ['standard', 'tight'].map(name => {
  const img = new Image();
  img.src = 'images/example-' + name + '.png';
  return img;
});

async function showExample() {
  try {
    await Promise.all(examples.map(img => img.decode()));
    if (state.sample) {
      const indices = cropIndices();
      renderResults(indices.map(i => example[state.gender][i]), indices.map(i => examples[i]));
    }
  } catch {
    if (state.sample) showError('The example could not load. Refresh the page or try your own photo.');
  }
}

function renderResults(sets, crops) {
  const rows = compare(TRAITS, sets, state.gender);
  const maxGap = Math.max(...rows.flatMap(r => r.scores.map(s => Math.abs(s.gap))));
  const bound = Math.max(.15, Math.ceil(maxGap * 20) / 20);
  const setName = state.gender === 'M' ? 'male' : 'female';
  const indices = cropIndices();
  const labels = indices.map(i => i ? 'Tighter' : $('base-label').textContent);
  const marker = i => indices[i] ? 'tight' : '';
  const value = (text,i) => `<b class="${indices[i] ? 'tight-value' : 'base-value'}"><i class="marker ${marker(i)}"></i>${text}</b>`;
  $('legend').innerHTML = labels.map(value).join('');
  $('chart').classList.toggle('single', crops.length === 1);
  showPreviews(crops);
  $('chart').hidden = false;
  els.editor.hidden = true;
  els.results.hidden = false;
  $('input-title').textContent = state.sample ? 'Example photo' : 'Your photo';
  $('entry').hidden = els.run.hidden = true;
  $('edit').hidden = state.sample;
  $('context').textContent = (state.sample ? 'Example photo' : 'Your photo') + ' · ' + setName +
    ' composites. Each bar points to the more similar face. The number is the gap in cosine similarity (high minus low).';
  $('min').textContent = '−' + bound.toFixed(2);
  $('max').textContent = '+' + bound.toFixed(2);
  els.traits.replaceChildren();
  $('data').replaceChildren();
  for (const row of rows) {
    const label = s => s.gap === 0 ? 'tie' : (s.gap > 0 ? 'high' : 'low') + ' composite closer';
    const description = row.scores.map((s,i) => labels[i] + ' ' + signed(s.gap) + ', ' + label(s)).join('. ');
    const item = document.createElement('div');
    item.className = 'row trait';
    item.innerHTML = `
      <strong>${row.name}</strong>
      <figure><img src="${row.low}" alt="Low ${row.name.toLowerCase()} composite"><figcaption>Low</figcaption></figure>
      <div class="plot" role="img" aria-label="${description}">
        ${row.scores.map((s,i) => `<div class="bar ${marker(i)}" style="left:${50 + Math.min(0,s.gap)*50/bound}%;width:${Math.abs(s.gap)*50/bound}%"><i class="marker ${marker(i)}" style="left:${s.gap < 0 ? 0 : 100}%"></i></div>`).join('')}
      </div>
      <figure><img src="${row.high}" alt="High ${row.name.toLowerCase()} composite"><figcaption>High</figcaption></figure>
      <div class="values" aria-hidden="true">${row.scores.map((s,i) => value(signed(s.gap), i)).join('')}</div>`;
    els.traits.append(item);
    row.scores.forEach((s,i) => {
      const tr = $('data').insertRow();
      if (!i) tr.innerHTML = `<th scope="rowgroup" rowspan="${row.scores.length}">${row.name.replace('Conscientiousness', 'Conscien&shy;tious&shy;ness')}</th>`;
      for (const v of [labels[i], fmt(s.lo), fmt(s.hi), signed(s.gap)]) tr.insertCell().textContent = v;
    });
  }
  if (sets.length === 1) {
    const closest = rows.reduce((a,b) => Math.abs(a.scores[0].gap) <= Math.abs(b.scores[0].gap) ? a : b);
    const gap = Math.abs(closest.scores[0].gap);
    const side = closest.scores[0].gap < 0 ? 'low' : 'high';
    $('finding').textContent = gap === 0 ? closest.name + ' is a tie.'
      : 'For ' + closest.name.toLowerCase() + ', the ' + side + ' composite is closer by ' +
        (gap < .0005 ? 'less than 0.001' : fmt(gap)) + '. That’s the smallest gap of the five.';
    return;
  }
  const biggest = rows.reduce((a,b) => a.change >= b.change ? a : b);
  const flips = rows.filter(r => r.scores[0].gap * r.scores[1].gap < 0);
  const ties = rows.some(r => r.scores.some(s => s.gap === 0));
  $('finding').textContent = (flips.length
    ? 'The closer face switches sides for ' + flips.map(r => r.name.toLowerCase()).join(', ') + '. '
    : ties ? 'At least one comparison is tied. ' : 'The closer face stays the same for all five pairs. ') +
    (biggest.change ? biggest.name + ' shows the largest shift, from ' + signed(biggest.scores[0].gap) +
    ' to ' + signed(biggest.scores[1].gap) + '.' : 'Both crops give identical gaps.');
}

photoMode(true);
