// sketch.js  (FULL UPDATED)
// Requirements implemented:
// 1) Contact-point (emoji) size bigger
// 2) ~50% fewer contact points by increasing CONTACT_THRESHOLD + tighter cap
// 3) Contact points drawn as random emoji from assets/1_1.png ... assets/1_36.png
// 4) Replace click-to-capture with top-right circular white button; capture includes
//    camera video + skeleton guide lines + emoji particles (EXCLUDING the button)

let video;
let poseNet;
let poses = [];
let particles = [];
let contactPoints = [];
let contactArea = 0;
let trackedPoses = new Map();
let nextPoseId = 0;

// --- TUNING (changed for your mission) ---
let CONTACT_THRESHOLD = 60;       // lower threshold (smaller distance) to reduce contact detections slightly
const MIN_POSE_SCORE = 0.05;
const MIN_PART_SCORE = 0.02;
const BODY_SAMPLE_STEPS = 12;
const TORSO_STEPS = 10;
const CONTACT_SPATIAL_CELL = 40;
const CONTACT_MERGE_DISTANCE = 18; // larger merge distance to reduce density
const MAX_CONTACT_POINTS = 120;   // lower cap to limit visible contact points
// how often to recalc contact area: update only once every N frames
const CONTACT_CALC_SKIP = 5; // 1 = every frame, 5 = every 5th frame (~70% slower)
// When sampling body lines, also sample points offset to both sides
const CONTACT_OFFSET_WIDTH = 28; // pixels across the skeleton to sample (total width)
const SMOOTHING_FACTOR = 0.15;
const MATCH_DISTANCE = 150;
const PARTICLE_LIMIT = 2000; // lower global particle cap for better perf
const PARTICLE_MIN_SIZE = 2.0;
const PARTICLE_MAX_SIZE = 4.0;
const PARTICLE_JITTER = 0.45;

// (1)(3) emoji sizing
const EMOJI_COUNT = 36;
const EMOJI_BASE_SIZE = 22;       // (1) bigger base size (in source-space px before viewTransform.scale)
const EMOJI_SIZE_MULT = 1.25;     // extra multiplier for visibility
const EMOJI_ALPHA_WITH_LIFE = true;

// Keep (if you still want red particles later; not used for contact draw now)
const PARTICLE_COLORS = [[255, 0, 0]];

const SKELETON_CONNECTIONS = [
  ['nose', 'leftEye'], ['nose', 'rightEye'],
  ['leftEye', 'leftEar'], ['rightEye', 'rightEar'],
  ['leftShoulder', 'rightShoulder'],
  ['leftShoulder', 'leftElbow'], ['leftElbow', 'leftWrist'],
  ['rightShoulder', 'rightElbow'], ['rightElbow', 'rightWrist'],
  ['leftShoulder', 'leftHip'], ['rightShoulder', 'rightHip'],
  ['leftHip', 'rightHip'],
  ['leftHip', 'leftKnee'], ['leftKnee', 'leftAnkle'],
  ['rightHip', 'rightKnee'], ['rightKnee', 'rightAnkle']
];

const viewTransform = {
  scale: 1,
  offsetX: 0,
  offsetY: 0,
  drawWidth: 0,
  drawHeight: 0,
  sourceWidth: 640,
  sourceHeight: 480
};

// Directory handle for File System Access API (user-chosen)
let capturedDirHandle = null;

// ---- debug toggles ----
let DEBUG_SHOW_VIDEO_ELEMENT = false; // press 'V' to toggle

// Saved indicator
let savedIndicatorAt = 0;
const SAVED_INDICATOR_DURATION = 2000; // ms
// Button click animation
let buttonAnimAt = 0;
const BUTTON_ANIM_DURATION = 500; // ms

// ---- Emoji assets ----
let emojiImgs = []; // index 0..35 => 1_1..1_36
// UI font
let uiFont = null;

// ---- Capture button ----
const CAP_BTN = {
  r: 18,       // radius
  pad: 18,     // distance from top-right corner
  hover: false
};

function preload() {
  // (3) Load assets/1_1.png ... assets/1_36.png
  for (let i = 1; i <= EMOJI_COUNT; i++) {
    emojiImgs.push(loadImage(`assets/1_${i}.png`));
  }
  // load UI font from fonts folder (supports spaces in filename)
  try {
    uiFont = loadFont('fonts/Comic Sans MS Bold.ttf');
  } catch (e) {
    console.warn('Failed to load UI font', e);
  }
}

function setup() {
  const cnv = createCanvas(windowWidth, windowHeight);
  // Ensure canvas fills the viewport without page margins
  try {
    document.body.style.margin = '0';
    cnv.elt.style.position = 'fixed';
    cnv.elt.style.left = '0px';
    cnv.elt.style.top = '0px';
    cnv.elt.style.zIndex = '0';
  } catch (e) {}

  // Use explicit constraints for better compatibility
  video = createCapture(
    { video: { width: 640, height: 480, facingMode: "user" }, audio: false },
    () => {
      console.log("capture ready");
      if (video?.elt?.videoWidth) {
        viewTransform.sourceWidth = video.elt.videoWidth;
        viewTransform.sourceHeight = video.elt.videoHeight;
      }
      // Force autoplay in some browsers
      try {
        video.elt.setAttribute('autoplay', '');
        video.elt.setAttribute('muted', '');
        video.elt.setAttribute('playsinline', '');
        video.elt.muted = true;
        video.elt.play().catch(() => {});
      } catch (e) {}
    }
  );

  video.size(640, 480);
  video.hide();

  // Optional debug: show raw video element
  if (DEBUG_SHOW_VIDEO_ELEMENT) {
    video.show();
    video.position(20, 90);
    video.size(320, 240);
  }

  // PoseNet init (requires ml5 0.12.2 in index.html)
  poseNet = ml5.poseNet(
    video,
    {
      detectionType: 'multiple',
      flipHorizontal: false,
      maxPoseDetections: 2,
      scoreThreshold: MIN_PART_SCORE,
      minConfidence: MIN_PART_SCORE,
      nmsRadius: 15
    },
    modelReady
  );
  poseNet.on('pose', gotPoses);

  // set UI font if loaded
  if (uiFont) textFont(uiFont);
}

function modelReady() {
  console.log('PoseNet model loaded');
}

function windowResized() {
  resizeCanvas(windowWidth, windowHeight);
}

function keyPressed() {
  if (key === 'v' || key === 'V') {
    DEBUG_SHOW_VIDEO_ELEMENT = !DEBUG_SHOW_VIDEO_ELEMENT;
    if (DEBUG_SHOW_VIDEO_ELEMENT) {
      video.show();
      video.position(20, 90);
      video.size(320, 240);
    } else {
      video.hide();
    }
  }
  // overlay alpha removed
}

function mouseMoved() {
  CAP_BTN.hover = isOverCaptureButton(mouseX, mouseY);
}

function mousePressed() {
  // (4) Capture only when clicking the top-right white button
  if (isOverCaptureButton(mouseX, mouseY)) {
    buttonAnimAt = millis();
    exportSnapshotWithVideoGuidesAndEmojis();
  }
}

function isOverCaptureButton(mx, my) {
  const bw = max(80, CAP_BTN.r * 6) * 1.4;
  const bh = max(36, CAP_BTN.r * 2.5) * 1.1;
  const cx = width - CAP_BTN.pad - bw / 2;
  const cy = CAP_BTN.pad + bh / 2;
  // visual background offset: push the pill down a little while keeping text baseline at `cy`
  const bgOffset = bh * 0.08; // tweakable small downward shift
  const bgCy = cy + bgOffset;
  const r = bh / 2; // corner radius (semi-circles)
  // check inside central rect area
  const left = cx - bw / 2 + r;
  const right = cx + bw / 2 - r;
  if (mx >= left && mx <= right && my >= bgCy - r && my <= bgCy + r) return true;
  // check left semicircle
  const lx = left;
  const ly = bgCy;
  const dxL = mx - lx;
  const dyL = my - ly;
  if (dxL * dxL + dyL * dyL <= r * r) return true;
  // check right semicircle
  const rx = right;
  const ry = bgCy;
  const dxR = mx - rx;
  const dyR = my - ry;
  if (dxR * dxR + dyR * dyR <= r * r) return true;
  return false;
}

async function exportSnapshotWithVideoGuidesAndEmojis() {
  // Render to offscreen graphics WITHOUT drawing the UI button
  const pg = createGraphics(width, height);
  pg.pixelDensity(1); // predictable exports
  pg.clear();

  // 1) Background
  pg.background(0);

  // 2) Video (mirrored like main)
  if (video?.elt?.videoWidth) {
    updateViewTransform();
    pg.push();
    pg.translate(viewTransform.offsetX + viewTransform.drawWidth, viewTransform.offsetY);
    pg.scale(-viewTransform.scale, viewTransform.scale);
    pg.image(video, 0, 0, viewTransform.sourceWidth, viewTransform.sourceHeight);
    pg.pop();
  }

  // (removed atmosphere overlay — export will not darken video)

  // 4) Skeleton guide lines + keypoints (same as drawPoses but using pg)
  drawPosesToGraphics(pg);
  // draw face circles into export graphics as well
  drawFaceCirclesToGraphics(pg);
  // 5) Contact points (draw simple dots instead of emoji particles)
  drawContactPointsToGraphics(pg);

  // Save
  const timestamp =
    year() + nf(month(), 2) + nf(day(), 2) + '_' +
    nf(hour(), 2) + nf(minute(), 2) + nf(second(), 2);

  const filename = 'contact_snapshot_' + timestamp + '.png';

  // Convert the offscreen canvas to a dataURL and first try sending to a
  // local server endpoint (/save). If that fails, attempt File System Access
  // API (directory picker). Finally fallback to browser download.
  const dataURL = pg.canvas.toDataURL('image/png');
  try {
    // Try POSTing to local save server (explicit localhost URL so it works
    // even if the page is opened via different base path). Ensure your
    // server.js is running (node server.js) so this succeeds and writes into
    // the project's captured/ folder.
    const resp = await fetch('http://localhost:3000/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename, dataURL })
    });
    if (resp.ok) {
      console.log('Saved', filename, 'via local server');
      showSavedIndicator();
    } else {
      throw new Error('server responded ' + resp.status);
    }
  } catch (e) {
    console.warn('Server save failed, falling back to FS API/download', e);
    try {
      const blob = await (await fetch(dataURL)).blob();
      await saveBlobToCapturedDirectory(blob, filename);
      showSavedIndicator();
    } catch (e2) {
      console.error('Failed to save snapshot via FS API, falling back to download', e2);
      save(pg, filename);
      showSavedIndicator();
    }
  }

  pg.remove();
}

// Save a blob into a user-selected directory (File System Access API) or
// fallback to triggering a browser download. The first time this runs the
// browser will prompt the user to pick a folder — choose your local `captured`
// directory to have files written there.
async function saveBlobToCapturedDirectory(blob, filename) {
  if (window.showDirectoryPicker) {
    try {
      if (!capturedDirHandle) {
        capturedDirHandle = await window.showDirectoryPicker();
      }
      const fileHandle = await capturedDirHandle.getFileHandle(filename, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(blob);
      await writable.close();
      console.log('Saved', filename, 'to chosen directory');
      return;
    } catch (err) {
      console.warn('Directory save failed or was cancelled', err);
      // fall through to download fallback
    }
  }

  // Fallback: create temporary link to force download
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function drawPosesToGraphics(pg) {
  if (poses.length < 1) return;

  // Draw offset skeleton areas as thick white lines (no thin bones/keypoints)
  const thickness = max(2, CONTACT_OFFSET_WIDTH * viewTransform.scale);
  const eraseInner = max(1, Math.floor(thickness * 0.6));
  pg.noFill();
  pg.strokeCap(ROUND);

  // draw filled green strokes first
  pg.stroke('#17cc00');
  pg.strokeWeight(thickness);
  for (let i = 0; i < poses.length; i++) {
    const skeleton = poses[i].skeleton || [];
    for (let j = 0; j < skeleton.length; j++) {
      const partA = skeleton[j][0];
      const partB = skeleton[j][1];
      // skip face keypoint connections (eyes/nose/ears)
      if (partA.part && partB.part && isFaceConnection(partA.part, partB.part)) continue;
      if ((partA.score || 0) < MIN_PART_SCORE || (partB.score || 0) < MIN_PART_SCORE) continue;
      const a = projectPoint(partA.position);
      const b = projectPoint(partB.position);
      pg.line(a.x, a.y, b.x, b.y);
    }
  }

  // Erase inner area of those strokes to create a ring (transparent interior)
  try {
    const ctx = pg.drawingContext;
    ctx.save();
    ctx.globalCompositeOperation = 'destination-out';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = eraseInner;
    ctx.strokeStyle = 'rgba(0,0,0,1)';
    for (let i = 0; i < poses.length; i++) {
      const skeleton = poses[i].skeleton || [];
      for (let j = 0; j < skeleton.length; j++) {
        const partA = skeleton[j][0];
        const partB = skeleton[j][1];
        // skip face connections when erasing inner area
        if (partA.part && partB.part && isFaceConnection(partA.part, partB.part)) continue;
        if ((partA.score || 0) < MIN_PART_SCORE || (partB.score || 0) < MIN_PART_SCORE) continue;
        const a = projectPoint(partA.position);
        const b = projectPoint(partB.position);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
    ctx.restore();
  } catch (e) {
    // if drawingContext not available, skip erase step
  }

  // Ensure offscreen graphics shows video inside erased rings
  try {
    const ctx2 = pg.drawingContext;
    ctx2.save();
    ctx2.globalCompositeOperation = 'destination-over';
    // draw video into pg behind rings (mirror same transform used elsewhere)
    pg.push();
    pg.translate(viewTransform.offsetX + viewTransform.drawWidth, viewTransform.offsetY);
    pg.scale(-viewTransform.scale, viewTransform.scale);
    pg.image(video, 0, 0, viewTransform.sourceWidth, viewTransform.sourceHeight);
    pg.pop();
    ctx2.restore();
  } catch (e) {
    // ignore
  }
}

function drawParticlesToGraphics(pg) {
  if (!particles.length) return;
  pg.push();
  pg.imageMode(CENTER);

  for (let i = 0; i < particles.length; i++) {
    const p = particles[i];
    const lifeRatio = max(p.life / p.maxLife, 0);
    const projected = projectPoint(p);
    const size = p.size * lifeRatio;

    if (size <= 0.05) continue;

    // emoji draw
    const img = p.emoji || random(emojiImgs);
    const drawSize = size * viewTransform.scale;
    if (EMOJI_ALPHA_WITH_LIFE) {
      const alpha = constrain(lifeRatio * 255, 0, 255);
      pg.tint(255, alpha);
    } else {
      pg.noTint();
    }
    pg.image(img, projected.x, projected.y, drawSize, drawSize);
  }

  pg.noTint();
  pg.pop();
}

// Draw contact points as simple dots on the main canvas
function drawContactPoints() {
  if (!contactPoints.length) return;
  push();
  imageMode(CENTER);
  noStroke();
  for (let i = 0; i < contactPoints.length; i++) {
    const pt = contactPoints[i];
    const projected = projectPoint(pt);
    const size = max(20, 36 * viewTransform.scale * (pt.weight || 1));
    const idx = (typeof pt.emojiIdx === 'number') ? pt.emojiIdx : floor(random(EMOJI_COUNT));
    const img = emojiImgs[idx] || emojiImgs[0];
    image(img, projected.x, projected.y, size, size);
  }
  pop();
}

// Draw contact points into an offscreen graphics object for exporting
function drawContactPointsToGraphics(pg) {
  if (!contactPoints.length) return;
  pg.push();
  pg.imageMode(CENTER);
  pg.noStroke();
  for (let i = 0; i < contactPoints.length; i++) {
    const pt = contactPoints[i];
    const projected = projectPoint(pt);
    const size = max(20, 36 * viewTransform.scale * (pt.weight || 1));
    const idx = (typeof pt.emojiIdx === 'number') ? pt.emojiIdx : floor(random(EMOJI_COUNT));
    const img = emojiImgs[idx] || emojiImgs[0];
    pg.image(img, projected.x, projected.y, size, size);
  }
  pg.pop();
}

// Draw a single circle over each detected face (main canvas)
function drawFaceCircles() {
  if (!poses.length) return;
  push();
  noFill();
  stroke('#17cc00');
  const thickness = max(2, CONTACT_OFFSET_WIDTH * viewTransform.scale);
  const eraseInner = max(1, Math.floor(thickness * 0.6));
  const visibleBorder = max(1, thickness - eraseInner);
  // make face stroke slightly thinner than body visible border
  strokeWeight(max(1, Math.floor(visibleBorder * 0.6)));
  for (let i = 0; i < poses.length; i++) {
    const p = poses[i].pose;
    const face = estimateFaceCircle(p);
    if (!face) continue;
    const c = projectPoint(face.center);
    const r = face.radius * 1.2 * viewTransform.scale;
    ellipse(c.x, c.y, r * 2, r * 2);
  }
  pop();
}

// Draw face circles into offscreen graphics (for export)
function drawFaceCirclesToGraphics(pg) {
  if (!poses.length) return;
  pg.push();
  pg.noFill();
  pg.stroke('#17cc00');
  const thickness = max(2, CONTACT_OFFSET_WIDTH * viewTransform.scale);
  const eraseInner2 = max(1, Math.floor(thickness * 0.6));
  const visibleBorder2 = max(1, thickness - eraseInner2);
  // make face stroke slightly thinner than body visible border in export
  pg.strokeWeight(max(1, Math.floor(visibleBorder2 * 0.6)));
  for (let i = 0; i < poses.length; i++) {
    const p = poses[i].pose;
    const face = estimateFaceCircle(p);
    if (!face) continue;
    const c = projectPoint(face.center);
    const r = face.radius * 1.2 * viewTransform.scale;
    pg.ellipse(c.x, c.y, r * 2, r * 2);
  }
  pg.pop();
}

// Estimate a face circle (center + radius) from available keypoints
function estimateFaceCircle(pose) {
  if (!pose || !pose.keypoints) return null;
  const nose = getKeypoint(pose, 'nose');
  const leftEye = getKeypoint(pose, 'leftEye');
  const rightEye = getKeypoint(pose, 'rightEye');
  const leftEar = getKeypoint(pose, 'leftEar');
  const rightEar = getKeypoint(pose, 'rightEar');

  // prefer nose as center
  let center = null;
  if (nose && nose.score > MIN_PART_SCORE) center = { x: nose.position.x, y: nose.position.y };
  else if (leftEye && rightEye && leftEye.score > MIN_PART_SCORE && rightEye.score > MIN_PART_SCORE) {
    center = { x: (leftEye.position.x + rightEye.position.x) / 2, y: (leftEye.position.y + rightEye.position.y) / 2 };
  } else return null;

  // radius from eye-nose distance or ear-ear distance
  let radius = 40; // fallback
  if (leftEye && rightEye && leftEye.score > MIN_PART_SCORE && rightEye.score > MIN_PART_SCORE) {
    const d = dist(leftEye.position.x, leftEye.position.y, rightEye.position.x, rightEye.position.y);
    radius = max(16, d * 0.9);
  } else if (leftEar && rightEar && leftEar.score > MIN_PART_SCORE && rightEar.score > MIN_PART_SCORE) {
    const d = dist(leftEar.position.x, leftEar.position.y, rightEar.position.x, rightEar.position.y);
    radius = max(20, d * 0.6);
  } else if (nose) {
    radius = 36;
  }

  return { center, radius };
}

function gotPoses(results) {
  poses = smoothAndFormatPoses(results);
  calculateContactArea();
}

function smoothAndFormatPoses(detections) {
  const formatted = [];
  const usedIds = new Set();

  const sortedDetections = detections
    .slice()
    .sort((a, b) => (b.pose?.score || 0) - (a.pose?.score || 0));

  for (let i = 0; i < sortedDetections.length; i++) {
    const rawPose = sortedDetections[i].pose;
    if (!rawPose || !rawPose.keypoints) continue;
    if ((rawPose.score || 0) < MIN_POSE_SCORE) continue;

    // De-dup by center distance
    const rawCenter = getKeypointCenter(rawPose.keypoints);
    let isDuplicate = false;
    for (let j = 0; j < formatted.length; j++) {
      const existing = formatted[j].pose;
      const existingCenter = getKeypointCenter(existing.keypoints);
      if (dist(rawCenter.x, rawCenter.y, existingCenter.x, existingCenter.y) < 50) {
        isDuplicate = true;
        break;
      }
    }
    if (isDuplicate) continue;

    const id = matchTrackedCenter(rawPose, usedIds);
    const previous = trackedPoses.get(id);

    const smoothedPose = applySmoothingToPose(rawPose, previous);
    const skeleton = buildSkeletonFromPose(smoothedPose);
    const keypointMap = mapKeypoints(smoothedPose.keypoints);
    const center = getKeypointCenter(smoothedPose.keypoints);

    trackedPoses.set(id, { keypoints: keypointMap, center, lastSeen: frameCount });
    usedIds.add(id);

    smoothedPose.skeleton = skeleton;
    formatted.push({ pose: smoothedPose, skeleton, id });

    if (formatted.length >= 2) break;
  }

  for (const [id, track] of trackedPoses.entries()) {
    if (track.lastSeen < frameCount - 30) trackedPoses.delete(id);
  }

  return formatted;
}

function matchTrackedCenter(rawPose, usedIds) {
  const center = getKeypointCenter(rawPose.keypoints);
  let matchId = null;
  let bestDist = MATCH_DISTANCE;

  for (const [id, track] of trackedPoses.entries()) {
    if (usedIds.has(id)) continue;
    if (!track.center) continue;
    const d = dist(center.x, center.y, track.center.x, track.center.y);
    if (d < bestDist) {
      bestDist = d;
      matchId = id;
    }
  }
  if (matchId === null) matchId = nextPoseId++;
  return matchId;
}

function applySmoothingToPose(rawPose, previous) {
  const smoothedKeypoints = rawPose.keypoints.map(kp => {
    const prev = previous?.keypoints?.[kp.part];
    const smoothedPosition = prev
      ? { x: lerp(prev.x, kp.position.x, SMOOTHING_FACTOR), y: lerp(prev.y, kp.position.y, SMOOTHING_FACTOR) }
      : { x: kp.position.x, y: kp.position.y };
    return { ...kp, position: smoothedPosition };
  });
  return { ...rawPose, keypoints: smoothedKeypoints };
}

function mapKeypoints(keypoints) {
  const map = {};
  for (let i = 0; i < keypoints.length; i++) {
    const kp = keypoints[i];
    map[kp.part] = { x: kp.position.x, y: kp.position.y, score: kp.score };
  }
  return map;
}

function getKeypointCenter(keypoints) {
  let sumX = 0, sumY = 0, count = 0;
  for (let i = 0; i < keypoints.length; i++) {
    const kp = keypoints[i];
    if (kp.score > MIN_PART_SCORE) {
      sumX += kp.position.x;
      sumY += kp.position.y;
      count++;
    }
  }
  if (count === 0) return { x: 0, y: 0 };
  return { x: sumX / count, y: sumY / count };
}

function buildSkeletonFromPose(pose) {
  const keypointMap = mapKeypoints(pose.keypoints);
  const skeleton = [];
  for (let i = 0; i < SKELETON_CONNECTIONS.length; i++) {
    const [partA, partB] = SKELETON_CONNECTIONS[i];
    const a = keypointMap[partA];
    const b = keypointMap[partB];
    if (!a || !b) continue;
    if (a.score > MIN_PART_SCORE && b.score > MIN_PART_SCORE) {
      // include part name so drawing code can selectively skip face connections
      skeleton.push([
        { score: a.score, position: { x: a.x, y: a.y }, part: partA },
        { score: b.score, position: { x: b.x, y: b.y }, part: partB }
      ]);
    }
  }
  return skeleton;
}

// Helper: return true if the connection is a face-only connection we want to hide
function isFaceConnection(partAName, partBName) {
  const facePairs = new Set([
    'nose-leftEye','leftEye-nose','nose-rightEye','rightEye-nose',
    'leftEye-leftEar','leftEar-leftEye','rightEye-rightEar','rightEar-rightEye'
  ]);
  return facePairs.has(partAName + '-' + partBName);
}

function shuffleInPlace(array) {
  for (let i = array.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [array[i], array[j]] = [array[j], array[i]];
  }
}

function isDistinctContact(points, candidate, minDistance) {
  const lookback = Math.min(points.length, 50);
  for (let i = points.length - 1; i >= points.length - lookback; i--) {
    const existing = points[i];
    const d = Math.abs(candidate.x - existing.x) + Math.abs(candidate.y - existing.y);
    if (d < minDistance) return false;
  }
  return true;
}

function draw() {
  background(0);

  // Quick debug overlay text
  fill(0, 255, 0);
  noStroke();
  textSize(14);
  const vw = video?.elt?.videoWidth || 0;
  const vh = video?.elt?.videoHeight || 0;
  // move running status down below the top UI
  const runTextY = CAP_BTN.pad + 40;
  text(`RUNNING ${frameCount}  vw=${vw} vh=${vh}`, 16, runTextY);

  if (!video || !(video.elt && video.elt.videoWidth)) {
    fill(255);
    textSize(18);
    text("Waiting for camera stream... (allow camera permission)", 16, 50);
    drawCaptureButton(); // still show UI
    return;
  }

  updateViewTransform();
  drawVideo();
  drawPoses();
  // draw a single circle over the face region for each detected pose
  drawFaceCircles();
  // draw simplified contact points instead of particle system
  drawContactPoints();
  drawContactInfo();

  // Saved indicator (transient)
    drawSavedIndicator();

  function drawSavedIndicator() {
    if (!savedIndicatorAt) return;
    const elapsed = millis() - savedIndicatorAt;
    if (elapsed > SAVED_INDICATOR_DURATION) return;

    push();
    const w = 160;
    const h = 48;
    const x = width / 2 - w / 2;
    const y = 20;
    noStroke();
    fill(0, 200);
    rect(x, y, w, h, 8);
    fill(0, 200, 0);
    textAlign(CENTER, CENTER);
    textSize(18);
    fill(255);
    text('Saved', width / 2, y + h / 2);
    pop();
  }

  function showSavedIndicator() {
    savedIndicatorAt = millis();
  }

  // (4) draw UI capture button LAST so it stays on top, but will be excluded from export
  drawCaptureButton();
}

function drawCaptureButton() {
  // compute button size
  const bw = max(80, CAP_BTN.r * 6) * 1.4;
  const bh = max(36, CAP_BTN.r * 2.5) * 1.1;
  // position so button right edge stays inside canvas
  const cx = width - CAP_BTN.pad - bw / 2;
  const cy = CAP_BTN.pad + bh / 2;

  // visual background offset: push the pill down a little while keeping text baseline at `cy`
  const bgOffset = bh * 0.08; // tweakable small downward shift
  const bgCy = cy + bgOffset;

  // animation state
  const now = millis();
  const animElapsed = buttonAnimAt ? now - buttonAnimAt : 9999;
  const animing = animElapsed < BUTTON_ANIM_DURATION;

  noStroke();
  if (animing) {
    fill('#ffff00');
  } else {
    fill('#ff0000');
  }
  // draw fully-rounded rectangle (pill) with corner radius = half height
  const cornerR = bh / 2;
  rectMode(CENTER);
  rect(cx, bgCy, bw, bh, cornerR);

  // animation ring (expanding, fading) drawn as rounded rect outline
  if (animing) {
    const t = constrain(animElapsed / BUTTON_ANIM_DURATION, 0, 1);
    const ease = 1 - (1 - t) * (1 - t);
    const ringW = lerp(bw * 0.7, bw * 2.0, ease);
    const ringH = lerp(bh * 0.7, bh * 2.0, ease);
    const alpha = Math.floor(200 * (1 - t));
    stroke(255, 255, 0, alpha);
    strokeWeight(4 * (1 - t) + 1);
    noFill();
    rect(cx, bgCy, ringW, ringH, ringH / 2);
    noStroke();
  }

  // label (CAPS). hover: black text
  textAlign(CENTER, CENTER);
  const ts = Math.max(14, Math.floor(bh * 0.45));
  textSize(ts);
  if (uiFont) textFont(uiFont);
  fill(CAP_BTN.hover ? 0 : 255);
  // try to correct for font ascent/descent so text appears visually centered
  try {
    const ctx = drawingContext;
    // ensure canvas font matches p5 text settings
    // measureText gives actualBoundingBoxAscent/Descent in modern browsers
    const metrics = ctx.measureText('CAPTURE!');
    const ascent = metrics.actualBoundingBoxAscent || ts * 0.7;
    const descent = metrics.actualBoundingBoxDescent || ts * 0.3;
    const yAdjust = (descent - ascent) / 2;
    // draw text at original cy baseline (visually centered), keeping background at bgCy
    text('CAPTURE!', cx, cy + yAdjust);
  } catch (e) {
    text('CAPTURE!', cx, cy);
  }
}

function drawContactInfo() {
  push();
  fill(255);
  noStroke();
  textSize(24);
  // compute capture button center y (matches drawCaptureButton)
  const bw = max(80, CAP_BTN.r * 6) * 1.4;
  const bh = max(36, CAP_BTN.r * 2.5) * 1.1;
  const cy = CAP_BTN.pad + bh / 2;
  textAlign(LEFT, CENTER);
  text(`Contact Value: ${Math.round(contactArea)}`, 20, cy);
  pop();
}

function updateViewTransform() {
  const sourceWidth = video.elt.videoWidth || viewTransform.sourceWidth;
  const sourceHeight = video.elt.videoHeight || viewTransform.sourceHeight;
  viewTransform.sourceWidth = sourceWidth;
  viewTransform.sourceHeight = sourceHeight;
  // Use cover behavior so the video fills the entire canvas (may crop)
  const scale = max(width / sourceWidth, height / sourceHeight);
  viewTransform.scale = scale;
  viewTransform.drawWidth = sourceWidth * scale;
  viewTransform.drawHeight = sourceHeight * scale;
  viewTransform.offsetX = (width - viewTransform.drawWidth) / 2;
  viewTransform.offsetY = (height - viewTransform.drawHeight) / 2;
}

function drawVideo() {
  push();
  translate(viewTransform.offsetX + viewTransform.drawWidth, viewTransform.offsetY);
  scale(-viewTransform.scale, viewTransform.scale);
  image(video, 0, 0, viewTransform.sourceWidth, viewTransform.sourceHeight);
  pop();
}

function drawAtmosphere() {
  // overlay removed
  return;
}

function drawPoses() {
  if (poses.length < 1) return;

  // Draw offset skeleton areas as thick white lines (hide thin bones/keypoints)
  // Draw green outline rings: draw thick green, then erase inner area to leave
  // a thin border (interior remains transparent showing the video).
  const thickness = max(2, CONTACT_OFFSET_WIDTH * viewTransform.scale);
  const eraseInner = max(1, Math.floor(thickness * 0.6));
  noFill();
  strokeCap(ROUND);

  // draw filled green strokes first
  stroke('#17cc00');
  strokeWeight(thickness);
  for (let i = 0; i < poses.length; i++) {
    const skeleton = poses[i].skeleton || [];
    for (let j = 0; j < skeleton.length; j++) {
      const partA = skeleton[j][0];
      const partB = skeleton[j][1];
      // skip face keypoint connections (eyes/nose/ears)
      if (partA.part && partB.part && isFaceConnection(partA.part, partB.part)) continue;
      if ((partA.score || 0) < MIN_PART_SCORE || (partB.score || 0) < MIN_PART_SCORE) continue;
      const a = projectPoint(partA.position);
      const b = projectPoint(partB.position);
      line(a.x, a.y, b.x, b.y);
    }
  }

  // Erase inner area of those strokes to create a ring (transparent interior)
  try {
    const ctx = drawingContext;
    ctx.save();
    ctx.globalCompositeOperation = 'destination-out';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = eraseInner;
    ctx.strokeStyle = 'rgba(0,0,0,1)';
    for (let i = 0; i < poses.length; i++) {
      const skeleton = poses[i].skeleton || [];
      for (let j = 0; j < skeleton.length; j++) {
        const partA = skeleton[j][0];
        const partB = skeleton[j][1];
        // skip face connections when erasing inner area
        if (partA.part && partB.part && isFaceConnection(partA.part, partB.part)) continue;
        if ((partA.score || 0) < MIN_PART_SCORE || (partB.score || 0) < MIN_PART_SCORE) continue;
        const a = projectPoint(partA.position);
        const b = projectPoint(partB.position);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
    ctx.restore();
  } catch (e) {
    // if drawingContext not available, skip erase step
  }

  // Ensure video is visible behind erased rings: redraw video under current content
  try {
    const ctx2 = drawingContext;
    ctx2.save();
    ctx2.globalCompositeOperation = 'destination-over';
    // draw the video again behind everything to fill any transparent interior
    drawVideo();
    ctx2.restore();
  } catch (e) {
    // ignore
  }
}

function projectPoint(point) {
  const x = viewTransform.offsetX + (viewTransform.sourceWidth - point.x) * viewTransform.scale;
  const y = viewTransform.offsetY + point.y * viewTransform.scale;
  return { x, y };
}

function calculateContactArea() {
  // Throttle contact calculation frequency using CONTACT_CALC_SKIP
  if ((frameCount % CONTACT_CALC_SKIP) !== 0) {
    // keep previous contactArea/points until next run
    return;
  }

  contactArea = 0;
  contactPoints = [];

  if (poses.length < 2) {
    particles.length = 0;
    return;
  }

  const poseA = poses[0].pose;
  const poseB = poses[1].pose;

  const samplesA = buildBodyField(poseA);
  const samplesB = buildBodyField(poseB);
  if (!samplesA.length || !samplesB.length) {
    particles.length = 0;
    return;
  }

  const hashB = buildSpatialHash(samplesB, CONTACT_SPATIAL_CELL);

  shuffleInPlace(samplesA);

  for (let i = 0; i < samplesA.length; i++) {
    const sa = samplesA[i];
    const neighbors = getNeighborPoints(hashB, sa, CONTACT_SPATIAL_CELL);

    for (let j = 0; j < neighbors.length; j++) {
      const sb = neighbors[j];
      const d = dist(sa.x, sa.y, sb.x, sb.y);

      if (d < CONTACT_THRESHOLD) {
        const mid = {
          x: (sa.x + sb.x) / 2 + random(-2, 2),
          y: (sa.y + sb.y) / 2 + random(-2, 2),
          weight: (sa.weight + sb.weight) / 2,
          // (3) assign a random emoji ONCE per contact point (stable for this frame)
          emojiIdx: floor(random(EMOJI_COUNT))
        };

        if (isDistinctContact(contactPoints, mid, CONTACT_MERGE_DISTANCE)) {
          contactPoints.push(mid);
        }
      }
    }
  }

  if (contactPoints.length > MAX_CONTACT_POINTS) {
    // First trim to cap, then further reduce roughly 50% to lower density
    shuffleInPlace(contactPoints);
    contactPoints.length = Math.min(MAX_CONTACT_POINTS, contactPoints.length);
  }

  // Further reduce total points slightly more to meet requested reduction
  if (contactPoints.length > 2) {
    shuffleInPlace(contactPoints);
    contactPoints.length = Math.floor(contactPoints.length * 0.45);
  }

  contactArea = contactPoints.reduce((sum, pt) => sum + pt.weight, 0);

  // we no longer spawn emoji particles; rendering uses contactPoints directly
  particles.length = 0;
}

function buildBodyField(pose) {
  const samples = [];
  const skeleton = pose.skeleton || [];

  for (let i = 0; i < skeleton.length; i++) {
    const partA = skeleton[i][0];
    const partB = skeleton[i][1];
    if (partA.score < MIN_PART_SCORE || partB.score < MIN_PART_SCORE) continue;

    // vector along segment
    const vx = partB.position.x - partA.position.x;
    const vy = partB.position.y - partA.position.y;
    const segLen = dist(partA.position.x, partA.position.y, partB.position.x, partB.position.y) || 1;
    // unit perpendicular (normal) vector
    const nx = -vy / segLen;
    const ny = vx / segLen;

    for (let step = 0; step <= BODY_SAMPLE_STEPS; step++) {
      const t = constrain((step / BODY_SAMPLE_STEPS) + random(-0.05, 0.05), 0, 1);
      const baseX = lerp(partA.position.x, partB.position.x, t);
      const baseY = lerp(partA.position.y, partB.position.y, t);

      // main center sample
      samples.push({ x: baseX, y: baseY, weight: 1 });

      // add two offset samples (both sides) to detect contact in border area
      const half = CONTACT_OFFSET_WIDTH / 2;
      const jitter = 1.2;
      const ox1 = baseX + nx * half + random(-jitter, jitter);
      const oy1 = baseY + ny * half + random(-jitter, jitter);
      const ox2 = baseX - nx * half + random(-jitter, jitter);
      const oy2 = baseY - ny * half + random(-jitter, jitter);

      samples.push({ x: ox1, y: oy1, weight: 0.9 });
      samples.push({ x: ox2, y: oy2, weight: 0.9 });
    }
  }

  return samples.concat(sampleTorso(pose));
}

function sampleTorso(pose) {
  const leftShoulder = getKeypoint(pose, 'leftShoulder');
  const rightShoulder = getKeypoint(pose, 'rightShoulder');
  const leftHip = getKeypoint(pose, 'leftHip');
  const rightHip = getKeypoint(pose, 'rightHip');

  if (!leftShoulder || !rightShoulder || !leftHip || !rightHip) return [];
  if (
    leftShoulder.score < MIN_PART_SCORE ||
    rightShoulder.score < MIN_PART_SCORE ||
    leftHip.score < MIN_PART_SCORE ||
    rightHip.score < MIN_PART_SCORE
  ) return [];

  const samples = [];
  for (let h = 0; h <= TORSO_STEPS; h++) {
    const t = h / TORSO_STEPS;
    const top = lerpPoint(leftShoulder.position, rightShoulder.position, t);
    const bottom = lerpPoint(leftHip.position, rightHip.position, t);

    for (let v = 0; v <= TORSO_STEPS; v++) {
      const vt = constrain((v / TORSO_STEPS) + random(-0.05, 0.05), 0, 1);
      const sample = lerpPoint(top, bottom, vt);
      // main torso sample
      samples.push({ x: sample.x + random(-2, 2), y: sample.y + random(-2, 2), weight: 1.2 });

      // add offset samples along torso width (estimate shoulder->hip normal)
      const sideVX = rightShoulder.position.x - leftShoulder.position.x;
      const sideVY = rightShoulder.position.y - leftShoulder.position.y;
      const sideLen = dist(0, 0, sideVX, sideVY) || 1;
      const snx = -sideVY / sideLen;
      const sny = sideVX / sideLen;
      const half = CONTACT_OFFSET_WIDTH / 2;
      samples.push({ x: sample.x + snx * half + random(-1, 1), y: sample.y + sny * half + random(-1, 1), weight: 1.0 });
      samples.push({ x: sample.x - snx * half + random(-1, 1), y: sample.y - sny * half + random(-1, 1), weight: 1.0 });
    }
  }
  return samples;
}

function lerpPoint(p1, p2, t) {
  return { x: lerp(p1.x, p2.x, t), y: lerp(p1.y, p2.y, t) };
}

function getKeypoint(pose, partName) {
  return pose.keypoints.find(k => k.part === partName);
}

function buildSpatialHash(points, cellSize) {
  const hash = new Map();
  for (let i = 0; i < points.length; i++) {
    const pt = points[i];
    const key = `${Math.floor(pt.x / cellSize)}-${Math.floor(pt.y / cellSize)}`;
    if (!hash.has(key)) hash.set(key, []);
    hash.get(key).push(pt);
  }
  return hash;
}

function getNeighborPoints(hash, point, cellSize) {
  const neighbors = [];
  const cx = Math.floor(point.x / cellSize);
  const cy = Math.floor(point.y / cellSize);

  for (let dx = -1; dx <= 1; dx++) {
    for (let dy = -1; dy <= 1; dy++) {
      const key = `${cx + dx}-${cy + dy}`;
      if (hash.has(key)) neighbors.push(...hash.get(key));
    }
  }
  return neighbors;
}

function emitContactParticles(points) {
  if (!points.length) return;

  // Reduced density: far fewer particles per contact to improve performance.
  // We still spawn at least 1 particle per contact; rarely 2.
  const density = constrain(points.length / 8, 1, 6);

  for (let i = 0; i < points.length; i++) {
    const pt = points[i];
    let spawns = Math.round(random(density * 0.2, density * 0.5));
    if (spawns < 1) spawns = 1;

    for (let j = 0; j < spawns; j++) {
      if (particles.length >= PARTICLE_LIMIT) {
        particles.splice(0, particles.length - PARTICLE_LIMIT + 1);
      }
      particles.push(createParticle(pt));
    }
  }
}

function createParticle(origin) {
  const maxLife = random(25, 60);
  const spread = 3.5;

  // (3) assign emoji either from origin point's emojiIdx (if present) or random
  const idx = (origin && typeof origin.emojiIdx === 'number')
    ? origin.emojiIdx
    : floor(random(EMOJI_COUNT));

  return {
    x: origin.x + random(-spread, spread),
    y: origin.y + random(-spread, spread),
    vx: random(-0.15, 0.15),
    vy: random(-0.15, 0.15),
    size: random(EMOJI_BASE_SIZE * 0.75, EMOJI_BASE_SIZE * 1.35) * EMOJI_SIZE_MULT, // (1) bigger overall
    life: maxLife,
    maxLife,
    emoji: emojiImgs[idx] || random(emojiImgs)
  };
}

function updateParticles() {
  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    p.x += p.vx + random(-PARTICLE_JITTER, PARTICLE_JITTER);
    p.y += p.vy + random(-PARTICLE_JITTER, PARTICLE_JITTER);
    p.life -= 1;

    const lifeRatio = max(p.life / p.maxLife, 0);
    const projected = projectPoint(p);
    const size = p.size * lifeRatio;

    if (size <= 0.05) {
      particles.splice(i, 1);
      continue;
    }

    noStroke();
    imageMode(CENTER);

    if (EMOJI_ALPHA_WITH_LIFE) {
      const alpha = constrain(lifeRatio * 255, 0, 255);
      tint(255, alpha);
    } else {
      noTint();
    }

    image(p.emoji, projected.x, projected.y, size * viewTransform.scale, size * viewTransform.scale);
    noTint();

    if (p.life <= 0) particles.splice(i, 1);
  }
}