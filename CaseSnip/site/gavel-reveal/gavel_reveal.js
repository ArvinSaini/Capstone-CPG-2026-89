// The gavel that plays when a result arrives. A walnut gavel swings down onto a sound block,
// the screen cracks, and the scene clears to show the results.
//
//   const reveal = createGavelReveal();   // build it early; null if motion is reduced or WebGL is missing
//   reveal.start({ results, onImpact, onDone });
//   reveal.skip();                        // also Escape, or the Skip button
//
// Elements inside `results` with data-reveal="0", "1", ... appear in that order.
// Needs an import map that resolves "three" and "three/addons/" (three.js r160).
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// timeline (s)
const T = {
  cover: 0.45,       // the gavel and the soft veil fade in over the live page
  windStart: 0.15,   // raised gavel lifts a little further back
  windEnd: 0.6,
  swingStart: 0.72,  // short pause at the top, then the strike
  impact: 1.38,
  reboundPeak: 1.5,
  settle: 1.72,
  fadeStart: 2.05,   // scene starts dissolving into the results
  fadeLen: 0.9,
};

// geometry
const ANGLE = { start: -40, top: -54 };     // degrees above the strike position
const WRIST_ROLL = 7;                        // slight twist of the head at the top
const PIVOT_LEN = 4.05;                      // head centre to the gripping hand
const YAW = THREE.MathUtils.degToRad(-25);   // swing plane turned toward the viewer
const BLOCK_TOP = 0.45;
const HEAD_HALF = 0.95;
const HEAD_CENTER = new THREE.Vector3(0, BLOCK_TOP + HEAD_HALF, 0);   // at impact
const PIVOT = new THREE.Vector3(PIVOT_LEN * Math.cos(YAW), HEAD_CENTER.y, -PIVOT_LEN * Math.sin(YAW));
const IMPACT_POINT = new THREE.Vector3(0, BLOCK_TOP, 0);
// The sound block's foot and lip: the block is kept in the centre of the screen.
const BLOCK_POINTS = (() => {
  const pts = [];
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * 1.68, 0, Math.sin(a) * 1.68));
    pts.push(new THREE.Vector3(Math.cos(a) * 1.6, BLOCK_TOP, Math.sin(a) * 1.6));
  }
  return pts;
})();
const CAM = { pos: new THREE.Vector3(1.4, 5.0, 10.6), target: new THREE.Vector3(0.7, 1.7, 0.2), fov: 36 };
// The block stays fixed in the centre; the camera only zooms toward it. Close for the
// strike; while the gavel is raised it is as wide as needed to keep the whole gavel on
// screen (computed per screen size, never wider than needed), with `margin` to spare.
const DOLLY = { strikeZoom: 1.22, margin: 0.95 };

// World-space extremes of the gavel (head corners, knob) at swing angle `deg`.
function gavelExtremes(deg) {
  const m = new THREE.Matrix4().makeTranslation(PIVOT.x, PIVOT.y, PIVOT.z)
    .multiply(new THREE.Matrix4().makeRotationY(YAW))
    .multiply(new THREE.Matrix4().makeRotationZ(THREE.MathUtils.degToRad(deg)));
  const pts = [];
  for (const sy of [-1, 1]) {
    for (const [dx, dz] of [[-0.56, 0], [0.56, 0], [0, -0.56], [0, 0.56]]) {
      pts.push(new THREE.Vector3(-PIVOT_LEN + dx, sy * HEAD_HALF, dz));
    }
  }
  pts.push(new THREE.Vector3(0.5 + 4.34 - PIVOT_LEN, 0, 0));   // the knob
  return pts.map((v) => v.applyMatrix4(m));
}

const WALNUT = { dark: '#24140A' };
// how much the page behind the gavel is softened while it swings (it never goes blank)
const VEIL = { alpha: 0.3, blur: 5 };
const PAPER = '#F8F5EE';

// helpers
const clamp01 = (x) => Math.min(1, Math.max(0, x));
const norm = (t, a, b) => clamp01((t - a) / (b - a));
const lerp = (a, b, u) => a + (b - a) * u;
const easeInCubic = (u) => u * u * u;
const easeOutCubic = (u) => 1 - (1 - u) ** 3;
const easeOutQuad = (u) => 1 - (1 - u) * (1 - u);
const easeInOutQuad = (u) => (u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2);
const easeOutQuint = (u) => 1 - (1 - u) ** 5;   // close to cubic-bezier(0.22, 1, 0.36, 1)

function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Swing angle in degrees: negative is raised, 0 is the head flat on the block.
function swingAngleDeg(t) {
  if (t < T.windStart) return ANGLE.start;
  if (t < T.windEnd) return lerp(ANGLE.start, ANGLE.top, easeOutCubic(norm(t, T.windStart, T.windEnd)));
  if (t < T.swingStart) return ANGLE.top;
  if (t < T.impact) return ANGLE.top * (1 - easeInCubic(norm(t, T.swingStart, T.impact)));
  if (t < T.reboundPeak) return lerp(0, -6, easeOutQuad(norm(t, T.impact, T.reboundPeak)));
  if (t < T.settle) return lerp(-6, -2, easeInOutQuad(norm(t, T.reboundPeak, T.settle)));
  if (t < T.fadeStart) return -2;
  return lerp(-2, -16, easeInOutQuad(norm(t, T.fadeStart, T.fadeStart + 0.8)));
}

function wristRollDeg(t) {
  return t < T.impact ? WRIST_ROLL * (1 - easeInCubic(norm(t, T.windStart, T.impact))) : 0;
}

// textures
function canvasTexture(w, h, draw) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  draw(c.getContext('2d'), w, h);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function ringTexture(rand) {   // end grain on the block's top face
  return canvasTexture(1024, 1024, (g, w, h) => {
    const cx = w / 2, cy = h / 2;
    const base = g.createRadialGradient(cx, cy, 0, cx, cy, w / 2);
    base.addColorStop(0, '#4c2d16');
    base.addColorStop(0.65, '#3b2412');
    base.addColorStop(1, '#2a180b');
    g.fillStyle = base;
    g.fillRect(0, 0, w, h);
    for (let r = 12; r < w / 2; r += 5 + rand() * 9) {
      const wob = 1.5 + rand() * 2.5, ph = rand() * 6.283;
      g.beginPath();
      for (let i = 0; i <= 128; i++) {
        const a = (i / 128) * Math.PI * 2;
        const rr = r + Math.sin(a * 3 + ph) * wob * (r / (w / 2));
        const x = cx + Math.cos(a) * rr, y = cy + Math.sin(a) * rr;
        if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
      }
      g.strokeStyle = `rgba(18,9,3,${0.16 + rand() * 0.3})`;
      g.lineWidth = 0.8 + rand() * 2.2;
      g.stroke();
    }
    g.beginPath();
    g.arc(cx, cy, 12, 0, Math.PI * 2);
    g.fillStyle = 'rgba(20,10,4,0.5)';
    g.fill();
  });
}

function grainTexture(rand, repeatU) {   // long grain, running along the texture's v axis
  const tex = canvasTexture(512, 512, (g, w, h) => {
    g.fillStyle = '#3b2412';
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 150; i++) {
      const x0 = rand() * w, amp = 2 + rand() * 6, freq = 1 + rand() * 3, ph = rand() * 6.283;
      g.beginPath();
      for (let y = 0; y <= h; y += 8) {
        const x = x0 + Math.sin((y / h) * freq * 6.283 + ph) * amp;
        if (y === 0) g.moveTo(x, y); else g.lineTo(x, y);
      }
      g.strokeStyle = rand() < 0.62
        ? `rgba(20,10,4,${0.12 + rand() * 0.25})`
        : `rgba(122,80,42,${0.06 + rand() * 0.12})`;
      g.lineWidth = 0.6 + rand() * 2.4;
      g.stroke();
    }
  });
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatU, 1);
  return tex;
}

function dotTexture() {
  return canvasTexture(64, 64, (g) => {
    const r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    r.addColorStop(0, 'rgba(255,255,255,1)');
    r.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = r;
    g.fillRect(0, 0, 64, 64);
  });
}

// models
const lathe = (profile, segments = 96) =>
  new THREE.LatheGeometry(profile.map(([r, y]) => new THREE.Vector2(r, y)), segments);

// Turned gavel head: flat striking faces, two grooves holding dark bands, a soft belly.
const HEAD_PROFILE = [
  [0, -0.95], [0.4, -0.95], [0.47, -0.93], [0.5, -0.89], [0.5, -0.8], [0.47, -0.76],
  [0.47, -0.7], [0.5, -0.66], [0.52, -0.55], [0.55, -0.25], [0.56, 0], [0.55, 0.25],
  [0.52, 0.55], [0.5, 0.66], [0.47, 0.7], [0.47, 0.76], [0.5, 0.8], [0.5, 0.89],
  [0.47, 0.93], [0.4, 0.95], [0, 0.95],
];
// Handle, from inside the head (y < 0) out to the knob; the hand grips near y = 3.55.
const HANDLE_PROFILE = [
  [0, -0.1], [0.12, -0.1], [0.12, 0], [0.2, 0.06], [0.21, 0.16], [0.15, 0.24],
  [0.125, 0.5], [0.13, 1.4], [0.15, 2.3], [0.18, 3.0], [0.195, 3.45], [0.19, 3.7],
  [0.155, 3.82], [0.215, 3.92], [0.245, 4.05], [0.23, 4.2], [0.15, 4.3], [0, 4.34],
];

function buildScene(renderer) {
  const rand = rng(11);
  const scene = new THREE.Scene();

  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(renderer), 0.04).texture;
  pmrem.dispose();

  scene.add(new THREE.HemisphereLight(0xfff4e2, 0x6b4a2c, 0.55));
  const sun = new THREE.DirectionalLight(0xfff0dc, 2.4);
  sun.position.set(-5, 10, 7);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 1, far: 40 });
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.03;
  scene.add(sun);
  const rim = new THREE.DirectionalLight(0xffe2b8, 0.8);
  rim.position.set(6, 4, -6);
  scene.add(rim);

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(60, 60),
    new THREE.ShadowMaterial({ color: 0x3b2816, opacity: 0.2 }));
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  const wood = (map) => new THREE.MeshPhysicalMaterial({
    map, roughness: 0.48, metalness: 0, clearcoat: 0.65, clearcoatRoughness: 0.28, envMapIntensity: 0.5,
  });
  const mats = {
    head: wood(grainTexture(rand, 3)),
    handle: wood(grainTexture(rand, 2)),
    band: new THREE.MeshPhysicalMaterial({
      color: WALNUT.dark, roughness: 0.32, clearcoat: 0.9, clearcoatRoughness: 0.18, envMapIntensity: 0.5,
    }),
    blockSide: wood(grainTexture(rand, 4)),
    blockTop: wood(ringTexture(rand)),
  };

  // sound block
  const block = new THREE.Group();
  const body = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.68, 0.45, 128, 1),
    [mats.blockSide, mats.blockTop, mats.blockTop]);
  body.position.y = 0.225;
  block.add(body);
  const ring = (radius, tube, y, mat) => {
    const m = new THREE.Mesh(new THREE.TorusGeometry(radius, tube, 12, 160), mat);
    m.rotation.x = Math.PI / 2;
    m.position.y = y;
    block.add(m);
  };
  ring(1.6, 0.03, BLOCK_TOP, mats.blockSide);    // rounded lip
  ring(1.2, 0.012, BLOCK_TOP + 0.002, mats.band); // turned groove on the face
  ring(1.68, 0.025, 0.06, mats.band);             // foot bead
  block.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  scene.add(block);

  // gavel geometry, shared by the gavel and its motion-blur ghosts
  const geo = {
    head: lathe(HEAD_PROFILE),
    handle: lathe(HANDLE_PROFILE, 48),
    band: new THREE.TorusGeometry(0.485, 0.03, 12, 96),
  };
  const makeRig = (m, shadows) => {
    const gavel = new THREE.Group();
    gavel.add(new THREE.Mesh(geo.head, m.head));
    for (const y of [-0.73, 0.73]) {
      const band = new THREE.Mesh(geo.band, m.band);
      band.rotation.x = Math.PI / 2;
      band.position.y = y;
      gavel.add(band);
    }
    const handle = new THREE.Mesh(geo.handle, m.handle);
    handle.rotation.z = -Math.PI / 2;   // handle axis along +x, out of the head's side
    handle.position.x = 0.5;
    gavel.add(handle);
    gavel.traverse((o) => { if (o.isMesh) { o.castShadow = shadows; o.receiveShadow = shadows; } });
    gavel.position.x = -PIVOT_LEN;      // the hand (pivot) sits at the swing group's origin
    const swing = new THREE.Group();
    swing.add(gavel);
    const root = new THREE.Group();
    root.add(swing);
    root.position.copy(PIVOT);
    root.rotation.y = YAW;
    scene.add(root);
    return { root, swing, gavel };
  };
  const rig = makeRig(mats, true);
  const ghostMats = (opacity) => Object.fromEntries(Object.entries(mats).map(([k, m]) => {
    const c = m.clone();
    c.transparent = true;
    c.opacity = opacity;
    c.depthWrite = false;
    return [k, c];
  }));
  const ghosts = [makeRig(ghostMats(0.22), false), makeRig(ghostMats(0.11), false)];

  // shockwave rings running out across the table
  const rings = [
    { delay: 0, dur: 1.0, max: 8, alpha: 0.6 },
    { delay: 0.12, dur: 0.9, max: 6, alpha: 0.4 },
  ].map((r) => {
    const mesh = new THREE.Mesh(new THREE.RingGeometry(0.96, 1.0, 160),
      new THREE.MeshBasicMaterial({ color: 0xc8963e, transparent: true, opacity: 0, depthWrite: false,
                                    side: THREE.DoubleSide }));
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.y = 0.01;
    mesh.visible = false;
    scene.add(mesh);
    return { ...r, mesh };
  });

  // dust thrown up from the contact
  const N = 90;
  const dustParams = Array.from({ length: N }, () => ({
    phi: rand() * Math.PI * 2,
    r0: rand() < 0.5 ? 0.52 : 1.62,
    speed: 1.2 + rand() * 2.6,
    up: 1.2 + rand() * 2.4,
  }));
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 3), 3));
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({
    map: dotTexture(), color: 0xb08f66, size: 0.08, transparent: true, depthWrite: false, opacity: 0,
  }));
  dust.visible = false;
  scene.add(dust);

  return { scene, block, rig, ghosts, rings, dust, dustParams };
}

// cracks
function generateCracks(cx, cy, w, h, rand) {
  const out = [];
  const diag = Math.hypot(w, h);
  const walk = (x, y, ang, maxLen, delay, width, depth) => {
    let d = `M${x.toFixed(1)} ${y.toFixed(1)}`;
    let len = 0;
    while (len < maxLen) {
      const seg = 18 + rand() * 46;
      ang += (rand() - 0.5) * 0.34;
      x += Math.cos(ang) * seg;
      y += Math.sin(ang) * seg;
      len += seg;
      d += ` L${x.toFixed(1)} ${y.toFixed(1)}`;
      if (depth < 2 && len > 50 && rand() < 0.13) {
        walk(x, y, ang + (rand() < 0.5 ? -1 : 1) * (0.45 + rand() * 0.5),
          40 + rand() * maxLen * 0.35, Math.min(0.85, delay + (len / maxLen) * 0.6), width * 0.7, depth + 1);
      }
      if (x < -60 || y < -60 || x > w + 60 || y > h + 60) break;
    }
    out.push({ d, delay, width });
  };
  const angles = [];
  const n = 12;
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2 + (rand() - 0.5) * 0.4;
    angles.push(a);
    walk(cx, cy, a, diag * (0.3 + rand() * 0.45), 0, 1.5, 0);
  }
  angles.sort((a, b) => a - b);
  for (const r of [34, 62, 104]) {          // concentric fractures, as in struck glass
    for (let i = 0; i < angles.length; i++) {
      if (rand() < 0.35) continue;
      const a0 = angles[i];
      const a1 = i + 1 < angles.length ? angles[i + 1] : angles[0] + Math.PI * 2;
      let d = '';
      for (let s = 0; s <= 5; s++) {
        const a = a0 + (a1 - a0) * (s / 5);
        const rr = r * (0.9 + rand() * 0.2);
        d += `${s ? ' L' : 'M'}${(cx + Math.cos(a) * rr).toFixed(1)} ${(cy + Math.sin(a) * rr).toFixed(1)}`;
      }
      out.push({ d, delay: 0.1 + r / 400, width: 1.0 });
    }
  }
  return out;
}

// styles
let stylesInjected = false;
function injectStyles() {
  if (stylesInjected) return;
  stylesInjected = true;
  const css = `
.gr-overlay{position:fixed;inset:0;z-index:60;overflow:hidden;background:transparent}
.gr-blur{position:absolute;inset:0;pointer-events:none;opacity:0}
.gr-veil{position:absolute;inset:0;pointer-events:none;opacity:0;background:var(--gr-paper,${PAPER})}
.gr-stage{position:absolute;inset:0;will-change:transform}
.gr-stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.gr-cracks{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible}
.gr-flash{position:absolute;inset:0;pointer-events:none;opacity:0}
.gr-skip{position:absolute;top:18px;right:22px;z-index:2;font:13px var(--gr-font,Georgia,"Times New Roman",serif);
  color:#3B2816;background:rgba(251,248,242,.88);border:1px solid #C4B392;border-radius:999px;
  padding:6px 15px;cursor:pointer}
.gr-skip:hover{background:#F3EBDD}
.gr-skip:focus-visible{outline:2px solid #8A5A1A;outline-offset:2px}`;
  const style = document.createElement('style');
  style.textContent = css;
  document.head.appendChild(style);
}

// public API
const queryItems = (results) => (results
  ? [...results.querySelectorAll('[data-reveal]')].sort((a, b) => +a.dataset.reveal - +b.dataset.reveal)
  : []);
const showItems = (items) => items.forEach((el) => {
  el.style.opacity = ''; el.style.transform = ''; el.style.willChange = '';
});

// Builds the scene, textures and shaders up front so the reveal can start without a stall.
// The page stays visible behind the gavel. onImpact() is called at the strike: swap the page
// for the results there. onDone() is called at the end. shake() may return extra elements to
// shake with the strike; keep them small, because moving a long page repaints all of it.
export function createGavelReveal() {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return null;
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  } catch (e) {
    return null;
  }

  injectStyles();
  const overlay = document.createElement('div');
  overlay.className = 'gr-overlay';
  overlay.setAttribute('aria-hidden', 'true');
  overlay.style.opacity = '0';
  overlay.style.visibility = 'hidden';   // built and laid out, but not shown yet
  const stage = document.createElement('div');
  stage.className = 'gr-stage';
  const canvas = renderer.domElement;
  const NS = 'http://www.w3.org/2000/svg';
  const cracks = document.createElementNS(NS, 'svg');
  cracks.setAttribute('class', 'gr-cracks');
  const flash = document.createElement('div');
  flash.className = 'gr-flash';
  stage.append(canvas, cracks, flash);
  const skipBtn = document.createElement('button');
  skipBtn.className = 'gr-skip';
  skipBtn.type = 'button';
  skipBtn.textContent = 'Skip ›';
  const blur = document.createElement('div');
  blur.className = 'gr-blur';
  const veil = document.createElement('div');
  veil.className = 'gr-veil';
  overlay.append(blur, veil, stage, skipBtn);
  document.body.appendChild(overlay);

  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.setClearColor(0x000000, 0);

  const camera = new THREE.PerspectiveCamera(CAM.fov, 1, 0.1, 100);
  const world = buildScene(renderer);
  const dustPos = world.dust.geometry.attributes.position;

  const basePos = new THREE.Vector3();
  const frameShift = new THREE.Vector3();   // keeps the block centred on any screen
  const lookAt = new THREE.Vector3();

  // Zoom scales about the middle of the screen, so once the block is centred it stays
  // centred at every zoom.
  function aim(zoom) {
    camera.position.copy(basePos).add(frameShift);
    lookAt.copy(CAM.target).add(frameShift);
    camera.lookAt(lookAt);
    camera.zoom = zoom;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
  }

  // Shift the camera sideways and up so the sound block sits in the middle of the frame.
  function centerFrame() {
    frameShift.set(0, 0, 0);
    const p = new THREE.Vector3(), right = new THREE.Vector3(), up = new THREE.Vector3();
    for (let pass = 0; pass < 3; pass++) {
      aim(DOLLY.strikeZoom);
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const q of BLOCK_POINTS) {
        p.copy(q).project(camera);
        minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
        minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
      }
      const halfH = camera.position.distanceTo(lookAt)
        * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / camera.zoom;
      right.setFromMatrixColumn(camera.matrixWorld, 0);
      up.setFromMatrixColumn(camera.matrixWorld, 1);
      frameShift.addScaledVector(right, ((minX + maxX) / 2) * halfH * camera.aspect)
                .addScaledVector(up, ((minY + maxY) / 2) * halfH);
    }
  }

  // For each whole degree the gavel is raised, the closest zoom that still keeps the
  //  whole gavel (head and knob) on screen. Zoom scales screen positions linearly.
  const MAX_RAISE = 80;
  const zoomTable = new Float32Array(MAX_RAISE + 1);
  function fitWideZoom() {
    aim(1);
    const p = new THREE.Vector3();
    for (let d = 0; d <= MAX_RAISE; d++) {
      let reach = 0;   // furthest normalised distance from the centre at zoom 1
      for (const q of gavelExtremes(-d)) {
        p.copy(q).project(camera);
        reach = Math.max(reach, Math.abs(p.x), Math.abs(p.y));
      }
      zoomTable[d] = Math.min(DOLLY.strikeZoom, DOLLY.margin / reach);
    }
  }
  function zoomFor(deg) {
    const d = Math.min(MAX_RAISE, Math.max(0, -deg));
    const i = Math.floor(d);
    return lerp(zoomTable[i], zoomTable[Math.min(MAX_RAISE, i + 1)], d - i);
  }

  // The camera follows the gavel: as close as it can be while keeping the whole gavel in
  //  view, so it pushes in as the gavel comes down, then holds still from the impact on.
  function placeCamera(t) {
    aim(t >= T.impact ? DOLLY.strikeZoom : zoomFor(swingAngleDeg(t)));
  }

  let crackPaths = [];
  let dent = null;
  // Lay the cracks out ahead of time, centred where the head meets the block.
  function buildCracks() {
    const w = overlay.clientWidth, h = overlay.clientHeight;
    aim(DOLLY.strikeZoom);
    const p = IMPACT_POINT.clone().project(camera);
    const cx = ((p.x + 1) / 2) * w, cy = ((1 - p.y) / 2) * h;
    cracks.setAttribute('viewBox', `0 0 ${w} ${h}`);
    cracks.innerHTML = `<defs><radialGradient id="gr-dent"><stop offset="0" stop-color="#24140A" stop-opacity=".28"/>
      <stop offset="1" stop-color="#24140A" stop-opacity="0"/></radialGradient></defs>
      <circle class="gr-dent" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="70" fill="url(#gr-dent)" opacity="0"/>`;
    dent = cracks.querySelector('.gr-dent');
    const mk = (d, stroke, width) => {
      const path = document.createElementNS(NS, 'path');
      path.setAttribute('d', d);
      path.setAttribute('pathLength', '1');
      path.setAttribute('fill', 'none');
      path.setAttribute('stroke', stroke);
      path.setAttribute('stroke-width', String(width));
      path.setAttribute('stroke-linecap', 'round');
      path.setAttribute('stroke-linejoin', 'round');
      path.style.strokeDasharray = '1';
      path.style.strokeDashoffset = '1';
      cracks.appendChild(path);
      return path;
    };
    crackPaths = generateCracks(cx, cy, w, h, rng(7)).map(({ d, delay, width }) => ({
      delay,
      els: [mk(d, 'rgba(59,40,22,0.16)', width * 3.2), mk(d, 'rgba(36,20,10,0.62)', width)],
    }));
    flash.style.background =
      `radial-gradient(circle at ${cx.toFixed(0)}px ${cy.toFixed(0)}px, rgba(255,244,222,.9), rgba(255,244,222,0) 34%)`;
  }

  function resize() {
    const w = overlay.clientWidth, h = overlay.clientHeight;
    renderer.setSize(w, h, false);
    const aspect = w / h;
    camera.aspect = aspect;
    const k = aspect < 1.3 ? Math.pow(1.3 / aspect, 0.85) : 1;   // pull back on narrow screens
    basePos.copy(CAM.target).add(CAM.pos.clone().sub(CAM.target).multiplyScalar(k));
    centerFrame();
    fitWideZoom();
    buildCracks();
  }

  // run state, set by start()
  let opts = { results: null, onImpact: () => {}, onDone: () => {}, shake: () => [] };
  let items = [];
  let swapped = false;
  let shaken = [];
  let started = false;
  let skipped = false;
  let endT = T.fadeStart + 0.05 + T.fadeLen;

  function frame(t) {
    const rad = THREE.MathUtils.degToRad;
    const { rig, ghosts, block, rings, dust, dustParams } = world;

    // the swing: one rigid body turning around the hand
    rig.swing.rotation.z = rad(swingAngleDeg(t));
    rig.gavel.rotation.x = rad(wristRollDeg(t));
    ghosts.forEach((g, k) => {
      const on = !skipped && t > T.impact - 0.22 && t < T.impact;
      g.root.visible = on;
      if (on) {
        const lag = 0.035 * (k + 1);
        g.swing.rotation.z = rad(swingAngleDeg(t - lag));
        g.gavel.rotation.x = rad(wristRollDeg(t - lag));
      }
    });

    placeCamera(t);   // wide for the wind-up, pushing in through the strike

    // block: a tiny squash on impact, a gentle shrink as the scene dissolves
    const tau = t - T.impact;
    const squash = tau >= 0 && tau < 0.22 ? 0.045 * Math.sin((Math.PI * tau) / 0.22) : 0;
    const shrink = 1 - 0.05 * easeInOutQuad(norm(t, T.fadeStart, T.fadeStart + 0.9));
    block.scale.set(shrink, shrink * (1 - squash), shrink);

    const fx = !skipped && tau >= 0;

    rings.forEach((r) => {
      const u = norm(tau - r.delay, 0, r.dur);
      r.mesh.visible = fx && tau >= r.delay && u < 1;
      if (r.mesh.visible) {
        const s = lerp(1.7, r.max, easeOutCubic(u));
        r.mesh.scale.set(s, s, s);
        r.mesh.material.opacity = r.alpha * (1 - u) ** 1.5;
      }
    });

    dust.visible = fx && tau < 1.3;
    if (dust.visible) {
      const drag = 2.5;
      const out = (1 - Math.exp(-drag * tau)) / drag;
      dustParams.forEach((q, i) => {
        const r = q.r0 + q.speed * out;
        const y = Math.max(0.03, BLOCK_TOP + q.up * tau - 4.5 * tau * tau);
        dustPos.setXYZ(i, Math.cos(q.phi) * r, y, Math.sin(q.phi) * r);
      });
      dustPos.needsUpdate = true;
      dust.material.opacity = 0.75 * (1 - norm(tau, 0.2, 1.3));
    }

    flash.style.opacity = fx ? (0.5 * (1 - norm(tau, 0, 0.3)) ** 2).toFixed(3) : '0';

    let dx = 0, dy = 0;
    if (fx && tau < 0.9) {
      const a = 13 * Math.exp(-tau / 0.15);   // damped shake, of the scene and the page
      dx = a * Math.sin(2 * Math.PI * 17 * tau);
      dy = 0.6 * a * Math.cos(2 * Math.PI * 13 * tau);
    }
    const moving = Math.abs(dx) + Math.abs(dy) > 0.01;
    stage.style.transform = moving ? `translate3d(${dx.toFixed(2)}px,${dy.toFixed(2)}px,0)` : '';
    const targets = started ? [...(opts.shake() || [])] : [];
    shaken.forEach((el) => { if (!targets.includes(el)) { el.style.translate = ''; el.style.willChange = ''; } });
    targets.forEach((el) => {
      el.style.translate = moving ? `${dx.toFixed(2)}px ${dy.toFixed(2)}px` : '';
      el.style.willChange = moving ? 'translate' : '';
    });
    shaken = targets;

    const p = fx ? easeOutCubic(norm(tau, 0, 0.5)) : 0;
    crackPaths.forEach((c) => {
      const q = clamp01((p - c.delay) / (1 - c.delay));
      c.els.forEach((el) => { el.style.strokeDashoffset = (1 - q).toFixed(4); });
    });
    if (dent) dent.setAttribute('opacity', p.toFixed(3));
    const f = norm(t, T.fadeStart, T.fadeStart + 0.7);
    cracks.style.opacity = skipped ? '0' : (1 - easeInOutQuad(f)).toFixed(3);

    // The page stays visible behind the gavel: softly blurred and veiled while it swings,
    // a bright, opaque pulse at the impact (the page is swapped under it), then clearing.
    const inU = easeInOutQuad(norm(t, 0, T.cover));
    const outU = easeInOutQuad(norm(t, T.fadeStart, T.fadeStart + T.fadeLen));
    const pulse = tau >= 0 ? Math.exp(-tau / 0.16) : 0;
    canvas.style.opacity = inU.toFixed(3);
    veil.style.opacity = (Math.min(0.94, VEIL.alpha * inU + 0.62 * pulse) * (1 - outU)).toFixed(3);
    // The blur's radius stays fixed and the layer fades by opacity: changing the radius
    // makes the browser re-blur the whole screen on every frame.
    const blurOn = inU * (1 - outU);
    blur.style.opacity = blurOn.toFixed(3);
    const bf = blurOn > 0.005 ? `blur(${VEIL.blur}px)` : 'none';
    if (blur.style.backdropFilter !== bf) blur.style.backdropFilter = blur.style.webkitBackdropFilter = bf;
    overlay.style.opacity = (1 - easeOutCubic(norm(t, T.fadeStart + 0.05, T.fadeStart + 0.05 + T.fadeLen))).toFixed(3);

    if (started && !swapped && t >= T.impact) {
      swapped = true;
      opts.onImpact();                    // swap the page for the results, under the flash
      items = queryItems(opts.results).filter((el) => {
        if (el.getBoundingClientRect().top >= window.innerHeight) return false;   // off screen
        el.style.willChange = 'transform';
        return true;
      });
      const last = items.length ? +items[items.length - 1].dataset.reveal : 0;
      endT = Math.max(T.fadeStart + 0.05 + T.fadeLen, T.impact + 0.1 + last * 0.06 + 1.2);
    }
    items.forEach((el) => {   // the results land after the strike and settle into place
      const s = T.impact + 0.1 + +el.dataset.reveal * 0.06;
      const e = easeOutQuint(norm(t, s, s + 1.2));
      const y = (1 - e) * 18 + dy;                      // settling, plus the strike's shake
      el.style.transform = e < 1 || moving ? `translate3d(${dx.toFixed(2)}px,${y.toFixed(2)}px,0)` : '';
    });

    renderer.render(world.scene, camera);
  }

  // The clock starts on the first painted frame, so a reveal that begins while the
  // tab is in the background plays when the reader comes back, not before.
  let start0 = null;
  let raf = 0;
  let done = false;

  function loop(now) {
    if (start0 === null) start0 = now;
    const t = (now - start0) / 1000;
    frame(t);
    if (t >= endT) finish();
    else raf = requestAnimationFrame(loop);
  }

  function cleanup() {
    window.removeEventListener('resize', resize);
    window.removeEventListener('keydown', onKey);
    world.scene.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      const ms = o.material ? (Array.isArray(o.material) ? o.material : [o.material]) : [];
      ms.forEach((m) => { if (m.map) m.map.dispose(); m.dispose(); });
    });
    if (world.scene.environment) world.scene.environment.dispose();
    renderer.dispose();
    overlay.remove();
  }

  function finish() {
    if (done) return;
    done = true;
    cancelAnimationFrame(raf);
    if (started && !swapped) { swapped = true; opts.onImpact(); items = queryItems(opts.results); }
    showItems(items);
    shaken.forEach((el) => { el.style.translate = ''; el.style.willChange = ''; });
    cleanup();
    if (started) opts.onDone();
  }

  function skip() {
    if (done || !started) return;
    const t = start0 === null ? 0 : (performance.now() - start0) / 1000;
    if (t < T.fadeStart) {
      skipped = true;
      start0 = performance.now() - T.fadeStart * 1000;
    }
  }
  function onKey(e) { if (e.key === 'Escape') skip(); }

  skipBtn.addEventListener('click', skip);
  window.addEventListener('keydown', onKey);
  window.addEventListener('resize', resize);
  resize();

  // warm up: compile every shader and draw the opening pose once, invisibly, so the
  // first visible frame does not stall
  frame(0);
  world.ghosts.forEach((g) => { g.root.visible = true; });
  renderer.compile(world.scene, camera);
  world.ghosts.forEach((g) => { g.root.visible = false; });
  renderer.render(world.scene, camera);

  return {
    // freezeAt draws one moment and stops
    start({ results = null, onImpact, onCovered, onDone = () => {}, shake = () => [], freezeAt = null } = {}) {
      if (started || done) return;
      started = true;
      opts = { results, onImpact: onImpact || onCovered || (() => {}), onDone, shake };
      overlay.style.visibility = '';
      overlay.style.opacity = '1';
      if (typeof freezeAt === 'number' && Number.isFinite(freezeAt)) frame(freezeAt);
      else raf = requestAnimationFrame(loop);
    },
    skip,
    seek: (t) => frame(t),
    // stop and remove it; the results are shown if it had started
    destroy: finish,
  };
}
