(() => {
  "use strict";

  // =========================================================================
  // 1. PLANET TIERS & CONSTANTS
  // =========================================================================
  const BOARD_W = 360;
  const BOARD_H = 520;
  const WALL = 8;
  const DROP_Y = 50;
  const DANGER_Y = 108;
  const DANGER_LIMIT = 2.8;
  const GRAVITY = 1520;
  const SUBSTEPS = 8;

  const PLANETS = [
    { name: "별가루", r: 15, pts: 2, c1: "#a7f3d0", c2: "#06b6d4", glow: "#22d3ee", detail: "sparkle" },
    { name: "꼬마 달", r: 20, pts: 6, c1: "#fef9c3", c2: "#eab308", glow: "#fde047", detail: "crater" },
    { name: "수성 젤리", r: 26, pts: 14, c1: "#fecdd3", c2: "#f43f5e", glow: "#fb7185", detail: "blush" },
    { name: "금성 버블", r: 32, pts: 28, c1: "#fed7aa", c2: "#ea580c", glow: "#fb923c", detail: "swirl" },
    { name: "지구 행성", r: 39, pts: 52, c1: "#93c5fd", c2: "#2563eb", glow: "#60a5fa", detail: "earth" },
    { name: "화성 베리", r: 47, pts: 90, c1: "#f9a8d4", c2: "#db2777", glow: "#f472b6", detail: "bands" },
    { name: "목성 링", r: 55, pts: 150, c1: "#d8b4fe", c2: "#7c3aed", glow: "#c084fc", detail: "jupiter" },
    { name: "토성 고리", r: 64, pts: 240, c1: "#fde68a", c2: "#d97706", glow: "#fbbf24", detail: "saturn" },
    { name: "천왕성 크리스탈", r: 73, pts: 380, c1: "#a5f3fc", c2: "#0284c7", glow: "#38bdf8", detail: "crystal" },
    { name: "해왕성 노바", r: 83, pts: 600, c1: "#a5b4fc", c2: "#4338ca", glow: "#818cf8", detail: "nova" },
    { name: "태양 킹", r: 94, pts: 1000, c1: "#fef08a", c2: "#f97316", glow: "#fbbf24", detail: "sun" }
  ];

  // =========================================================================
  // 2. WEB AUDIO SYNTHESIZER (100% OFFLINE)
  // =========================================================================
  class SoundEngine {
    constructor() {
      this.ctx = null;
      this.muted = localStorage.getItem("1game_muted") === "1";
    }

    ensure() {
      if (this.muted) return null;
      if (!this.ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return null;
        this.ctx = new AC();
      }
      if (this.ctx.state === "suspended") {
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }

    toggle() {
      this.muted = !this.muted;
      localStorage.setItem("1game_muted", this.muted ? "1" : "0");
      if (!this.muted) this.playClick();
      return this.muted;
    }

    playDrop() {
      const ctx = this.ensure();
      if (!ctx) return;
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(520, now);
      osc.frequency.exponentialRampToValueAtTime(240, now + 0.09);
      gain.gain.setValueAtTime(0.11, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.1);
      osc.connect(gain).connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.11);
    }

    playBounce(intensity = 0.5) {
      const ctx = this.ensure();
      if (!ctx) return;
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const vol = Math.min(0.06, Math.max(0.015, intensity * 0.05));
      osc.type = "triangle";
      osc.frequency.setValueAtTime(160 + intensity * 70, now);
      osc.frequency.exponentialRampToValueAtTime(90, now + 0.055);
      gain.gain.setValueAtTime(vol, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
      osc.connect(gain).connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.065);
    }

    playMerge(tier, combo) {
      const ctx = this.ensure();
      if (!ctx) return;
      const now = ctx.currentTime;
      // Pentatonic climbing scale
      const scale = [261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25, 783.99, 880.0, 1046.5, 1174.66];
      const idx = Math.min(scale.length - 1, tier + Math.min(3, Math.max(0, combo - 1)));
      const base = scale[idx];

      [1, 1.5].forEach((mult, i) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = i === 0 ? "triangle" : "sine";
        const t = now + i * 0.025;
        osc.frequency.setValueAtTime(base * mult * 0.92, t);
        osc.frequency.exponentialRampToValueAtTime(base * mult, t + 0.05);
        gain.gain.setValueAtTime(i === 0 ? 0.16 : 0.09, t);
        gain.gain.exponentialRampToValueAtTime(0.001, t + 0.24 + tier * 0.015);
        osc.connect(gain).connect(ctx.destination);
        osc.start(t);
        osc.stop(t + 0.28 + tier * 0.015);
      });
    }

    playSupernova() {
      const ctx = this.ensure();
      if (!ctx) return;
      const now = ctx.currentTime;
      const notes = [523.25, 659.25, 783.99, 1046.5, 1318.5];
      notes.forEach((freq, i) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const t = now + i * 0.06;
        osc.type = "triangle";
        osc.frequency.setValueAtTime(freq, t);
        gain.gain.setValueAtTime(0.16, t);
        gain.gain.exponentialRampToValueAtTime(0.001, t + 0.55);
        osc.connect(gain).connect(ctx.destination);
        osc.start(t);
        osc.stop(t + 0.58);
      });
    }

    playShake() {
      const ctx = this.ensure();
      if (!ctx) return;
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(110, now);
      osc.frequency.linearRampToValueAtTime(62, now + 0.28);
      gain.gain.setValueAtTime(0.1, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.3);
      osc.connect(gain).connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.32);
    }

    playBomb() {
      const ctx = this.ensure();
      if (!ctx) return;
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(340, now);
      osc.frequency.exponentialRampToValueAtTime(48, now + 0.26);
      gain.gain.setValueAtTime(0.22, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.28);
      osc.connect(gain).connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.3);
    }

    playClick() {
      const ctx = this.ensure();
      if (!ctx) return;
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(640, now);
      osc.frequency.exponentialRampToValueAtTime(860, now + 0.05);
      gain.gain.setValueAtTime(0.08, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
      osc.connect(gain).connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.07);
    }

    playGameOver() {
      const ctx = this.ensure();
      if (!ctx) return;
      const now = ctx.currentTime;
      [392.0, 349.23, 311.13, 261.63].forEach((freq, i) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const t = now + i * 0.11;
        osc.type = "triangle";
        osc.frequency.setValueAtTime(freq, t);
        gain.gain.setValueAtTime(0.12, t);
        gain.gain.exponentialRampToValueAtTime(0.001, t + 0.26);
        osc.connect(gain).connect(ctx.destination);
        osc.start(t);
        osc.stop(t + 0.28);
      });
    }
  }

  // =========================================================================
  // 3. BACKGROUND TWINKLING STARFIELD
  // =========================================================================
  function initStarfield() {
    const canvas = document.getElementById("starfield");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    let stars = [];

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(window.innerWidth * dpr);
      canvas.height = Math.floor(window.innerHeight * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      stars = Array.from({ length: 65 }, () => ({
        x: Math.random() * window.innerWidth,
        y: Math.random() * window.innerHeight,
        r: Math.random() * 1.5 + 0.4,
        phase: Math.random() * Math.PI * 2,
        speed: Math.random() * 1.2 + 0.4
      }));
    }

    resize();
    window.addEventListener("resize", resize);

    function draw(t) {
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      for (const s of stars) {
        const alpha = 0.25 + 0.55 * (0.5 + 0.5 * Math.sin(t * 0.001 * s.speed + s.phase));
        ctx.fillStyle = `rgba(219, 234, 254, ${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
        ctx.fill();
      }
      requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
  }

  // =========================================================================
  // 4. PLANET DRAWING (SHARED BY BOARD & NEXT PREVIEW)
  // =========================================================================
  function drawPlanet(ctx, x, y, r, tier, opts = {}) {
    const p = PLANETS[tier];
    const angle = opts.angle || 0;
    const scaleX = opts.scaleX || 1;
    const scaleY = opts.scaleY || 1;
    const face = opts.face || "normal"; // normal | happy | blink | surprised | nervous
    const time = opts.time || 0;
    const ghost = opts.ghost || false;

    ctx.save();
    ctx.translate(x, y);
    if (ghost) ctx.globalAlpha = 0.45;
    ctx.scale(scaleX, scaleY);

    // Sun Corona Rays (behind sphere)
    if (p.detail === "sun") {
      ctx.save();
      ctx.rotate(time * 0.4);
      const rays = 12;
      for (let i = 0; i < rays; i++) {
        ctx.rotate((Math.PI * 2) / rays);
        ctx.beginPath();
        ctx.moveTo(r * 0.88, -r * 0.13);
        ctx.lineTo(r * 1.15, 0);
        ctx.lineTo(r * 0.88, r * 0.13);
        ctx.closePath();
        ctx.fillStyle = "rgba(253, 224, 71, 0.45)";
        ctx.fill();
      }
      ctx.restore();
    }

    // Saturn Back Ring
    if (p.detail === "saturn") {
      ctx.save();
      ctx.rotate(angle * 0.25 - 0.32);
      ctx.beginPath();
      ctx.ellipse(0, 0, r * 1.42, r * 0.34, 0, Math.PI, Math.PI * 2);
      ctx.strokeStyle = "rgba(253, 230, 138, 0.72)";
      ctx.lineWidth = Math.max(3, r * 0.12);
      ctx.stroke();
      ctx.restore();
    }

    // Outer Atmospheric Glow
    ctx.save();
    ctx.shadowColor = p.glow;
    ctx.shadowBlur = Math.min(20, r * 0.32);

    // Main Sphere Body
    const grad = ctx.createRadialGradient(-r * 0.32, -r * 0.35, r * 0.08, 0, 0, r);
    grad.addColorStop(0, p.c1);
    grad.addColorStop(0.75, p.c2);
    grad.addColorStop(1, "rgba(10, 14, 40, 0.92)");

    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.restore();

    // Inner Planet Details (clipped to sphere)
    ctx.save();
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.clip();

    ctx.save();
    ctx.rotate(angle);
    if (p.detail === "crater") {
      ctx.fillStyle = "rgba(161, 98, 7, 0.22)";
      ctx.beginPath();
      ctx.arc(-r * 0.36, r * 0.28, r * 0.2, 0, Math.PI * 2);
      ctx.arc(r * 0.38, -r * 0.22, r * 0.14, 0, Math.PI * 2);
      ctx.fill();
    } else if (p.detail === "earth") {
      ctx.fillStyle = "rgba(52, 211, 153, 0.52)";
      ctx.beginPath();
      ctx.ellipse(-r * 0.32, -r * 0.15, r * 0.34, r * 0.22, 0.4, 0, Math.PI * 2);
      ctx.ellipse(r * 0.32, r * 0.32, r * 0.3, r * 0.2, -0.3, 0, Math.PI * 2);
      ctx.fill();
    } else if (p.detail === "jupiter" || p.detail === "bands") {
      ctx.fillStyle = "rgba(255, 255, 255, 0.15)";
      ctx.fillRect(-r, -r * 0.48, r * 2, r * 0.22);
      ctx.fillRect(-r, r * 0.24, r * 2, r * 0.18);
    } else if (p.detail === "crystal") {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.24)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(-r * 0.5, -r * 0.2);
      ctx.lineTo(0, -r * 0.65);
      ctx.lineTo(r * 0.55, -r * 0.1);
      ctx.lineTo(0, r * 0.6);
      ctx.closePath();
      ctx.stroke();
    } else if (p.detail === "nova") {
      ctx.strokeStyle = "rgba(199, 210, 254, 0.3)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.64, 0, Math.PI * 1.5);
      ctx.stroke();
    }
    ctx.restore();

    // Glossy Specular Highlight
    ctx.beginPath();
    ctx.ellipse(-r * 0.3, -r * 0.34, r * 0.36, r * 0.2, -0.55, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255, 255, 255, 0.44)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(-r * 0.52, -r * 0.12, r * 0.08, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255, 255, 255, 0.35)";
    ctx.fill();

    // Rim Light
    ctx.beginPath();
    ctx.arc(0, 0, r - 1, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.restore(); // end clip

    // Cute Animated Face (always upright-ish with gentle tilt!)
    if (!ghost && r >= 14) {
      ctx.save();
      const gentleTilt = Math.sin(angle) * 0.16;
      ctx.rotate(gentleTilt);

      const eyeX = r * 0.27;
      const eyeY = -r * 0.04;
      const eyeR = Math.max(1.8, r * 0.105);

      // Cheeks
      ctx.fillStyle = "rgba(255, 115, 160, 0.42)";
      ctx.beginPath();
      ctx.ellipse(-eyeX * 1.35, eyeY + r * 0.16, r * 0.13, r * 0.075, 0, 0, Math.PI * 2);
      ctx.ellipse(eyeX * 1.35, eyeY + r * 0.16, r * 0.13, r * 0.075, 0, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#141833";
      ctx.strokeStyle = "#141833";
      ctx.lineWidth = Math.max(1.4, r * 0.06);
      ctx.lineCap = "round";

      if (face === "happy") {
        // ^ ^ happy eyes
        [-eyeX, eyeX].forEach((ex) => {
          ctx.beginPath();
          ctx.arc(ex, eyeY + eyeR * 0.4, eyeR * 1.15, Math.PI * 1.15, Math.PI * 1.85);
          ctx.stroke();
        });
      } else if (face === "blink") {
        [-eyeX, eyeX].forEach((ex) => {
          ctx.beginPath();
          ctx.moveTo(ex - eyeR, eyeY);
          ctx.lineTo(ex + eyeR, eyeY);
          ctx.stroke();
        });
      } else {
        // Bright anime eyes
        [-eyeX, eyeX].forEach((ex) => {
          ctx.beginPath();
          ctx.arc(ex, eyeY, eyeR, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#ffffff";
          ctx.beginPath();
          ctx.arc(ex - eyeR * 0.3, eyeY - eyeR * 0.3, eyeR * 0.38, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#141833";
        });
      }

      // Mouth
      const mouthY = eyeY + r * 0.16;
      if (face === "surprised") {
        ctx.beginPath();
        ctx.arc(0, mouthY + r * 0.03, Math.max(2, r * 0.09), 0, Math.PI * 2);
        ctx.fill();
      } else if (face === "nervous") {
        ctx.beginPath();
        ctx.moveTo(-r * 0.13, mouthY + r * 0.06);
        ctx.quadraticCurveTo(-r * 0.06, mouthY, 0, mouthY + r * 0.06);
        ctx.quadraticCurveTo(r * 0.06, mouthY + r * 0.11, r * 0.13, mouthY + r * 0.04);
        ctx.stroke();
        // Sweat drop
        ctx.fillStyle = "#7dd3fc";
        ctx.beginPath();
        ctx.arc(r * 0.48, -r * 0.22, Math.max(2, r * 0.09), 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.arc(0, mouthY - r * 0.02, Math.max(2.2, r * 0.12), 0.15 * Math.PI, 0.85 * Math.PI);
        ctx.stroke();
      }

      ctx.restore();
    }

    // Saturn Front Ring
    if (p.detail === "saturn") {
      ctx.save();
      ctx.rotate(angle * 0.25 - 0.32);
      ctx.beginPath();
      ctx.ellipse(0, 0, r * 1.42, r * 0.34, 0, 0, Math.PI);
      ctx.strokeStyle = "rgba(254, 240, 138, 0.92)";
      ctx.lineWidth = Math.max(3, r * 0.13);
      ctx.stroke();
      ctx.restore();
    }

    // Sun King Crown
    if (p.detail === "sun" && !ghost) {
      ctx.save();
      ctx.translate(0, -r * 0.96);
      ctx.beginPath();
      ctx.moveTo(-16, 8);
      ctx.lineTo(-19, -8);
      ctx.lineTo(-7, 0);
      ctx.lineTo(0, -14);
      ctx.lineTo(7, 0);
      ctx.lineTo(19, -8);
      ctx.lineTo(16, 8);
      ctx.closePath();
      ctx.fillStyle = "#fde047";
      ctx.strokeStyle = "#b45309";
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }

  // =========================================================================
  // 5. MAIN GAME ENGINE
  // =========================================================================
  class StarMergeGame {
    constructor() {
      this.sound = new SoundEngine();

      // DOM refs
      this.canvas = document.getElementById("gameCanvas");
      this.ctx = this.canvas.getContext("2d");
      this.nextCanvas = document.getElementById("nextCanvas");
      this.nextCtx = this.nextCanvas.getContext("2d");
      this.boardFrame = document.getElementById("boardFrame");

      this.scoreEl = document.getElementById("scoreValue");
      this.bestEl = document.getElementById("bestValue");
      this.timerBox = document.getElementById("timerBox");
      this.timerEl = document.getElementById("timerValue");

      this.comboBadge = document.getElementById("comboBadge");
      this.comboText = document.getElementById("comboText");
      this.bombBanner = document.getElementById("bombBanner");
      this.dangerBanner = document.getElementById("dangerBanner");
      this.toastEl = document.getElementById("toast");

      this.pauseOverlay = document.getElementById("pauseOverlay");
      this.gameOverOverlay = document.getElementById("gameOverOverlay");
      this.gameOverEmoji = document.getElementById("gameOverEmoji");
      this.gameOverTitle = document.getElementById("gameOverTitle");
      this.newBestTag = document.getElementById("newBestTag");
      this.finalScoreEl = document.getElementById("finalScore");
      this.finalComboEl = document.getElementById("finalCombo");
      this.finalTierEl = document.getElementById("finalTier");
      this.switchModeBtn = document.getElementById("switchModeBtn");

      this.swapBtn = document.getElementById("swapBtn");
      this.shakeBtn = document.getElementById("shakeBtn");
      this.bombBtn = document.getElementById("bombBtn");
      this.swapCountEl = document.getElementById("swapCount");
      this.shakeCountEl = document.getElementById("shakeCount");
      this.bombCountEl = document.getElementById("bombCount");

      this.modeClassicBtn = document.getElementById("modeClassicBtn");
      this.modeRushBtn = document.getElementById("modeRushBtn");
      this.soundBtn = document.getElementById("soundBtn");
      this.evoTrack = document.getElementById("evoTrack");
      this.evoProgress = document.getElementById("evoProgress");
      this.aiAutoBtn = document.getElementById("aiAutoBtn");
      this.aiHintBtn = document.getElementById("aiHintBtn");
      this.aiStatusText = document.getElementById("aiStatusText");

      // Deep Learning AI state
      this.ai = window.StarMergeAI ? new window.StarMergeAI() : null;
      this.aiAuto = false;
      this.aiHint = false;
      this.aiEval = null;
      this.aiTargetX = null;
      this.aiWaitTimer = 0;
      this.aiHintCooldown = 0;
      this.aiPlanPending = true;
      this.aiLastWasSkill = false;

      // Persistent state
      this.bestScores = {
        classic: parseInt(localStorage.getItem("1game_best_classic") || "0", 10),
        rush: parseInt(localStorage.getItem("1game_best_rush") || "0", 10)
      };
      this.discovered = new Set(JSON.parse(localStorage.getItem("1game_discovered") || "[0]"));

      // Runtime state
      const params = new URLSearchParams(window.location.search);
      this.mode = params.get("mode") === "rush" ? "rush" : "classic";

      this.orbs = [];
      this.particles = [];
      this.shockwaves = [];
      this.floatTexts = [];
      this.nextOrbId = 1;

      this.score = 0;
      this.highestTierThisRun = 0;
      this.combo = 0;
      this.maxComboThisRun = 0;
      this.comboTimer = 0;

      this.aimX = BOARD_W / 2;
      this.isDragging = false;
      this.currentTier = 0;
      this.nextTier = 1;
      this.dropCooldown = 0;

      this.dangerTimer = 0;
      this.rushTime = 90;
      this.paused = false;
      this.gameOver = false;
      this.bombMode = false;

      this.skills = { swap: 3, shake: 2, bomb: 1 };
      this.nextRefill = { swap: 1200, shake: 1800, bomb: 1600 };

      this.screenShake = 0;
      this.toastTimer = null;
      this.clock = 0;
      this.lastFrame = performance.now();
      this.keys = { left: false, right: false };

      this.setupCanvases();
      this.buildEvolutionStrip();
      this.bindEvents();
      this.updateSoundButton();
      this.initAI();
      this.setMode(this.mode, false);

      requestAnimationFrame((t) => this.loop(t));
    }

    setupCanvases() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      this.canvas.width = Math.round(BOARD_W * dpr);
      this.canvas.height = Math.round(BOARD_H * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      this.nextCanvas.width = Math.round(46 * dpr);
      this.nextCanvas.height = Math.round(46 * dpr);
      this.nextCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    buildEvolutionStrip(newestTier = -1) {
      this.evoTrack.innerHTML = "";
      PLANETS.forEach((p, idx) => {
        const dot = document.createElement("div");
        const unlocked = this.discovered.has(idx);
        dot.className = `evo-dot ${unlocked ? "unlocked" : "locked"}${idx === newestTier ? " newest" : ""}`;
        const size = Math.round(11 + idx * 1.45);
        dot.style.width = `${size}px`;
        dot.style.height = `${size}px`;
        dot.style.background = `radial-gradient(circle at 30% 30%, ${p.c1}, ${p.c2})`;
        if (unlocked) dot.style.boxShadow = `0 0 8px ${p.glow}88`;
        dot.title = `${idx + 1}단계: ${p.name} (+${p.pts}점)`;
        this.evoTrack.appendChild(dot);
      });
      this.evoProgress.textContent = `${this.discovered.size} / ${PLANETS.length} 발견`;
    }

    setMode(mode, withSound = true) {
      this.mode = mode;
      if (withSound) this.sound.playClick();
      this.modeClassicBtn.classList.toggle("active", mode === "classic");
      this.modeClassicBtn.setAttribute("aria-selected", String(mode === "classic"));
      this.modeRushBtn.classList.toggle("active", mode === "rush");
      this.modeRushBtn.setAttribute("aria-selected", String(mode === "rush"));
      this.timerBox.classList.toggle("hidden", mode !== "rush");
      this.resetGame();
    }

    resetGame() {
      this.orbs = [];
      this.particles = [];
      this.shockwaves = [];
      this.floatTexts = [];
      this.score = 0;
      this.highestTierThisRun = 0;
      this.combo = 0;
      this.maxComboThisRun = 0;
      this.comboTimer = 0;
      this.aimX = BOARD_W / 2;
      this.dropCooldown = 0;
      this.dangerTimer = 0;
      this.rushTime = 90;
      this.paused = false;
      this.gameOver = false;
      this.setBombMode(false);

      this.skills = {
        swap: 3,
        shake: 2,
        bomb: this.mode === "rush" ? 2 : 1
      };
      this.nextRefill = { swap: 1200, shake: 1800, bomb: 1600 };

      this.currentTier = this.pickSpawnTier();
      this.nextTier = this.pickSpawnTier();
      this.clampAimX();

      this.pauseOverlay.classList.add("hidden");
      this.gameOverOverlay.classList.add("hidden");
      this.comboBadge.classList.add("hidden");
      this.dangerBanner.classList.add("hidden");
      this.boardFrame.classList.remove("danger-mode");
      this.aiEval = null;
      this.aiTargetX = null;
      this.aiWaitTimer = 0;
      this.aiPlanPending = true;
      this.aiLastWasSkill = false;

      this.updateHUD();
      this.drawNextPreview();
    }

    pickSpawnTier() {
      const r = Math.random();
      if (this.score < 120) {
        if (r < 0.42) return 0;
        if (r < 0.74) return 1;
        if (r < 0.93) return 2;
        return 3;
      }
      if (r < 0.30) return 0;
      if (r < 0.56) return 1;
      if (r < 0.78) return 2;
      if (r < 0.93) return 3;
      return 4;
    }

    clampAimX() {
      const r = PLANETS[this.currentTier].r;
      const minX = WALL + r + 2;
      const maxX = BOARD_W - WALL - r - 2;
      this.aimX = Math.max(minX, Math.min(maxX, this.aimX));
    }

    updateHUD() {
      this.scoreEl.textContent = this.score.toLocaleString();
      const best = this.bestScores[this.mode] || 0;
      this.bestEl.textContent = best.toLocaleString();

      if (this.mode === "rush") {
        const secs = Math.max(0, Math.ceil(this.rushTime));
        this.timerEl.textContent = `${secs}s`;
        this.timerEl.classList.toggle("urgent", secs <= 15);
      }

      this.swapCountEl.textContent = String(this.skills.swap);
      this.shakeCountEl.textContent = String(this.skills.shake);
      this.bombCountEl.textContent = String(this.skills.bomb);

      this.swapBtn.disabled = this.skills.swap <= 0 || this.gameOver || this.paused;
      this.shakeBtn.disabled = this.skills.shake <= 0 || this.gameOver || this.paused || this.orbs.length === 0;
      this.bombBtn.disabled = (this.skills.bomb <= 0 && !this.bombMode) || this.gameOver || this.paused || this.orbs.length === 0;
    }

    drawNextPreview() {
      const ctx = this.nextCtx;
      ctx.clearRect(0, 0, 46, 46);
      const scaleR = Math.min(16, Math.max(10, PLANETS[this.nextTier].r * 0.44));
      drawPlanet(ctx, 23, 23, scaleR, this.nextTier, { face: "normal" });
    }

    showToast(msg) {
      this.toastEl.textContent = msg;
      this.toastEl.classList.remove("hidden");
      if (this.toastTimer) clearTimeout(this.toastTimer);
      this.toastTimer = setTimeout(() => {
        this.toastEl.classList.add("hidden");
      }, 2400);
    }

    vibrate(pattern) {
      if (navigator.vibrate) {
        try {
          navigator.vibrate(pattern);
        } catch (_) {}
      }
    }

    // -----------------------------------------------------------------------
    // Controls & Skills
    // -----------------------------------------------------------------------
    bindEvents() {
      const getBoardCoords = (clientX, clientY) => {
        const rect = this.canvas.getBoundingClientRect();
        return {
          x: ((clientX - rect.left) / rect.width) * BOARD_W,
          y: ((clientY - rect.top) / rect.height) * BOARD_H
        };
      };

      this.canvas.addEventListener("pointerdown", (e) => {
        if (this.paused || this.gameOver) return;
        this.sound.ensure();
        const pt = getBoardCoords(e.clientX, e.clientY);

        if (this.bombMode) {
          this.tryBombAt(pt.x, pt.y);
          return;
        }

        this.isDragging = true;
        this.aimX = pt.x;
        this.clampAimX();
        this.canvas.setPointerCapture(e.pointerId);
      });

      this.canvas.addEventListener("pointermove", (e) => {
        if (this.paused || this.gameOver || this.bombMode) return;
        if (e.pointerType === "mouse" || this.isDragging) {
          const pt = getBoardCoords(e.clientX, e.clientY);
          this.aimX = pt.x;
          this.clampAimX();
        }
      });

      const handleRelease = (e) => {
        if (!this.isDragging) return;
        this.isDragging = false;
        if (this.paused || this.gameOver || this.bombMode) return;
        const pt = getBoardCoords(e.clientX, e.clientY);
        this.aimX = pt.x;
        this.clampAimX();
        this.dropCurrentOrb();
      };

      this.canvas.addEventListener("pointerup", handleRelease);
      this.canvas.addEventListener("pointercancel", () => {
        this.isDragging = false;
      });

      // Keyboard
      window.addEventListener("keydown", (e) => {
        if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
        if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") {
          this.keys.left = true;
        } else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") {
          this.keys.right = true;
        } else if (e.key === " " || e.key === "ArrowDown" || e.key === "Enter") {
          if (!this.paused && !this.gameOver && !this.bombMode) {
            e.preventDefault();
            this.dropCurrentOrb();
          }
        } else if (e.key === "s" || e.key === "S") {
          this.useSwap();
        } else if (e.key === "x" || e.key === "X") {
          this.useShake();
        } else if (e.key === "b" || e.key === "B") {
          this.toggleBombMode();
        } else if (e.key === "p" || e.key === "P" || e.key === "Escape") {
          if (this.bombMode) {
            this.setBombMode(false);
          } else if (!this.gameOver) {
            this.togglePause();
          }
        } else if (e.key === "r" || e.key === "R") {
          this.resetGame();
        }
      });

      window.addEventListener("keyup", (e) => {
        if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") this.keys.left = false;
        if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") this.keys.right = false;
      });

      // Buttons
      this.modeClassicBtn.addEventListener("click", () => this.setMode("classic"));
      this.modeRushBtn.addEventListener("click", () => this.setMode("rush"));

      this.swapBtn.addEventListener("click", () => this.useSwap());
      this.shakeBtn.addEventListener("click", () => this.useShake());
      this.bombBtn.addEventListener("click", () => this.toggleBombMode());
      document.getElementById("cancelBombBtn").addEventListener("click", () => this.setBombMode(false));

      document.getElementById("pauseBtn").addEventListener("click", () => this.togglePause());
      document.getElementById("resumeBtn").addEventListener("click", () => this.togglePause(false));
      document.getElementById("pauseRestartBtn").addEventListener("click", () => {
        this.sound.playClick();
        this.resetGame();
      });
      document.getElementById("restartBtn").addEventListener("click", () => {
        this.sound.playClick();
        this.resetGame();
      });
      document.getElementById("retryBtn").addEventListener("click", () => {
        this.sound.playClick();
        this.resetGame();
      });
      this.switchModeBtn.addEventListener("click", () => {
        this.setMode(this.mode === "classic" ? "rush" : "classic");
      });

      this.soundBtn.addEventListener("click", () => {
        this.sound.toggle();
        this.updateSoundButton();
      });

      if (this.aiAutoBtn) {
        this.aiAutoBtn.addEventListener("click", () => {
          this.sound.ensure();
          this.sound.playClick();
          this.aiAuto = !this.aiAuto;
          this.aiAutoBtn.classList.toggle("active", this.aiAuto);
          this.aiTargetX = null;
          this.aiPlanPending = true;
          this.aiWaitTimer = 0;
          if (this.aiAuto) {
            this.showToast("🤖 딥러닝 AI 자동 플레이 시작!");
            if (this.gameOver) this.resetGame();
          } else {
            this.showToast("🎮 수동 조작으로 전환했어요.");
          }
          this.updateAIStatusText();
        });
      }

      if (this.aiHintBtn) {
        this.aiHintBtn.addEventListener("click", () => {
          this.sound.ensure();
          this.sound.playClick();
          this.aiHint = !this.aiHint;
          this.aiHintBtn.classList.toggle("active", this.aiHint);
          this.aiPlanPending = true;
          this.aiHintCooldown = 0;
          if (!this.aiHint && !this.aiAuto) this.aiEval = null;
          this.updateAIStatusText();
        });
      }

      // Modals
      const helpModal = document.getElementById("helpModal");
      document.getElementById("helpBtn").addEventListener("click", () => {
        this.sound.playClick();
        helpModal.classList.remove("hidden");
      });

      document.querySelectorAll("[data-close]").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.getElementById(btn.dataset.close)?.classList.add("hidden");
        });
      });

      document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
        backdrop.addEventListener("click", (e) => {
          if (e.target === backdrop) backdrop.classList.add("hidden");
        });
      });
    }

    updateSoundButton() {
      this.soundBtn.textContent = this.sound.muted ? "🔇" : "🔊";
      this.soundBtn.title = this.sound.muted ? "효과음 꺼짐" : "효과음 켜짐";
    }

    togglePause(force) {
      if (this.gameOver) return;
      this.paused = typeof force === "boolean" ? force : !this.paused;
      this.pauseOverlay.classList.toggle("hidden", !this.paused);
      this.sound.playClick();
      this.updateHUD();
    }

    dropCurrentOrb() {
      if (this.dropCooldown > 0 || this.paused || this.gameOver) return;
      const tier = this.currentTier;
      const p = PLANETS[tier];
      this.orbs.push({
        id: this.nextOrbId++,
        tier,
        x: this.aimX,
        y: DROP_Y,
        vx: (Math.random() - 0.5) * 14,
        vy: 55,
        r: p.r,
        mass: p.r * p.r,
        angle: 0,
        angVel: 0,
        age: 0,
        scaleX: 0.9,
        scaleY: 1.12,
        happyTimer: 0,
        blinkTimer: 1.5 + Math.random() * 3.5,
        merged: false
      });

      this.sound.playDrop();
      this.vibrate(10);
      this.dropCooldown = this.mode === "rush" ? 0.22 : 0.36;

      this.currentTier = this.nextTier;
      this.nextTier = this.pickSpawnTier();
      this.clampAimX();
      this.aiEval = null;
      this.aiTargetX = null;
      this.aiWaitTimer = 0;
      this.aiPlanPending = true;
      this.aiLastWasSkill = false;
      this.drawNextPreview();
      this.updateHUD();
    }

    async initAI() {
      if (!this.ai || !this.aiStatusText) return;
      const ok = await this.ai.load("./ai-weights.json?v=3");
      if (ok) {
        const ep = this.ai.meta && this.ai.meta.episodes ? `${this.ai.meta.episodes}판 학습` : "학습 완료";
        this.aiStatusText.textContent = `🧠 2수+스킬 DL 준비 (${ep})`;
      } else {
        this.aiStatusText.textContent = "🧠 물리 룩어헤드 AI 대기";
      }
    }

    updateAIStatusText() {
      if (!this.aiStatusText) return;
      if (this.aiEval) {
        const prefix = this.aiAuto ? "🤖 자동" : this.aiHint ? "💡 추천" : "🧠 AI";
        const actTag =
          this.aiEval.action === "swap_drop" ? " 🔄교체" :
          this.aiEval.action === "shake" ? " 📳흔들기" :
          this.aiEval.action === "bomb" ? " 💣폭탄" : "";
        const warn = this.aiEval.dangerMove ? " ⚠️위험" : "";
        this.aiStatusText.textContent = `${prefix}${actTag} · 예측 +${this.aiEval.predictedFuturePts.toLocaleString()}점${warn}`;
        return;
      }
      if (this.ai && this.ai.ready) {
        const ep = this.ai.meta && this.ai.meta.episodes ? `${this.ai.meta.episodes}판 학습` : "학습 완료";
        this.aiStatusText.textContent = `🧠 2수+스킬 DL 준비 (${ep})`;
      }
    }

    stepAI(dt) {
      if (!this.ai || (!this.aiAuto && !this.aiHint) || this.paused || this.gameOver || this.bombMode) {
        return;
      }

      let maxSpd = 0;
      for (const o of this.orbs) {
        const s = Math.hypot(o.vx, o.vy);
        if (s > maxSpd) maxSpd = s;
      }
      const boardCalm = maxSpd < 145;

      // Hint mode: full 2-step lookahead + skill advice once board settles
      if (this.aiHint && !this.aiAuto) {
        this.aiHintCooldown = Math.max(0, this.aiHintCooldown - dt);
        if (this.aiPlanPending && this.dropCooldown <= 0.05 && (boardCalm || this.aiHintCooldown <= 0)) {
          this.aiEval = this.ai.chooseBestAction(this.orbs, this.currentTier, this.nextTier, {
            numSlots: 17,
            beamK: 4,
            lookaheadSlots: 9,
            skills: this.skills,
            allowSkills: true,
            lastWasSkill: this.aiLastWasSkill
          });
          this.aiPlanPending = false;
          this.aiHintCooldown = 0.55;
          this.updateAIStatusText();
        }
        return;
      }

      // Auto-play mode (2-Step Lookahead + Swap / Shake / Targeted Bomb!)
      if (this.aiAuto) {
        if (this.dropCooldown > 0) return;

        if (this.aiTargetX === null) {
          this.aiWaitTimer += dt;
          if (!boardCalm && this.aiWaitTimer < 0.72) return;

          const plan = this.ai.chooseBestAction(this.orbs, this.currentTier, this.nextTier, {
            numSlots: 17,
            beamK: 4,
            lookaheadSlots: 9,
            skills: this.skills,
            allowSkills: true,
            lastWasSkill: this.aiLastWasSkill
          });
          this.aiEval = plan;
          this.aiPlanPending = false;
          this.updateAIStatusText();

          if (plan.action === "shake" && this.skills.shake > 0) {
            this.aiLastWasSkill = true;
            this.useShake(plan.shakeDir);
            this.showToast("🤖 AI가 📳 흔들기 스킬을 사용했어요!");
            this.dropCooldown = 0.55;
            this.aiWaitTimer = 0;
            return;
          }

          if (plan.action === "bomb" && this.skills.bomb > 0 && plan.bombTargetIdx >= 0 && plan.bombTargetIdx < this.orbs.length) {
            this.aiLastWasSkill = true;
            this.detonateOrbAtIndex(plan.bombTargetIdx);
            this.showToast("🤖 AI가 💣 폭탄으로 방해 행성을 제거했어요!");
            this.dropCooldown = 0.5;
            this.aiWaitTimer = 0;
            return;
          }

          if (plan.action === "swap_drop" && this.skills.swap > 0) {
            this.useSwap();
          }

          this.aiLastWasSkill = false;
          this.aiTargetX = plan.bestX;
        }

        const diff = this.aiTargetX - this.aimX;
        const maxStep = 640 * dt;
        if (Math.abs(diff) <= maxStep + 1.5) {
          this.aimX = this.aiTargetX;
          this.clampAimX();
          this.dropCurrentOrb();
        } else {
          this.aimX += Math.sign(diff) * maxStep;
          this.clampAimX();
        }
      }
    }

    useSwap() {
      if (this.skills.swap <= 0 || this.paused || this.gameOver) return;
      this.skills.swap--;
      const tmp = this.currentTier;
      this.currentTier = this.nextTier;
      this.nextTier = tmp;
      this.clampAimX();
      this.aiEval = null;
      this.aiTargetX = null;
      this.aiPlanPending = true;
      this.sound.playClick();
      this.drawNextPreview();
      this.updateHUD();
      this.showToast("🔄 현재 행성과 다음 행성을 교체했어요!");
    }

    useShake(forcedDir = null) {
      if (this.skills.shake <= 0 || this.paused || this.gameOver || this.orbs.length === 0) return;
      this.skills.shake--;
      this.sound.playShake();
      this.vibrate([25, 25, 35]);

      const dir = forcedDir !== null ? (forcedDir >= 0 ? 1 : -1) : (Math.random() < 0.5 ? -1 : 1);
      for (let i = 0; i < this.orbs.length; i++) {
        const orb = this.orbs[i];
        orb.vx += dir * (200 + Math.random() * 80) + (Math.random() - 0.5) * 70;
        orb.vy -= 210 + Math.random() * 110;
        orb.angVel += (Math.random() - 0.5) * 8;
      }

      this.boardFrame.classList.remove("shaking");
      void this.boardFrame.offsetWidth;
      this.boardFrame.classList.add("shaking");
      setTimeout(() => this.boardFrame.classList.remove("shaking"), 460);

      this.screenShake = 8;
      this.aiPlanPending = true;
      this.updateHUD();
    }

    toggleBombMode() {
      if (this.bombMode) {
        this.setBombMode(false);
        return;
      }
      if (this.skills.bomb <= 0 || this.paused || this.gameOver || this.orbs.length === 0) return;
      this.sound.playClick();
      this.setBombMode(true);
    }

    setBombMode(active) {
      this.bombMode = active;
      this.bombBtn.classList.toggle("active", active);
      this.boardFrame.classList.toggle("bomb-mode", active);
      this.bombBanner.classList.toggle("hidden", !active);
    }

    tryBombAt(x, y) {
      let targetIdx = -1;
      let bestDist = Infinity;
      for (let i = 0; i < this.orbs.length; i++) {
        const o = this.orbs[i];
        const d = Math.hypot(o.x - x, o.y - y);
        if (d <= o.r + 14 && d < bestDist) {
          bestDist = d;
          targetIdx = i;
        }
      }
      if (targetIdx === -1) return;
      this.detonateOrbAtIndex(targetIdx);
    }

    detonateOrbAtIndex(targetIdx) {
      if (targetIdx < 0 || targetIdx >= this.orbs.length) return;
      const target = this.orbs.splice(targetIdx, 1)[0];
      this.skills.bomb = Math.max(0, this.skills.bomb - 1);
      this.setBombMode(false);
      this.sound.playBomb();
      this.vibrate([30, 20, 45]);

      this.spawnBurst(target.x, target.y, PLANETS[target.tier].glow, 24);
      this.shockwaves.push({ x: target.x, y: target.y, r: target.r * 0.5, maxR: target.r * 2.5, alpha: 0.95, color: "#f472b6" });
      this.floatTexts.push({ x: target.x, y: target.y, text: "💥 POP!", color: "#f9a8d4", life: 0.9, maxLife: 0.9, scale: 1.15 });
      this.screenShake = 9;

      for (const o of this.orbs) {
        const dx = o.x - target.x;
        const dy = o.y - target.y;
        const d = Math.hypot(dx, dy) || 1;
        if (d < 150) {
          const force = (1 - d / 150) * 260;
          o.vx += (dx / d) * force;
          o.vy += (dy / d) * force - 60;
        }
      }
      this.aiPlanPending = true;
      this.updateHUD();
    }

    // -----------------------------------------------------------------------
    // Scoring, Combos, Discovery & Refills
    // -----------------------------------------------------------------------
    addScore(points, x, y, labelOverride = null) {
      this.score += points;
      if (this.score > this.bestScores[this.mode]) {
        this.bestScores[this.mode] = this.score;
        localStorage.setItem(`1game_best_${this.mode}`, String(this.score));
      }

      // Automatic skill refills on milestones
      if (this.score >= this.nextRefill.swap) {
        this.nextRefill.swap += 1200;
        if (this.skills.swap < 5) {
          this.skills.swap++;
          this.showToast("✨ 점수 보너스! 🔄 교체 +1 충전");
        }
      }
      if (this.score >= this.nextRefill.bomb) {
        this.nextRefill.bomb += 1600;
        if (this.skills.bomb < 4) {
          this.skills.bomb++;
          this.showToast("✨ 점수 보너스! 💣 폭탄 +1 충전");
        }
      }
      if (this.score >= this.nextRefill.shake) {
        this.nextRefill.shake += 1800;
        if (this.skills.shake < 4) {
          this.skills.shake++;
          this.showToast("✨ 점수 보너스! 📳 흔들기 +1 충전");
        }
      }

      this.floatTexts.push({
        x,
        y: y - 10,
        text: labelOverride || `+${points}`,
        color: points >= 150 ? "#fde047" : "#e0f2fe",
        life: 0.95,
        maxLife: 0.95,
        scale: points >= 200 ? 1.25 : 1.0
      });

      this.updateHUD();
    }

    registerDiscovery(tier) {
      if (tier > this.highestTierThisRun) {
        this.highestTierThisRun = tier;
      }
      if (!this.discovered.has(tier)) {
        this.discovered.add(tier);
        localStorage.setItem("1game_discovered", JSON.stringify([...this.discovered]));
        this.buildEvolutionStrip(tier);
        this.showToast(`🌟 새로운 행성 발견: ${PLANETS[tier].name}!`);
      }
    }

    spawnBurst(x, y, color, count = 14) {
      for (let i = 0; i < count; i++) {
        const a = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.4;
        const speed = 70 + Math.random() * 190;
        this.particles.push({
          x,
          y,
          vx: Math.cos(a) * speed,
          vy: Math.sin(a) * speed - 30,
          r: 2 + Math.random() * 3.5,
          color: i % 3 === 0 ? "#ffffff" : color,
          life: 0.45 + Math.random() * 0.35,
          maxLife: 0.8
        });
      }
    }

    // -----------------------------------------------------------------------
    // Physics & Simulation Loop
    // -----------------------------------------------------------------------
    stepPhysics(dt) {
      // Keyboard aiming
      const moveSpeed = 290;
      if (this.keys.left) {
        this.aimX -= moveSpeed * dt;
        this.clampAimX();
      }
      if (this.keys.right) {
        this.aimX += moveSpeed * dt;
        this.clampAimX();
      }

      if (this.dropCooldown > 0) {
        this.dropCooldown = Math.max(0, this.dropCooldown - dt);
      }

      if (this.comboTimer > 0) {
        this.comboTimer -= dt;
        if (this.comboTimer <= 0) {
          this.combo = 0;
          this.comboBadge.classList.add("hidden");
        }
      }

      if (this.mode === "rush") {
        this.rushTime -= dt;
        if (this.rushTime <= 0) {
          this.rushTime = 0;
          this.triggerGameOver("timeup");
          return;
        }
        this.updateHUD();
      }

      const subDt = dt / SUBSTEPS;
      const pendingMerges = [];

      for (let step = 0; step < SUBSTEPS; step++) {
        // 1. Integrate velocities & positions
        for (const o of this.orbs) {
          if (o.merged) continue;
          o.vy += GRAVITY * subDt;
          o.x += o.vx * subDt;
          o.y += o.vy * subDt;
          o.angle += o.angVel * subDt;

          // Walls
          if (o.x - o.r < WALL) {
            o.x = WALL + o.r;
            if (o.vx < -40) o.vx = -o.vx * 0.25;
            else o.vx = 0;
          } else if (o.x + o.r > BOARD_W - WALL) {
            o.x = BOARD_W - WALL - o.r;
            if (o.vx > 40) o.vx = -o.vx * 0.25;
            else o.vx = 0;
          }

          // Floor
          if (o.y + o.r > BOARD_H - WALL) {
            o.y = BOARD_H - WALL - o.r;
            if (o.vy > 130 && step === 0) {
              o.scaleX = 1.12;
              o.scaleY = 0.88;
              this.sound.playBounce(Math.min(1, o.vy / 600));
            }
            if (o.vy > 35) o.vy = -o.vy * 0.18;
            else o.vy = 0;
            o.vx *= 0.94;
            o.angVel = o.vx / Math.max(12, o.r);
          }
        }

        // 2. Circle-circle collisions + merge detection
        const n = this.orbs.length;
        for (let i = 0; i < n; i++) {
          const a = this.orbs[i];
          if (a.merged) continue;
          for (let j = i + 1; j < n; j++) {
            const b = this.orbs[j];
            if (b.merged) continue;

            const dx = b.x - a.x;
            const dy = b.y - a.y;
            const minDist = a.r + b.r;
            const distSq = dx * dx + dy * dy;

            if (distSq < minDist * minDist) {
              // Same tier -> schedule merge!
              if (a.tier === b.tier) {
                a.merged = true;
                b.merged = true;
                pendingMerges.push([a, b]);
                continue;
              }

              const dist = Math.sqrt(distSq) || 0.001;
              const nx = dx / dist;
              const ny = dy / dist;
              const overlap = minDist - dist;

              const totalInvMass = 1 / a.mass + 1 / b.mass;
              const corr = (overlap / totalInvMass) * 0.85;
              a.x -= nx * corr * (1 / a.mass);
              a.y -= ny * corr * (1 / a.mass);
              b.x += nx * corr * (1 / b.mass);
              b.y += ny * corr * (1 / b.mass);

              const rvx = b.vx - a.vx;
              const rvy = b.vy - a.vy;
              const velAlongNormal = rvx * nx + rvy * ny;

              if (velAlongNormal < 0) {
                const restitution = velAlongNormal < -140 ? 0.18 : 0.04;
                const jImp = (-(1 + restitution) * velAlongNormal) / totalInvMass;
                const ix = jImp * nx;
                const iy = jImp * ny;

                a.vx -= ix / a.mass;
                a.vy -= iy / a.mass;
                b.vx += ix / b.mass;
                b.vy += iy / b.mass;

                // Tangential friction & spin
                const tx = -ny;
                const ty = nx;
                const vt = rvx * tx + rvy * ty;
                const friction = Math.max(-Math.abs(jImp) * 0.18, Math.min(Math.abs(jImp) * 0.18, -vt / totalInvMass * 0.12));
                a.vx -= (friction * tx) / a.mass;
                a.vy -= (friction * ty) / a.mass;
                b.vx += (friction * tx) / b.mass;
                b.vy += (friction * ty) / b.mass;

                a.angVel += (vt * 0.015) / a.r;
                b.angVel -= (vt * 0.015) / b.r;
              }
            }
          }
        }
      }

      // Apply gentle damping & spring animation
      for (const o of this.orbs) {
        if (o.merged) continue;
        o.age += dt;
        o.vx *= 0.996;
        o.vy *= 0.999;
        o.angVel *= 0.96;
        o.scaleX += (1 - o.scaleX) * Math.min(1, dt * 14);
        o.scaleY += (1 - o.scaleY) * Math.min(1, dt * 14);
        if (o.happyTimer > 0) o.happyTimer -= dt;
        o.blinkTimer -= dt;
        if (o.blinkTimer < -0.14) {
          o.blinkTimer = 2.2 + Math.random() * 4.2;
        }
      }

      // Process merges cleanly
      if (pendingMerges.length > 0) {
        this.orbs = this.orbs.filter((o) => !o.merged);
        for (const [a, b] of pendingMerges) {
          this.executeMerge(a, b);
        }
      }

      // Danger Line Check (Classic mode & Rush overflow protection)
      let anyInDanger = false;
      for (const o of this.orbs) {
        if (o.age > 1.15 && o.y - o.r < DANGER_Y) {
          anyInDanger = true;
          break;
        }
      }

      if (anyInDanger) {
        this.dangerTimer += dt;
        this.boardFrame.classList.add("danger-mode");
        this.dangerBanner.classList.remove("hidden");
        if (this.dangerTimer >= DANGER_LIMIT) {
          this.triggerGameOver("overflow");
          return;
        }
      } else {
        this.dangerTimer = Math.max(0, this.dangerTimer - dt * 2.4);
        if (this.dangerTimer <= 0.05) {
          this.boardFrame.classList.remove("danger-mode");
          this.dangerBanner.classList.add("hidden");
        }
      }

      // Particles, shockwaves, float texts
      for (const p of this.particles) {
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.vy += 320 * dt;
        p.life -= dt;
      }
      this.particles = this.particles.filter((p) => p.life > 0);

      for (const sw of this.shockwaves) {
        sw.r += (sw.maxR - sw.r) * Math.min(1, dt * 10);
        sw.alpha -= dt * 2.2;
      }
      this.shockwaves = this.shockwaves.filter((sw) => sw.alpha > 0);

      for (const ft of this.floatTexts) {
        ft.y -= 36 * dt;
        ft.life -= dt;
      }
      this.floatTexts = this.floatTexts.filter((ft) => ft.life > 0);

      if (this.screenShake > 0) {
        this.screenShake = Math.max(0, this.screenShake - dt * 28);
      }
    }

    executeMerge(a, b) {
      const mx = (a.x + b.x) * 0.5;
      const my = (a.y + b.y) * 0.5;

      this.combo++;
      this.comboTimer = 1.85;
      if (this.combo > this.maxComboThisRun) this.maxComboThisRun = this.combo;

      if (this.combo >= 2) {
        this.comboText.textContent = `${this.combo}x COMBO!`;
        this.comboBadge.classList.remove("hidden");
      }

      const comboMult = this.combo >= 2 ? 1 + (this.combo - 1) * (this.mode === "rush" ? 0.5 : 0.35) : 1;

      // SUPERNOVA: Two Sun Kings merge!
      if (a.tier === PLANETS.length - 1) {
        const bonus = Math.round(2500 * comboMult);
        this.addScore(bonus, mx, my, `☀️ SUPERNOVA +${bonus}!`);
        this.sound.playSupernova();
        this.vibrate([40, 30, 50, 30, 70]);
        this.spawnBurst(mx, my, "#fde047", 42);
        this.shockwaves.push({ x: mx, y: my, r: 20, maxR: 220, alpha: 1, color: "#fde047" });
        this.screenShake = 14;
        if (this.skills.bomb < 4) this.skills.bomb++;
        if (this.skills.shake < 4) this.skills.shake++;
        this.showToast("☀️ 초신성 슈퍼노바 발동! 폭탄 +1 & 흔들기 +1!");
        this.updateHUD();
        return;
      }

      const nextTier = a.tier + 1;
      const p = PLANETS[nextTier];
      const clampedX = Math.max(WALL + p.r, Math.min(BOARD_W - WALL - p.r, mx));
      const clampedY = Math.min(BOARD_H - WALL - p.r, my);

      this.orbs.push({
        id: this.nextOrbId++,
        tier: nextTier,
        x: clampedX,
        y: clampedY,
        vx: (a.vx + b.vx) * 0.35,
        vy: Math.min((a.vy + b.vy) * 0.35, -75),
        r: p.r,
        mass: p.r * p.r,
        angle: 0,
        angVel: (Math.random() - 0.5) * 2,
        age: 0.4,
        scaleX: 1.24,
        scaleY: 0.78,
        happyTimer: 1.3,
        blinkTimer: 2.5,
        merged: false
      });

      const pts = Math.round(p.pts * comboMult);
      this.addScore(pts, clampedX, clampedY);
      this.registerDiscovery(nextTier);
      this.sound.playMerge(nextTier, this.combo);
      this.vibrate(nextTier >= 6 ? [18, 20, 26] : 14);

      this.spawnBurst(clampedX, clampedY, p.glow, 12 + nextTier * 2);
      this.shockwaves.push({
        x: clampedX,
        y: clampedY,
        r: p.r * 0.5,
        maxR: p.r * 1.9,
        alpha: 0.8,
        color: p.glow
      });

      if (nextTier >= 5) {
        this.screenShake = Math.min(10, nextTier * 1.1);
      }

      // Rush Mode time bonus
      if (this.mode === "rush" && (nextTier >= 6 || this.combo >= 3)) {
        this.rushTime = Math.min(99, this.rushTime + 3);
        this.floatTexts.push({
          x: clampedX,
          y: clampedY - 30,
          text: "+3초!",
          color: "#38bdf8",
          life: 1.0,
          maxLife: 1.0,
          scale: 1.1
        });
      }
    }

    triggerGameOver(reason) {
      this.gameOver = true;
      this.setBombMode(false);
      this.sound.playGameOver();

      const isBest = this.score > 0 && this.score >= this.bestScores[this.mode];
      this.gameOverEmoji.textContent = reason === "timeup" ? "⏱️" : "🌌";
      this.gameOverTitle.textContent = reason === "timeup" ? "90초 러시 완료!" : "게임 오버";
      this.newBestTag.classList.toggle("hidden", !isBest);

      this.finalScoreEl.textContent = this.score.toLocaleString();
      this.finalComboEl.textContent = `${this.maxComboThisRun}x`;
      this.finalTierEl.textContent = PLANETS[this.highestTierThisRun].name;
      this.switchModeBtn.textContent = this.mode === "classic" ? "⚡ 90초 러시 해보기" : "🪐 클래식 모드 해보기";

      this.gameOverOverlay.classList.remove("hidden");
      this.updateHUD();
    }

    // -----------------------------------------------------------------------
    // Raycast Aim Landing Preview
    // -----------------------------------------------------------------------
    computeLandingY(x, r) {
      let landingY = BOARD_H - WALL - r;
      for (const o of this.orbs) {
        const dx = Math.abs(o.x - x);
        const sumR = r + o.r;
        if (dx < sumR) {
          const dy = Math.sqrt(sumR * sumR - dx * dx);
          const candidateY = o.y - dy;
          if (candidateY > DROP_Y && candidateY < landingY) {
            landingY = candidateY;
          }
        }
      }
      return landingY;
    }

    // -----------------------------------------------------------------------
    // Render
    // -----------------------------------------------------------------------
    render() {
      const ctx = this.ctx;
      ctx.save();
      ctx.clearRect(0, 0, BOARD_W, BOARD_H);

      if (this.screenShake > 0.2) {
        const sx = (Math.random() - 0.5) * this.screenShake;
        const sy = (Math.random() - 0.5) * this.screenShake;
        ctx.translate(sx, sy);
      }

      // Subtle grid glow inside container
      const bgGrad = ctx.createLinearGradient(0, 0, 0, BOARD_H);
      bgGrad.addColorStop(0, "rgba(25, 38, 86, 0.28)");
      bgGrad.addColorStop(1, "rgba(8, 12, 30, 0.1)");
      ctx.fillStyle = bgGrad;
      ctx.fillRect(WALL, DANGER_Y, BOARD_W - WALL * 2, BOARD_H - DANGER_Y - WALL);

      // Danger Line
      const dangerRatio = Math.min(1, this.dangerTimer / DANGER_LIMIT);
      ctx.save();
      ctx.setLineDash([7, 7]);
      ctx.lineWidth = dangerRatio > 0 ? 2.5 : 1.5;
      ctx.strokeStyle = dangerRatio > 0
        ? `rgba(251, 113, 133, ${0.55 + 0.45 * Math.sin(this.clock * 14)})`
        : "rgba(148, 163, 218, 0.28)";
      ctx.beginPath();
      ctx.moveTo(WALL, DANGER_Y);
      ctx.lineTo(BOARD_W - WALL, DANGER_Y);
      ctx.stroke();
      ctx.restore();

      // Danger Countdown Bar
      if (dangerRatio > 0.02) {
        ctx.fillStyle = "rgba(251, 113, 133, 0.85)";
        ctx.fillRect(WALL, DANGER_Y - 3, (BOARD_W - WALL * 2) * dangerRatio, 3);
      }

      // Deep Learning AI Value Heatmap & Recommended Drop Marker
      if ((this.aiAuto || this.aiHint) && this.aiEval && !this.gameOver && !this.bombMode) {
        const cands = this.aiEval.candidates;
        let minQ = Infinity;
        let maxQ = -Infinity;
        for (const c of cands) {
          if (c.q < minQ) minQ = c.q;
          if (c.q > maxQ) maxQ = c.q;
        }
        const span = Math.max(0.05, maxQ - minQ);
        const segW = (BOARD_W - WALL * 2) / cands.length;

        for (let i = 0; i < cands.length; i++) {
          const c = cands[i];
          const norm = Math.max(0, Math.min(1, (c.q - minQ) / span));
          const hue = c.gameOver ? 350 : Math.round(10 + norm * 165); // red -> gold -> cyan-green
          ctx.fillStyle = `hsla(${hue}, 92%, 58%, ${0.32 + norm * 0.55})`;
          const bx = c.x - segW * 0.45;
          const bh = 3 + norm * 6;
          ctx.fillRect(bx, WALL + 3, segW * 0.9, bh);
        }

        // Recommended Best X marker
        const bx = this.aiEval.bestX;
        const pulse = 0.7 + 0.3 * Math.sin(this.clock * 8);
        ctx.save();
        ctx.strokeStyle = `rgba(56, 189, 248, ${pulse})`;
        ctx.lineWidth = 2;
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        ctx.moveTo(bx, WALL + 12);
        ctx.lineTo(bx, DANGER_Y - 4);
        ctx.stroke();

        ctx.setLineDash([]);
        ctx.fillStyle = "#38bdf8";
        ctx.beginPath();
        ctx.moveTo(bx, WALL + 16);
        ctx.lineTo(bx - 6, WALL + 7);
        ctx.lineTo(bx + 6, WALL + 7);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      // Aim Laser Guide & Held Orb
      if (!this.gameOver && !this.bombMode) {
        const cur = PLANETS[this.currentTier];
        const landY = this.computeLandingY(this.aimX, cur.r);

        const beamGrad = ctx.createLinearGradient(0, DROP_Y, 0, landY);
        beamGrad.addColorStop(0, `${cur.glow}88`);
        beamGrad.addColorStop(1, `${cur.glow}11`);

        ctx.save();
        ctx.setLineDash([4, 6]);
        ctx.strokeStyle = beamGrad;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(this.aimX, DROP_Y + cur.r * 0.6);
        ctx.lineTo(this.aimX, landY);
        ctx.stroke();
        ctx.restore();

        // Ghost landing ring
        ctx.save();
        ctx.beginPath();
        ctx.arc(this.aimX, landY, cur.r, 0, Math.PI * 2);
        ctx.strokeStyle = `${cur.glow}45`;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();

        // Held Orb at top
        if (this.dropCooldown <= 0.12) {
          drawPlanet(ctx, this.aimX, DROP_Y, cur.r, this.currentTier, {
            time: this.clock,
            face: "normal"
          });
        }
      }

      // Shockwaves
      for (const sw of this.shockwaves) {
        ctx.save();
        ctx.globalAlpha = Math.max(0, sw.alpha);
        ctx.beginPath();
        ctx.arc(sw.x, sw.y, sw.r, 0, Math.PI * 2);
        ctx.strokeStyle = sw.color;
        ctx.lineWidth = 3;
        ctx.stroke();
        ctx.restore();
      }

      // Orbs
      for (const o of this.orbs) {
        let face = "normal";
        if (o.age > 1.15 && o.y - o.r < DANGER_Y) face = "nervous";
        else if (o.happyTimer > 0) face = "happy";
        else if (o.vy > 360) face = "surprised";
        else if (o.blinkTimer < 0) face = "blink";

        drawPlanet(ctx, o.x, o.y, o.r, o.tier, {
          angle: o.angle,
          scaleX: o.scaleX,
          scaleY: o.scaleY,
          face,
          time: this.clock
        });

        // Target ring in Bomb mode OR when AI Hint recommends bombing a specific orb
        const isAiBombHint = this.aiHint && !this.aiAuto && this.aiEval && this.aiEval.action === "bomb" && this.aiEval.bombTargetOrb === o;
        if (this.bombMode || isAiBombHint) {
          ctx.save();
          ctx.beginPath();
          ctx.arc(o.x, o.y, o.r + 4, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(244, 114, 182, ${0.65 + 0.35 * Math.sin(this.clock * 9)})`;
          ctx.lineWidth = isAiBombHint ? 3 : 2;
          ctx.setLineDash([5, 4]);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Particles
      for (const p of this.particles) {
        ctx.save();
        ctx.globalAlpha = Math.max(0, p.life / p.maxLife);
        ctx.fillStyle = p.color;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // Floating Score Texts
      for (const ft of this.floatTexts) {
        const alpha = Math.max(0, ft.life / ft.maxLife);
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.font = `900 ${Math.round(15 * ft.scale)}px "Pretendard", "Malgun Gothic", sans-serif`;
        ctx.textAlign = "center";
        ctx.fillStyle = "rgba(8, 12, 32, 0.7)";
        ctx.fillText(ft.text, ft.x + 1, ft.y + 2);
        ctx.fillStyle = ft.color;
        ctx.fillText(ft.text, ft.x, ft.y);
        ctx.restore();
      }

      // Inner Glass Wall Border
      ctx.strokeStyle = "rgba(125, 211, 252, 0.22)";
      ctx.lineWidth = 2;
      ctx.strokeRect(WALL, WALL, BOARD_W - WALL * 2, BOARD_H - WALL * 2);

      ctx.restore();
    }

    loop(now) {
      const dt = Math.min(0.033, Math.max(0.001, (now - this.lastFrame) / 1000));
      this.lastFrame = now;
      this.clock += dt;

      if (!this.paused && !this.gameOver) {
        this.stepPhysics(dt);
        this.stepAI(dt);
      }
      this.render();
      requestAnimationFrame((t) => this.loop(t));
    }
  }

  // =========================================================================
  // 6. EASY PWA APP INSTALLER CONTROLLER
  // =========================================================================
  class PWAInstaller {
    constructor(onToast) {
      this.onToast = onToast;
      this.deferredPrompt = null;
      this.installBtn = document.getElementById("installBtn");
      this.installBtnText = document.getElementById("installBtnText");
      this.installBanner = document.getElementById("installBanner");
      this.installBannerSub = document.getElementById("installBannerSub");
      this.bannerInstallBtn = document.getElementById("bannerInstallBtn");
      this.bannerDismissBtn = document.getElementById("bannerDismissBtn");
      this.installModal = document.getElementById("installModal");
      this.installModalBody = document.getElementById("installModalBody");
      this.copyUrlBtn = document.getElementById("copyUrlBtn");

      this.isStandalone =
        window.matchMedia("(display-mode: standalone)").matches ||
        window.navigator.standalone === true;

      this.init();
    }

    init() {
      // Register Service Worker & check for updates immediately
      if ("serviceWorker" in navigator) {
        window.addEventListener("load", () => {
          navigator.serviceWorker
            .register("./sw.js")
            .then((reg) => reg.update().catch(() => {}))
            .catch(() => {});
        });
      }

      if (this.isStandalone) {
        this.markInstalled();
      }

      // Capture native Chromium/Android/Edge install prompt
      window.addEventListener("beforeinstallprompt", (e) => {
        e.preventDefault();
        this.deferredPrompt = e;
        this.installBtn.classList.remove("installed");
        this.installBtnText.textContent = "앱 설치";
        if (!sessionStorage.getItem("1game_banner_dismissed") && !this.isStandalone) {
          this.installBannerSub.textContent = "원클릭으로 홈 화면·바탕화면에 바로 설치할 수 있어요!";
          this.installBanner.classList.remove("hidden");
        }
      });

      window.addEventListener("appinstalled", () => {
        this.deferredPrompt = null;
        this.markInstalled();
        this.installBanner.classList.add("hidden");
        this.installModal.classList.add("hidden");
        this.onToast("🎉 1GAME 앱 설치 완료! 이제 홈 화면에서 바로 실행하세요.");
      });

      // Show smart banner on iOS Safari too
      if (!this.isStandalone && this.isIOS() && !sessionStorage.getItem("1game_banner_dismissed")) {
        this.installBannerSub.textContent = "Safari 공유 버튼 → '홈 화면에 추가'로 앱처럼 즐기세요!";
        this.installBanner.classList.remove("hidden");
      }

      this.installBtn.addEventListener("click", () => this.triggerInstall());
      this.bannerInstallBtn.addEventListener("click", () => this.triggerInstall());
      this.bannerDismissBtn.addEventListener("click", () => {
        sessionStorage.setItem("1game_banner_dismissed", "1");
        this.installBanner.classList.add("hidden");
      });

      this.copyUrlBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(window.location.href);
          this.onToast("🔗 게임 주소를 복사했어요!");
        } catch (_) {
          this.onToast("주소창의 URL을 복사해 주세요.");
        }
      });
    }

    markInstalled() {
      this.isStandalone = true;
      this.installBtn.classList.add("installed");
      this.installBtnText.textContent = "설치됨 ✓";
      this.installBanner.classList.add("hidden");
    }

    isIOS() {
      return /iPhone|iPad|iPod/i.test(navigator.userAgent) ||
        (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
    }

    isAndroid() {
      return /Android/i.test(navigator.userAgent);
    }

    async triggerInstall() {
      if (this.isStandalone) {
        this.onToast("✅ 이미 1GAME 앱 모드로 실행 중이에요!");
        return;
      }

      if (this.deferredPrompt) {
        this.deferredPrompt.prompt();
        const choice = await this.deferredPrompt.userChoice;
        if (choice.outcome === "accepted") {
          this.onToast("📲 1GAME 앱을 설치하고 있어요...");
          this.installBanner.classList.add("hidden");
        }
        this.deferredPrompt = null;
        return;
      }

      this.openInstallGuide();
    }

    openInstallGuide() {
      let html = "";
      if (this.isIOS()) {
        html = `
          <div class="install-steps">
            <div class="install-step"><span class="step-num">1</span><div>하단 Safari 툴바의 <strong>공유 버튼(⬆️)</strong>을 눌러주세요.</div></div>
            <div class="install-step"><span class="step-num">2</span><div>메뉴를 아래로 내려 <strong>'홈 화면에 추가'</strong>를 선택하세요.</div></div>
            <div class="install-step"><span class="step-num">3</span><div>오른쪽 위 <strong>'추가'</strong>를 누르면 1GAME 앱 아이콘이 생성됩니다!</div></div>
          </div>
          <div class="install-note">💡 iOS에서는 Safari 브라우저에서 열어야 '홈 화면에 추가'를 사용할 수 있어요.</div>
        `;
      } else if (this.isAndroid()) {
        html = `
          <div class="install-steps">
            <div class="install-step"><span class="step-num">1</span><div>브라우저 오른쪽 상단 <strong>메뉴(⋮)</strong> 버튼을 눌러주세요.</div></div>
            <div class="install-step"><span class="step-num">2</span><div><strong>'앱 설치'</strong> 또는 <strong>'홈 화면에 추가'</strong>를 선택하세요.</div></div>
            <div class="install-step"><span class="step-num">3</span><div>설치 후 홈 화면의 <strong>1GAME 아이콘</strong>으로 오프라인에서도 바로 실행할 수 있어요!</div></div>
          </div>
        `;
      } else {
        html = `
          <div class="install-steps">
            <div class="install-step"><span class="step-num">1</span><div>Chrome / Edge 주소창 오른쪽의 <strong>앱 설치 아이콘(⊕ / 💻↓)</strong>을 클릭하세요.</div></div>
            <div class="install-step"><span class="step-num">2</span><div>또는 브라우저 메뉴(⋮) → <strong>'저장 및 공유' → '1GAME 설치'</strong>를 선택하세요.</div></div>
            <div class="install-step"><span class="step-num">3</span><div>바탕화면과 시작 메뉴에 <strong>1GAME 전용 앱</strong>으로 추가됩니다!</div></div>
          </div>
          <div class="install-note">💡 HTTPS 주소(예: GitHub Pages)에서 접속하면 버튼 클릭만으로 원클릭 설치 팝업이 바로 뜹니다.</div>
        `;
      }
      this.installModalBody.innerHTML = html;
      this.installModal.classList.remove("hidden");
    }
  }

  // =========================================================================
  // 7. BOOTSTRAP
  // =========================================================================
  initStarfield();
  const game = new StarMergeGame();
  new PWAInstaller((msg) => game.showToast(msg));
})();
