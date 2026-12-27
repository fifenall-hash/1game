/**
 * 1GAME Star Merge — Browser Deep Learning AI Engine
 * Exact JS mirror of ai/physics.c + ai/model.py (StarMergeValueNet ResMLP).
 * Zero external dependencies; runs 100% offline inside the PWA.
 */
(() => {
  "use strict";

  const BOARD_W = 360;
  const BOARD_H = 520;
  const WALL = 8;
  const DROP_Y = 50;
  const DANGER_Y = 108;
  const GRAVITY = 1520;
  const SUBSTEPS = 8;
  const NUM_TIERS = 11;
  const FEAT_DIM = 92;

  const PLANET_R = [15, 20, 26, 32, 39, 47, 55, 64, 73, 83, 94];
  const PLANET_PTS = [2, 6, 14, 28, 52, 90, 150, 240, 380, 600, 1000];

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function silu(x) {
    return x / (1 + Math.exp(-x));
  }

  function packLinear(layer) {
    const outDim = layer.w.length;
    const inDim = layer.w[0].length;
    const w = new Float32Array(outDim * inDim);
    for (let o = 0; o < outDim; o++) {
      const row = layer.w[o];
      const base = o * inDim;
      for (let i = 0; i < inDim; i++) {
        w[base + i] = row[i];
      }
    }
    return {
      outDim,
      inDim,
      w,
      b: Float32Array.from(layer.b)
    };
  }

  function packLN(layer) {
    return {
      w: Float32Array.from(layer.w),
      b: Float32Array.from(layer.b)
    };
  }

  function linearForward(inp, layer, out) {
    const { outDim, inDim, w, b } = layer;
    for (let o = 0; o < outDim; o++) {
      let sum = b[o];
      const base = o * inDim;
      for (let i = 0; i < inDim; i++) {
        sum += w[base + i] * inp[i];
      }
      out[o] = sum;
    }
  }

  function layerNormInPlace(vec, ln, applySilu) {
    const n = vec.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += vec[i];
    mean /= n;

    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const d = vec[i] - mean;
      varSum += d * d;
    }
    const invStd = 1 / Math.sqrt(varSum / n + 1e-5);
    const { w, b } = ln;
    for (let i = 0; i < n; i++) {
      const v = (vec[i] - mean) * invStd * w[i] + b[i];
      vec[i] = applySilu ? silu(v) : v;
    }
  }

  // Exact mirror of ai/physics.c -> extract_features (92 dims)
  function extractFeatures(orbs, nextTier, outFeat) {
    outFeat.fill(0);
    const count = orbs.length;

    const colTop = new Float32Array(8).fill(BOARD_H - WALL);
    const colTopTier = new Float32Array(8);
    const gridMax = new Float32Array(16);
    const tierCounts = new Int32Array(NUM_TIERS);

    const innerW = BOARD_W - 2 * WALL;
    const playH = BOARD_H - WALL - DANGER_Y;

    let minTop = BOARD_H - WALL;
    let secondTop = BOARD_H - WALL;
    let totalArea = 0;
    let totalPts = 0;
    let comXNum = 0;
    let comWSum = 0;
    let highestTier = 0;
    let secondHighestTier = 0;
    let maxOrbX = BOARD_W * 0.5;
    let anyDanger = 0;
    let dangerPressure = 0;

    const exposed = new Uint8Array(count);
    for (let i = 0; i < count; i++) {
      exposed[i] = 1;
      const ri = PLANET_R[orbs[i].tier];
      for (let j = 0; j < count; j++) {
        if (i === j) continue;
        if (orbs[j].y < orbs[i].y - ri * 0.35) {
          const rj = PLANET_R[orbs[j].tier];
          if (Math.abs(orbs[j].x - orbs[i].x) < (ri + rj) * 0.72) {
            exposed[i] = 0;
            break;
          }
        }
      }
    }

    let exposedSmallMatches = 0;
    let nextMatchExposed = 0;

    for (let i = 0; i < count; i++) {
      const t = clamp(orbs[i].tier, 0, NUM_TIERS - 1);
      const r = PLANET_R[t];
      const x = orbs[i].x;
      const y = orbs[i].y;
      const top = y - r;

      tierCounts[t]++;
      const area = Math.PI * r * r;
      totalArea += area;
      totalPts += PLANET_PTS[t];
      comXNum += x * area;
      comWSum += area;

      if (top < minTop) {
        secondTop = minTop;
        minTop = top;
      } else if (top < secondTop) {
        secondTop = top;
      }

      if (t > highestTier) {
        secondHighestTier = highestTier;
        highestTier = t;
        maxOrbX = x;
      } else if (t > secondHighestTier) {
        secondHighestTier = t;
      }

      if (top < DANGER_Y) {
        anyDanger = 1;
        const over = (DANGER_Y - top) / 60;
        if (over > dangerPressure) dangerPressure = over;
      }

      if (exposed[i] && t <= 4) exposedSmallMatches++;
      if (exposed[i] && t === nextTier) nextMatchExposed = 1;

      const c0 = clamp(Math.floor(((x - r - WALL) / innerW) * 8), 0, 7);
      const c1 = clamp(Math.floor(((x + r - WALL) / innerW) * 8), 0, 7);
      for (let c = c0; c <= c1; c++) {
        if (top < colTop[c]) {
          colTop[c] = top;
          colTopTier[c] = (t + 1) / NUM_TIERS;
        }
      }

      const gx = clamp(Math.floor(((x - WALL) / innerW) * 4), 0, 3);
      const gy = clamp(Math.floor(((y - DANGER_Y) / playH) * 4), 0, 3);
      const tnorm = (t + 1) / NUM_TIERS;
      if (tnorm > gridMax[gy * 4 + gx]) gridMax[gy * 4 + gx] = tnorm;
    }

    let sameNear = 0;
    let adjNear = 0;
    let adjChainVal = 0;
    let buriedCount = 0;
    let buriedWeight = 0;
    let monoGood = 0;
    let monoPairs = 0;
    let sameAnywhere = 0;
    let maxChainTier = 0;

    for (let i = 0; i < count; i++) {
      const ti = orbs[i].tier;
      const ri = PLANET_R[ti];
      for (let j = i + 1; j < count; j++) {
        const tj = orbs[j].tier;
        const rj = PLANET_R[tj];
        if (ti === tj) sameAnywhere++;

        const dx = orbs[j].x - orbs[i].x;
        const dy = orbs[j].y - orbs[i].y;
        const dist = Math.hypot(dx, dy);
        const touchDist = ri + rj + 20;

        if (dist < touchDist) {
          if (ti === tj) {
            sameNear++;
          } else if (Math.abs(ti - tj) === 1) {
            adjNear++;
            const mt = ti < tj ? ti : tj;
            adjChainVal += Math.pow(mt + 1, 1.4);
            if (mt + 1 > maxChainTier) maxChainTier = mt + 1;
          }

          if (Math.abs(dx) < (ri + rj) * 0.78) {
            monoPairs++;
            if ((ti > tj && orbs[i].y > orbs[j].y) || (tj > ti && orbs[j].y > orbs[i].y)) {
              monoGood += 1;
            } else if (ti !== tj) {
              buriedCount++;
              buriedWeight += Math.abs(ti - tj) / 10;
            }
          }
        }
      }
    }

    let idx = 0;
    let bumpiness = 0;
    let hMean = 0;
    const hVals = new Float32Array(8);
    for (let i = 0; i < 8; i++) {
      const h = clamp(1 - colTop[i] / (BOARD_H - WALL), 0, 1);
      hVals[i] = h;
      hMean += h;
      outFeat[idx++] = h;
      if (i > 0) bumpiness += Math.abs(h - hVals[i - 1]);
    }
    hMean /= 8;
    let hVar = 0;
    for (let i = 0; i < 8; i++) {
      const d = hVals[i] - hMean;
      hVar += d * d;
    }
    hVar = Math.sqrt(hVar / 8);

    for (let i = 0; i < 8; i++) outFeat[idx++] = colTopTier[i];
    for (let i = 0; i < 16; i++) outFeat[idx++] = gridMax[i];
    for (let t = 0; t < NUM_TIERS; t++) outFeat[idx++] = clamp(tierCounts[t] / 6, 0, 1);
    for (let t = 0; t < 5; t++) outFeat[idx++] = nextTier === t ? 1 : 0;

    outFeat[idx++] = clamp(sameNear / 6, 0, 1);
    outFeat[idx++] = clamp(adjNear / 10, 0, 1);
    outFeat[idx++] = clamp(adjChainVal / 60, 0, 1);
    outFeat[idx++] = nextMatchExposed;
    outFeat[idx++] = clamp(buriedCount / 10, 0, 1);
    outFeat[idx++] = clamp(buriedWeight / 4, 0, 1);
    outFeat[idx++] = monoPairs > 0 ? monoGood / monoPairs : 1;
    outFeat[idx++] = comWSum > 0 ? clamp(comXNum / comWSum / BOARD_W, 0, 1) : 0.5;
    outFeat[idx++] = clamp(hVar * 3, 0, 1);
    outFeat[idx++] = clamp(1 - minTop / (BOARD_H - WALL), 0, 1);
    outFeat[idx++] = clamp(1 - secondTop / (BOARD_H - WALL), 0, 1);
    outFeat[idx++] = clamp((BOARD_H - WALL - minTop) / (BOARD_H - WALL - DANGER_Y), 0, 1.3);

    const used = new Uint8Array(count);
    for (let k = 0; k < 5; k++) {
      let best = -1;
      for (let i = 0; i < count; i++) {
        if (used[i]) continue;
        if (
          best === -1 ||
          orbs[i].tier > orbs[best].tier ||
          (orbs[i].tier === orbs[best].tier && orbs[i].y > orbs[best].y)
        ) {
          best = i;
        }
      }
      if (best !== -1) {
        used[best] = 1;
        outFeat[idx++] = clamp(orbs[best].x / BOARD_W, 0, 1);
        outFeat[idx++] = clamp(orbs[best].y / BOARD_H, 0, 1);
        outFeat[idx++] = (orbs[best].tier + 1) / NUM_TIERS;
        outFeat[idx++] = exposed[best];
      } else {
        outFeat[idx++] = 0.5;
        outFeat[idx++] = 1;
        outFeat[idx++] = 0;
        outFeat[idx++] = 0;
      }
    }

    const boardArea = innerW * playH;
    outFeat[idx++] = clamp(count / 40, 0, 1);
    outFeat[idx++] = clamp(totalArea / boardArea, 0, 1.2);
    outFeat[idx++] = highestTier / 10;
    outFeat[idx++] = secondHighestTier / 10;
    outFeat[idx++] = clamp(sameAnywhere / 12, 0, 1);
    outFeat[idx++] = clamp(bumpiness / 3, 0, 1);
    outFeat[idx++] = Math.abs(maxOrbX / BOARD_W - 0.5) * 2;
    outFeat[idx++] = clamp(exposedSmallMatches / 8, 0, 1);
    outFeat[idx++] = maxChainTier / 10;
    outFeat[idx++] = clamp(Math.log(1 + totalPts) / 9, 0, 1.2);
    outFeat[idx++] = anyDanger;
    outFeat[idx++] = clamp(dangerPressure, 0, 1.5);
  }

  // Exact mirror of ai/physics.c -> simulate_drop
  function simulateDrop(inOrbs, dropTier, dropX, maxFrames = 96) {
    const orbs = inOrbs.map((o) => ({
      x: o.x,
      y: o.y,
      vx: o.vx || 0,
      vy: o.vy || 0,
      tier: o.tier,
      merged: false
    }));

    const dr = PLANET_R[dropTier];
    const cx = clamp(dropX, WALL + dr + 2, BOARD_W - WALL - dr - 2);
    orbs.push({ x: cx, y: DROP_Y, vx: 0, vy: 55, tier: dropTier, merged: false });

    const dt = 1 / 60;
    const subDt = dt / SUBSTEPS;

    let totalReward = 0;
    let combo = 0;
    let settleStreak = 0;

    for (let frame = 0; frame < maxFrames; frame++) {
      const n = orbs.length;
      for (let i = 0; i < n; i++) orbs[i].merged = false;
      const pending = [];

      for (let step = 0; step < SUBSTEPS; step++) {
        for (let i = 0; i < n; i++) {
          const o = orbs[i];
          if (o.merged) continue;
          const r = PLANET_R[o.tier];
          o.vy += GRAVITY * subDt;
          o.x += o.vx * subDt;
          o.y += o.vy * subDt;

          if (o.x - r < WALL) {
            o.x = WALL + r;
            o.vx = o.vx < -40 ? -o.vx * 0.25 : 0;
          } else if (o.x + r > BOARD_W - WALL) {
            o.x = BOARD_W - WALL - r;
            o.vx = o.vx > 40 ? -o.vx * 0.25 : 0;
          }

          if (o.y + r > BOARD_H - WALL) {
            o.y = BOARD_H - WALL - r;
            o.vy = o.vy > 35 ? -o.vy * 0.18 : 0;
            o.vx *= 0.94;
          }
        }

        for (let i = 0; i < n; i++) {
          const a = orbs[i];
          if (a.merged) continue;
          const ri = PLANET_R[a.tier];
          const invMi = 1 / (ri * ri);
          for (let j = i + 1; j < n; j++) {
            const b = orbs[j];
            if (b.merged) continue;
            const rj = PLANET_R[b.tier];
            const dx = b.x - a.x;
            const dy = b.y - a.y;
            const minD = ri + rj;
            const d2 = dx * dx + dy * dy;

            if (d2 < minD * minD) {
              if (a.tier === b.tier) {
                a.merged = true;
                b.merged = true;
                pending.push([a, b]);
                continue;
              }
              const dist = Math.sqrt(d2) || 0.001;
              const nx = dx / dist;
              const ny = dy / dist;
              const overlap = minD - dist;
              const invMj = 1 / (rj * rj);
              const totalInv = invMi + invMj;
              const corr = (overlap / totalInv) * 0.85;
              a.x -= nx * corr * invMi;
              a.y -= ny * corr * invMi;
              b.x += nx * corr * invMj;
              b.y += ny * corr * invMj;

              const rvx = b.vx - a.vx;
              const rvy = b.vy - a.vy;
              const vn = rvx * nx + rvy * ny;
              if (vn < 0) {
                const rest = vn < -140 ? 0.18 : 0.04;
                const jimp = (-(1 + rest) * vn) / totalInv;
                const ix = jimp * nx;
                const iy = jimp * ny;
                a.vx -= ix * invMi;
                a.vy -= iy * invMi;
                b.vx += ix * invMj;
                b.vy += iy * invMj;

                const tx = -ny;
                const ty = nx;
                const vt = rvx * tx + rvy * ty;
                const maxF = Math.abs(jimp) * 0.18;
                const fr = clamp((-vt / totalInv) * 0.12, -maxF, maxF);
                a.vx -= fr * tx * invMi;
                a.vy -= fr * ty * invMi;
                b.vx += fr * tx * invMj;
                b.vy += fr * ty * invMj;
              }
            }
          }
        }
      }

      let maxSpd2 = 0;
      for (let i = 0; i < n; i++) {
        const o = orbs[i];
        if (o.merged) continue;
        o.vx *= 0.996;
        o.vy *= 0.999;
        const s2 = o.vx * o.vx + o.vy * o.vy;
        if (s2 > maxSpd2) maxSpd2 = s2;
      }

      if (pending.length > 0) {
        let write = 0;
        for (let i = 0; i < orbs.length; i++) {
          if (!orbs[i].merged) orbs[write++] = orbs[i];
        }
        orbs.length = write;

        for (const [a, b] of pending) {
          const mx = 0.5 * (a.x + b.x);
          const my = 0.5 * (a.y + b.y);
          combo++;
          const mult = combo >= 2 ? 1 + (combo - 1) * 0.35 : 1;
          if (a.tier === NUM_TIERS - 1) {
            totalReward += Math.round(2500 * mult);
          } else {
            const nt = a.tier + 1;
            const nr = PLANET_R[nt];
            orbs.push({
              x: clamp(mx, WALL + nr, BOARD_W - WALL - nr),
              y: Math.min(BOARD_H - WALL - nr, my),
              vx: (a.vx + b.vx) * 0.35,
              vy: Math.min((a.vy + b.vy) * 0.35, -75),
              tier: nt,
              merged: false
            });
            totalReward += Math.round(PLANET_PTS[nt] * mult);
          }
        }
        settleStreak = 0;
      } else if (frame >= 20 && maxSpd2 < 225) {
        settleStreak++;
        if (settleStreak >= 4) break;
      } else {
        settleStreak = 0;
      }
    }

    let gameOver = 0;
    for (let i = 0; i < orbs.length; i++) {
      if (orbs[i].y - PLANET_R[orbs[i].tier] < DANGER_Y) {
        gameOver = 1;
        break;
      }
    }

    return { orbs, reward: totalReward, gameOver };
  }

  class StarMergeAI {
    constructor() {
      this.ready = false;
      this.loading = false;
      this.meta = {};
      this.rewardScale = 500;
      this.gamma = 0.985;
      this.deathPenalty = 2.5;
      this.layers = null;

      this.featBuf = new Float32Array(FEAT_DIM);
      this.h1Buf = null;
      this.r1Buf = null;
      this.r2Buf = null;
      this.h2Buf = null;
      this.outBuf = new Float32Array(1);
    }

    async load(url = "./ai-weights.json") {
      if (this.ready || this.loading) return this.ready;
      this.loading = true;
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        this.rewardScale = data.reward_scale || 500;
        this.gamma = data.gamma || 0.985;
        this.deathPenalty = data.death_penalty || 2.5;
        this.meta = data.meta || {};

        const L = data.layers;
        this.layers = {
          in_proj: packLinear(L.in_proj),
          in_ln: packLN(L.in_ln),
          res1: packLinear(L.res1),
          res1_ln: packLN(L.res1_ln),
          res2: packLinear(L.res2),
          res2_ln: packLN(L.res2_ln),
          fc2: packLinear(L.fc2),
          fc2_ln: packLN(L.fc2_ln),
          head: packLinear(L.head)
        };

        this.h1Buf = new Float32Array(data.h1);
        this.r1Buf = new Float32Array(data.h1);
        this.r2Buf = new Float32Array(data.h1);
        this.h2Buf = new Float32Array(data.h2);

        this.ready = true;
        return true;
      } catch (err) {
        console.warn("[1GAME AI] Failed to load ai-weights.json:", err);
        return false;
      } finally {
        this.loading = false;
      }
    }

    predictValue(feat) {
      const L = this.layers;
      const h1 = this.h1Buf;
      const r1 = this.r1Buf;
      const r2 = this.r2Buf;
      const h2 = this.h2Buf;

      linearForward(feat, L.in_proj, h1);
      layerNormInPlace(h1, L.in_ln, true);

      linearForward(h1, L.res1, r1);
      layerNormInPlace(r1, L.res1_ln, true);

      linearForward(r1, L.res2, r2);
      layerNormInPlace(r2, L.res2_ln, false);

      for (let i = 0; i < h1.length; i++) {
        h1[i] = silu(h1[i] + r2[i]);
      }

      linearForward(h1, L.fc2, h2);
      layerNormInPlace(h2, L.fc2_ln, true);

      linearForward(h2, L.head, this.outBuf);
      return this.outBuf[0];
    }

    /**
     * Evaluate K candidate X positions using physics lookahead + Deep Value Network.
     * Returns { bestX, bestQ, predictedFuturePts, candidates: [{ x, q, reward, gameOver }] }
     */
    chooseBestMove(orbs, currentTier, nextTier, numSlots = 19) {
      const r = PLANET_R[currentTier];
      const lo = WALL + r + 2;
      const hi = BOARD_W - WALL - r - 2;
      const candidates = [];

      let bestIdx = 0;
      let bestQ = -Infinity;

      for (let k = 0; k < numSlots; k++) {
        const x = numSlots === 1 ? (lo + hi) * 0.5 : lo + ((hi - lo) * k) / (numSlots - 1);
        const sim = simulateDrop(orbs, currentTier, x, 92);

        let v = 0;
        if (this.ready && !sim.gameOver) {
          extractFeatures(sim.orbs, nextTier, this.featBuf);
          v = this.predictValue(this.featBuf);
        }

        const q = sim.reward / this.rewardScale + this.gamma * (1 - sim.gameOver) * v - sim.gameOver * this.deathPenalty;
        candidates.push({ x, q, reward: sim.reward, value: v, gameOver: sim.gameOver });

        if (q > bestQ) {
          bestQ = q;
          bestIdx = k;
        }
      }

      const best = candidates[bestIdx];
      return {
        bestX: best.x,
        bestQ: best.q,
        predictedFuturePts: Math.max(0, Math.round(best.value * this.rewardScale + best.reward)),
        immediateReward: best.reward,
        dangerMove: best.gameOver === 1,
        candidates
      };
    }
  }

  window.StarMergeAI = StarMergeAI;
})();
