#include <math.h>
#include <string.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#define BOARD_W 360.0f
#define BOARD_H 520.0f
#define WALL 8.0f
#define DROP_Y 50.0f
#define DANGER_Y 108.0f
#define GRAVITY 1520.0f
#define SUBSTEPS 8
#define MAX_ORBS 96
#define NUM_TIERS 11
#define FEAT_DIM 92
#define MAX_BOMB_TARGETS 6
#define SKILL_SLOTS (2 + MAX_BOMB_TARGETS)

static const float PLANET_R[NUM_TIERS] = {
    15.0f, 20.0f, 26.0f, 32.0f, 39.0f, 47.0f, 55.0f, 64.0f, 73.0f, 83.0f, 94.0f
};

static const float PLANET_PTS[NUM_TIERS] = {
    2.0f, 6.0f, 14.0f, 28.0f, 52.0f, 90.0f, 150.0f, 240.0f, 380.0f, 600.0f, 1000.0f
};

static const float SPAWN_PRIOR[5] = { 0.30f, 0.26f, 0.22f, 0.15f, 0.07f };

typedef struct {
    float x;
    float y;
    float vx;
    float vy;
    int tier;
} Orb;

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

EXPORT int get_feat_dim(void) {
    return FEAT_DIM;
}

EXPORT int get_skill_slots(void) {
    return SKILL_SLOTS;
}

EXPORT void extract_features(const Orb* orbs, int count, int next_tier, float* feat) {
    memset(feat, 0, sizeof(float) * FEAT_DIM);

    float col_top[8];
    float col_top_tier[8];
    float grid_max[16];
    int tier_counts[NUM_TIERS];

    for (int i = 0; i < 8; i++) {
        col_top[i] = BOARD_H - WALL;
        col_top_tier[i] = 0.0f;
    }
    for (int i = 0; i < 16; i++) grid_max[i] = 0.0f;
    for (int i = 0; i < NUM_TIERS; i++) tier_counts[i] = 0;

    float inner_w = BOARD_W - 2.0f * WALL;
    float play_h = (BOARD_H - WALL) - DANGER_Y;

    float min_top = BOARD_H - WALL;
    float second_top = BOARD_H - WALL;
    float total_area = 0.0f;
    float total_pts = 0.0f;
    float com_x_num = 0.0f;
    float com_w_sum = 0.0f;
    int highest_tier = 0;
    int second_highest_tier = 0;
    float max_orb_x = BOARD_W * 0.5f;
    int any_danger = 0;
    float danger_pressure = 0.0f;

    int exposed[MAX_ORBS];
    for (int i = 0; i < count; i++) {
        exposed[i] = 1;
        float ri = PLANET_R[orbs[i].tier];
        for (int j = 0; j < count; j++) {
            if (i == j) continue;
            if (orbs[j].y < orbs[i].y - ri * 0.35f) {
                float rj = PLANET_R[orbs[j].tier];
                if (fabsf(orbs[j].x - orbs[i].x) < (ri + rj) * 0.72f) {
                    exposed[i] = 0;
                    break;
                }
            }
        }
    }

    int exposed_small_matches = 0;
    float next_match_exposed = 0.0f;

    for (int i = 0; i < count; i++) {
        int t = orbs[i].tier;
        if (t < 0) t = 0;
        if (t >= NUM_TIERS) t = NUM_TIERS - 1;
        float r = PLANET_R[t];
        float x = orbs[i].x;
        float y = orbs[i].y;
        float top = y - r;

        tier_counts[t]++;
        float area = 3.14159265f * r * r;
        total_area += area;
        total_pts += PLANET_PTS[t];
        com_x_num += x * area;
        com_w_sum += area;

        if (top < min_top) {
            second_top = min_top;
            min_top = top;
        } else if (top < second_top) {
            second_top = top;
        }

        if (t > highest_tier) {
            second_highest_tier = highest_tier;
            highest_tier = t;
            max_orb_x = x;
        } else if (t > second_highest_tier) {
            second_highest_tier = t;
        }

        if (top < DANGER_Y) {
            any_danger = 1;
            float over = (DANGER_Y - top) / 60.0f;
            if (over > danger_pressure) danger_pressure = over;
        }

        if (exposed[i] && t <= 4) exposed_small_matches++;
        if (exposed[i]) {
            if (next_tier >= 0) {
                if (t == next_tier) next_match_exposed = 1.0f;
            } else if (t < 5) {
                next_match_exposed += SPAWN_PRIOR[t];
            }
        }

        int c0 = (int)floorf(((x - r - WALL) / inner_w) * 8.0f);
        int c1 = (int)floorf(((x + r - WALL) / inner_w) * 8.0f);
        if (c0 < 0) c0 = 0;
        if (c1 > 7) c1 = 7;
        for (int c = c0; c <= c1; c++) {
            if (top < col_top[c]) {
                col_top[c] = top;
                col_top_tier[c] = (float)(t + 1) / (float)NUM_TIERS;
            }
        }

        int gx = (int)floorf(((x - WALL) / inner_w) * 4.0f);
        int gy = (int)floorf(((y - DANGER_Y) / play_h) * 4.0f);
        if (gx < 0) gx = 0;
        if (gx > 3) gx = 3;
        if (gy < 0) gy = 0;
        if (gy > 3) gy = 3;
        float tnorm = (float)(t + 1) / (float)NUM_TIERS;
        if (tnorm > grid_max[gy * 4 + gx]) {
            grid_max[gy * 4 + gx] = tnorm;
        }
    }
    if (next_match_exposed > 1.0f) next_match_exposed = 1.0f;

    int same_near = 0;
    int adj_near = 0;
    float adj_chain_val = 0.0f;
    int buried_count = 0;
    float buried_weight = 0.0f;
    float mono_good = 0.0f;
    int mono_pairs = 0;
    int same_anywhere = 0;
    float max_chain_tier = 0.0f;

    for (int i = 0; i < count; i++) {
        int ti = orbs[i].tier;
        float ri = PLANET_R[ti];
        for (int j = i + 1; j < count; j++) {
            int tj = orbs[j].tier;
            float rj = PLANET_R[tj];
            if (ti == tj) same_anywhere++;

            float dx = orbs[j].x - orbs[i].x;
            float dy = orbs[j].y - orbs[i].y;
            float dist = sqrtf(dx * dx + dy * dy);
            float touch_dist = ri + rj + 20.0f;

            if (dist < touch_dist) {
                if (ti == tj) {
                    same_near++;
                } else if (abs(ti - tj) == 1) {
                    adj_near++;
                    int mt = ti < tj ? ti : tj;
                    adj_chain_val += powf((float)(mt + 1), 1.4f);
                    if ((float)(mt + 1) > max_chain_tier) max_chain_tier = (float)(mt + 1);
                }

                if (fabsf(dx) < (ri + rj) * 0.78f) {
                    mono_pairs++;
                    if ((ti > tj && orbs[i].y > orbs[j].y) || (tj > ti && orbs[j].y > orbs[i].y)) {
                        mono_good += 1.0f;
                    } else if (ti != tj) {
                        buried_count++;
                        buried_weight += (float)abs(ti - tj) / 10.0f;
                    }
                }
            }
        }
    }

    int idx = 0;
    float bumpiness = 0.0f;
    float h_mean = 0.0f;
    float h_vals[8];
    for (int i = 0; i < 8; i++) {
        float h = clampf(1.0f - (col_top[i] / (BOARD_H - WALL)), 0.0f, 1.0f);
        h_vals[i] = h;
        h_mean += h;
        feat[idx++] = h;
        if (i > 0) bumpiness += fabsf(h - h_vals[i - 1]);
    }
    h_mean /= 8.0f;
    float h_var = 0.0f;
    for (int i = 0; i < 8; i++) {
        float d = h_vals[i] - h_mean;
        h_var += d * d;
    }
    h_var = sqrtf(h_var / 8.0f);

    for (int i = 0; i < 8; i++) feat[idx++] = col_top_tier[i];
    for (int i = 0; i < 16; i++) feat[idx++] = grid_max[i];
    for (int t = 0; t < NUM_TIERS; t++) {
        feat[idx++] = clampf((float)tier_counts[t] / 6.0f, 0.0f, 1.0f);
    }

    // Next orb one-hot (or exact prior distribution when next_tier < 0 in 2-step lookahead)
    if (next_tier >= 0) {
        for (int t = 0; t < 5; t++) feat[idx++] = (next_tier == t) ? 1.0f : 0.0f;
    } else {
        for (int t = 0; t < 5; t++) feat[idx++] = SPAWN_PRIOR[t];
    }

    feat[idx++] = clampf((float)same_near / 6.0f, 0.0f, 1.0f);
    feat[idx++] = clampf((float)adj_near / 10.0f, 0.0f, 1.0f);
    feat[idx++] = clampf(adj_chain_val / 60.0f, 0.0f, 1.0f);
    feat[idx++] = next_match_exposed;
    feat[idx++] = clampf((float)buried_count / 10.0f, 0.0f, 1.0f);
    feat[idx++] = clampf(buried_weight / 4.0f, 0.0f, 1.0f);
    feat[idx++] = mono_pairs > 0 ? (mono_good / (float)mono_pairs) : 1.0f;
    feat[idx++] = com_w_sum > 0.0f ? clampf((com_x_num / com_w_sum) / BOARD_W, 0.0f, 1.0f) : 0.5f;
    feat[idx++] = clampf(h_var * 3.0f, 0.0f, 1.0f);
    feat[idx++] = clampf(1.0f - (min_top / (BOARD_H - WALL)), 0.0f, 1.0f);
    feat[idx++] = clampf(1.0f - (second_top / (BOARD_H - WALL)), 0.0f, 1.0f);
    feat[idx++] = clampf((BOARD_H - WALL - min_top) / (BOARD_H - WALL - DANGER_Y), 0.0f, 1.3f);

    int used[MAX_ORBS];
    memset(used, 0, sizeof(used));
    for (int k = 0; k < 5; k++) {
        int best = -1;
        for (int i = 0; i < count; i++) {
            if (used[i]) continue;
            if (best == -1 || orbs[i].tier > orbs[best].tier ||
                (orbs[i].tier == orbs[best].tier && orbs[i].y > orbs[best].y)) {
                best = i;
            }
        }
        if (best != -1) {
            used[best] = 1;
            feat[idx++] = clampf(orbs[best].x / BOARD_W, 0.0f, 1.0f);
            feat[idx++] = clampf(orbs[best].y / BOARD_H, 0.0f, 1.0f);
            feat[idx++] = (float)(orbs[best].tier + 1) / (float)NUM_TIERS;
            feat[idx++] = (float)exposed[best];
        } else {
            feat[idx++] = 0.5f;
            feat[idx++] = 1.0f;
            feat[idx++] = 0.0f;
            feat[idx++] = 0.0f;
        }
    }

    float board_area = inner_w * play_h;
    feat[idx++] = clampf((float)count / 40.0f, 0.0f, 1.0f);
    feat[idx++] = clampf(total_area / board_area, 0.0f, 1.2f);
    feat[idx++] = (float)highest_tier / 10.0f;
    feat[idx++] = (float)second_highest_tier / 10.0f;
    feat[idx++] = clampf((float)same_anywhere / 12.0f, 0.0f, 1.0f);
    feat[idx++] = clampf(bumpiness / 3.0f, 0.0f, 1.0f);
    feat[idx++] = fabsf((max_orb_x / BOARD_W) - 0.5f) * 2.0f;
    feat[idx++] = clampf((float)exposed_small_matches / 8.0f, 0.0f, 1.0f);
    feat[idx++] = max_chain_tier / 10.0f;
    feat[idx++] = clampf(logf(1.0f + total_pts) / 9.0f, 0.0f, 1.2f);
    feat[idx++] = (float)any_danger;
    feat[idx++] = clampf(danger_pressure, 0.0f, 1.5f);
}

static void settle_physics(
    Orb* orbs,
    int* io_count,
    int max_frames,
    float* out_reward,
    int* out_merges,
    int* out_max_tier,
    int* out_supernovas,
    int* out_game_over
) {
    int count = *io_count;
    int merged[MAX_ORBS];
    int pending_a[MAX_ORBS];
    int pending_b[MAX_ORBS];

    const float dt = 1.0f / 60.0f;
    const float sub_dt = dt / (float)SUBSTEPS;

    float total_reward = 0.0f;
    int total_merges = 0;
    int max_tier = 0;
    int supernovas = 0;
    int combo = 0;
    int settle_streak = 0;

    for (int i = 0; i < count; i++) {
        if (orbs[i].tier > max_tier) max_tier = orbs[i].tier;
    }

    for (int frame = 0; frame < max_frames; frame++) {
        memset(merged, 0, sizeof(int) * count);
        int pending_count = 0;

        for (int step = 0; step < SUBSTEPS; step++) {
            for (int i = 0; i < count; i++) {
                if (merged[i]) continue;
                float r = PLANET_R[orbs[i].tier];
                orbs[i].vy += GRAVITY * sub_dt;
                orbs[i].x += orbs[i].vx * sub_dt;
                orbs[i].y += orbs[i].vy * sub_dt;

                if (orbs[i].x - r < WALL) {
                    orbs[i].x = WALL + r;
                    orbs[i].vx = (orbs[i].vx < -40.0f) ? (-orbs[i].vx * 0.25f) : 0.0f;
                } else if (orbs[i].x + r > BOARD_W - WALL) {
                    orbs[i].x = BOARD_W - WALL - r;
                    orbs[i].vx = (orbs[i].vx > 40.0f) ? (-orbs[i].vx * 0.25f) : 0.0f;
                }

                if (orbs[i].y + r > BOARD_H - WALL) {
                    orbs[i].y = BOARD_H - WALL - r;
                    orbs[i].vy = (orbs[i].vy > 35.0f) ? (-orbs[i].vy * 0.18f) : 0.0f;
                    orbs[i].vx *= 0.94f;
                }
            }

            for (int i = 0; i < count; i++) {
                if (merged[i]) continue;
                float ri = PLANET_R[orbs[i].tier];
                float inv_mi = 1.0f / (ri * ri);
                for (int j = i + 1; j < count; j++) {
                    if (merged[j]) continue;
                    float rj = PLANET_R[orbs[j].tier];
                    float dx = orbs[j].x - orbs[i].x;
                    float dy = orbs[j].y - orbs[i].y;
                    float min_d = ri + rj;
                    float d2 = dx * dx + dy * dy;

                    if (d2 < min_d * min_d) {
                        if (orbs[i].tier == orbs[j].tier) {
                            merged[i] = 1;
                            merged[j] = 1;
                            if (pending_count < MAX_ORBS) {
                                pending_a[pending_count] = i;
                                pending_b[pending_count] = j;
                                pending_count++;
                            }
                            continue;
                        }

                        float dist = sqrtf(d2);
                        if (dist < 0.001f) dist = 0.001f;
                        float nx = dx / dist;
                        float ny = dy / dist;
                        float overlap = min_d - dist;

                        float inv_mj = 1.0f / (rj * rj);
                        float total_inv = inv_mi + inv_mj;
                        float corr = (overlap / total_inv) * 0.85f;
                        orbs[i].x -= nx * corr * inv_mi;
                        orbs[i].y -= ny * corr * inv_mi;
                        orbs[j].x += nx * corr * inv_mj;
                        orbs[j].y += ny * corr * inv_mj;

                        float rvx = orbs[j].vx - orbs[i].vx;
                        float rvy = orbs[j].vy - orbs[i].vy;
                        float vn = rvx * nx + rvy * ny;

                        if (vn < 0.0f) {
                            float rest = (vn < -140.0f) ? 0.18f : 0.04f;
                            float jimp = (-(1.0f + rest) * vn) / total_inv;
                            float ix = jimp * nx;
                            float iy = jimp * ny;
                            orbs[i].vx -= ix * inv_mi;
                            orbs[i].vy -= iy * inv_mi;
                            orbs[j].vx += ix * inv_mj;
                            orbs[j].vy += iy * inv_mj;

                            float tx = -ny;
                            float ty = nx;
                            float vt = rvx * tx + rvy * ty;
                            float max_f = fabsf(jimp) * 0.18f;
                            float fr = clampf((-vt / total_inv) * 0.12f, -max_f, max_f);
                            orbs[i].vx -= fr * tx * inv_mi;
                            orbs[i].vy -= fr * ty * inv_mi;
                            orbs[j].vx += fr * tx * inv_mj;
                            orbs[j].vy += fr * ty * inv_mj;
                        }
                    }
                }
            }
        }

        float max_spd2 = 0.0f;
        for (int i = 0; i < count; i++) {
            if (merged[i]) continue;
            orbs[i].vx *= 0.996f;
            orbs[i].vy *= 0.999f;
            float s2 = orbs[i].vx * orbs[i].vx + orbs[i].vy * orbs[i].vy;
            if (s2 > max_spd2) max_spd2 = s2;
        }

        if (pending_count > 0) {
            Orb next_orbs[MAX_ORBS];
            int next_count = 0;
            for (int i = 0; i < count; i++) {
                if (!merged[i]) next_orbs[next_count++] = orbs[i];
            }

            for (int m = 0; m < pending_count; m++) {
                Orb a = orbs[pending_a[m]];
                Orb b = orbs[pending_b[m]];
                float mx = 0.5f * (a.x + b.x);
                float my = 0.5f * (a.y + b.y);

                combo++;
                total_merges++;
                float mult = (combo >= 2) ? (1.0f + (float)(combo - 1) * 0.35f) : 1.0f;

                if (a.tier == NUM_TIERS - 1) {
                    total_reward += roundf(2500.0f * mult);
                    supernovas++;
                    max_tier = NUM_TIERS - 1;
                } else if (next_count < MAX_ORBS) {
                    int nt = a.tier + 1;
                    float nr = PLANET_R[nt];
                    Orb c;
                    c.tier = nt;
                    c.x = clampf(mx, WALL + nr, BOARD_W - WALL - nr);
                    c.y = fminf(BOARD_H - WALL - nr, my);
                    c.vx = (a.vx + b.vx) * 0.35f;
                    float avg_vy = (a.vy + b.vy) * 0.35f;
                    c.vy = avg_vy < -75.0f ? avg_vy : -75.0f;
                    next_orbs[next_count++] = c;
                    total_reward += roundf(PLANET_PTS[nt] * mult);
                    if (nt > max_tier) max_tier = nt;
                }
            }

            memcpy(orbs, next_orbs, sizeof(Orb) * next_count);
            count = next_count;
            settle_streak = 0;
        } else if (frame >= 18 && max_spd2 < 225.0f) {
            settle_streak++;
            if (settle_streak >= 4) break;
        } else {
            settle_streak = 0;
        }
    }

    int game_over = 0;
    for (int i = 0; i < count; i++) {
        if (orbs[i].y - PLANET_R[orbs[i].tier] < DANGER_Y) {
            game_over = 1;
            break;
        }
    }

    *io_count = count;
    *out_reward = total_reward;
    *out_merges = total_merges;
    *out_max_tier = max_tier;
    *out_supernovas = supernovas;
    *out_game_over = game_over;
}

EXPORT void simulate_drop(
    const Orb* in_orbs,
    int in_count,
    int drop_tier,
    float drop_x,
    int max_frames,
    Orb* out_orbs,
    int* out_count,
    float* out_reward,
    int* out_merges,
    int* out_max_tier,
    int* out_supernovas,
    int* out_game_over
) {
    Orb orbs[MAX_ORBS];
    int count = in_count < (MAX_ORBS - 1) ? in_count : (MAX_ORBS - 1);
    if (count > 0) memcpy(orbs, in_orbs, sizeof(Orb) * count);

    if (drop_tier < 0) drop_tier = 0;
    if (drop_tier >= NUM_TIERS) drop_tier = NUM_TIERS - 1;
    float dr = PLANET_R[drop_tier];
    float cx = clampf(drop_x, WALL + dr + 2.0f, BOARD_W - WALL - dr - 2.0f);

    orbs[count].x = cx;
    orbs[count].y = DROP_Y;
    orbs[count].vx = 0.0f;
    orbs[count].vy = 55.0f;
    orbs[count].tier = drop_tier;
    count++;

    settle_physics(orbs, &count, max_frames, out_reward, out_merges, out_max_tier, out_supernovas, out_game_over);
    if (count > 0) memcpy(out_orbs, orbs, sizeof(Orb) * count);
    *out_count = count;
}

EXPORT void simulate_shake(
    const Orb* in_orbs,
    int in_count,
    int dir,
    int max_frames,
    Orb* out_orbs,
    int* out_count,
    float* out_reward,
    int* out_merges,
    int* out_max_tier,
    int* out_supernovas,
    int* out_game_over
) {
    Orb orbs[MAX_ORBS];
    int count = in_count < MAX_ORBS ? in_count : MAX_ORBS;
    if (count > 0) memcpy(orbs, in_orbs, sizeof(Orb) * count);
    float fdir = (dir >= 0) ? 1.0f : -1.0f;

    for (int i = 0; i < count; i++) {
        // Mirrors game.js useShake() impulse deterministically
        float jitter = (((i * 37) % 11) - 5) * 8.0f;
        orbs[i].vx += fdir * 230.0f + jitter;
        orbs[i].vy -= 245.0f + (((i * 23) % 7) * 14.0f);
    }

    settle_physics(orbs, &count, max_frames, out_reward, out_merges, out_max_tier, out_supernovas, out_game_over);
    if (count > 0) memcpy(out_orbs, orbs, sizeof(Orb) * count);
    *out_count = count;
}

EXPORT void simulate_bomb(
    const Orb* in_orbs,
    int in_count,
    int target_idx,
    int max_frames,
    Orb* out_orbs,
    int* out_count,
    float* out_reward,
    int* out_merges,
    int* out_max_tier,
    int* out_supernovas,
    int* out_game_over
) {
    Orb orbs[MAX_ORBS];
    int count = 0;
    if (in_count <= 0 || target_idx < 0 || target_idx >= in_count) {
        *out_count = in_count;
        if (in_count > 0) memcpy(out_orbs, in_orbs, sizeof(Orb) * in_count);
        *out_reward = 0.0f;
        *out_merges = 0;
        *out_max_tier = 0;
        *out_supernovas = 0;
        *out_game_over = 0;
        return;
    }

    float tx = in_orbs[target_idx].x;
    float ty = in_orbs[target_idx].y;

    for (int i = 0; i < in_count && count < MAX_ORBS; i++) {
        if (i == target_idx) continue;
        Orb o = in_orbs[i];
        float dx = o.x - tx;
        float dy = o.y - ty;
        float d = sqrtf(dx * dx + dy * dy);
        if (d < 1.0f) d = 1.0f;
        if (d < 150.0f) {
            float force = (1.0f - d / 150.0f) * 260.0f;
            o.vx += (dx / d) * force;
            o.vy += (dy / d) * force - 60.0f;
        }
        orbs[count++] = o;
    }

    settle_physics(orbs, &count, max_frames, out_reward, out_merges, out_max_tier, out_supernovas, out_game_over);
    if (count > 0) memcpy(out_orbs, orbs, sizeof(Orb) * count);
    *out_count = count;
}

EXPORT int select_bomb_targets(const Orb* orbs, int count, int* out_indices, int max_targets) {
    if (count <= 0 || max_targets <= 0) return 0;
    float priority[MAX_ORBS];
    int picked[MAX_ORBS];
    memset(picked, 0, sizeof(picked));

    for (int i = 0; i < count; i++) {
        float ri = PLANET_R[orbs[i].tier];
        float top = orbs[i].y - ri;
        // High priority for orbs near/above danger line
        float p = (BOARD_H - top) / BOARD_H * 2.2f;
        if (top < DANGER_Y + 45.0f) p += 3.0f;

        // Priority for buried small orbs or blockers sitting between larger orbs
        int buried_by = 0;
        int blocking_pair = 0;
        for (int j = 0; j < count; j++) {
            if (i == j) continue;
            float rj = PLANET_R[orbs[j].tier];
            float dx = fabsf(orbs[j].x - orbs[i].x);
            if (orbs[j].y < orbs[i].y && dx < (ri + rj) * 0.8f && orbs[j].tier > orbs[i].tier) {
                buried_by += (orbs[j].tier - orbs[i].tier);
            }
        }
        // Check if orb i sits between two same-tier larger orbs
        for (int j = 0; j < count && !blocking_pair; j++) {
            if (j == i || orbs[j].tier <= orbs[i].tier) continue;
            for (int k = j + 1; k < count; k++) {
                if (k == i || orbs[k].tier != orbs[j].tier) continue;
                float mx = 0.5f * (orbs[j].x + orbs[k].x);
                float my = 0.5f * (orbs[j].y + orbs[k].y);
                float d = hypotf(orbs[i].x - mx, orbs[i].y - my);
                if (d < PLANET_R[orbs[j].tier] + ri + 16.0f) {
                    blocking_pair = 1;
                    break;
                }
            }
        }

        p += buried_by * 0.35f + blocking_pair * 2.5f;
        // Slightly prefer popping smaller orbs unless near danger line
        p -= orbs[i].tier * 0.14f;
        priority[i] = p;
    }

    int k_out = 0;
    while (k_out < max_targets && k_out < count) {
        int best = -1;
        for (int i = 0; i < count; i++) {
            if (picked[i]) continue;
            if (best == -1 || priority[i] > priority[best]) best = i;
        }
        if (best == -1) break;
        picked[best] = 1;
        out_indices[k_out++] = best;
    }
    return k_out;
}

/*
 * OpenMP-parallel batch drop evaluator across B boards x num_slots candidates.
 * Optionally outputs afterstate orbs (if out_orbs != NULL) for 2-step lookahead!
 */
EXPORT void evaluate_batch_omp(
    const Orb* in_boards,      // [B * MAX_ORBS]
    const int* in_counts,      // [B]
    const int* drop_tiers,     // [B]
    const int* next_tiers,     // [B] (-1 uses prior distribution)
    int num_boards,
    int num_slots,
    int max_frames,
    Orb* out_boards,           // [B * num_slots * MAX_ORBS] or NULL
    int* out_counts,           // [B * num_slots] or NULL
    float* out_features,       // [B * num_slots * FEAT_DIM]
    float* out_rewards,        // [B * num_slots]
    int* out_game_overs        // [B * num_slots]
) {
    int total = num_boards * num_slots;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int task = 0; task < total; task++) {
        int b = task / num_slots;
        int s = task % num_slots;

        int dtier = drop_tiers[b];
        float r = PLANET_R[dtier];
        float lo = WALL + r + 2.0f;
        float hi = BOARD_W - WALL - r - 2.0f;
        float x = (num_slots == 1) ? 0.5f * (lo + hi) : (lo + (hi - lo) * ((float)s / (float)(num_slots - 1)));

        Orb tmp_orbs[MAX_ORBS];
        int out_cnt = 0;
        float reward = 0.0f;
        int merges = 0, max_tier = 0, supernovas = 0, go = 0;

        simulate_drop(
            in_boards + b * MAX_ORBS, in_counts[b],
            dtier, x, max_frames,
            tmp_orbs, &out_cnt, &reward, &merges, &max_tier, &supernovas, &go
        );

        extract_features(tmp_orbs, out_cnt, next_tiers[b], out_features + task * FEAT_DIM);
        out_rewards[task] = reward;
        out_game_overs[task] = go;

        if (out_boards != NULL && out_counts != NULL) {
            if (out_cnt > 0) {
                memcpy(out_boards + task * MAX_ORBS, tmp_orbs, sizeof(Orb) * out_cnt);
            }
            out_counts[task] = out_cnt;
        }
    }
}

/*
 * OpenMP-parallel skill evaluator across B boards x SKILL_SLOTS (2 shakes + 6 bombs).
 * Slot 0: Shake left (-1), Slot 1: Shake right (+1), Slots 2..7: Top-6 Bomb targets.
 */
EXPORT void evaluate_skills_batch_omp(
    const Orb* in_boards,      // [B * MAX_ORBS]
    const int* in_counts,      // [B]
    const int* current_tiers,  // [B] (after shake/bomb, current_tier is still next to drop!)
    const int* can_shake,      // [B]
    const int* can_bomb,       // [B]
    int num_boards,
    int max_frames,
    float* out_features,       // [B * SKILL_SLOTS * FEAT_DIM]
    float* out_rewards,        // [B * SKILL_SLOTS]
    int* out_game_overs,       // [B * SKILL_SLOTS]
    int* out_valid,            // [B * SKILL_SLOTS]
    int* out_param             // [B * SKILL_SLOTS] (dir for shake, target_idx for bomb)
) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < num_boards; b++) {
        const Orb* board = in_boards + b * MAX_ORBS;
        int cnt = in_counts[b];
        int ctier = current_tiers[b];
        int base = b * SKILL_SLOTS;

        for (int s = 0; s < SKILL_SLOTS; s++) {
            out_valid[base + s] = 0;
            out_rewards[base + s] = 0.0f;
            out_game_overs[base + s] = 1;
            out_param[base + s] = -1;
        }

        if (cnt <= 0) continue;

        // Slots 0..1: Shake (-1 and +1)
        if (can_shake[b]) {
            int dirs[2] = { -1, 1 };
            for (int d = 0; d < 2; d++) {
                Orb tmp[MAX_ORBS];
                int oc = 0, merges = 0, mt = 0, sup = 0, go = 0;
                float rew = 0.0f;
                simulate_shake(board, cnt, dirs[d], max_frames, tmp, &oc, &rew, &merges, &mt, &sup, &go);
                extract_features(tmp, oc, ctier, out_features + (base + d) * FEAT_DIM);
                out_rewards[base + d] = rew;
                out_game_overs[base + d] = go;
                out_valid[base + d] = 1;
                out_param[base + d] = dirs[d];
            }
        }

        // Slots 2..7: Top-6 Bomb targets
        if (can_bomb[b]) {
            int targets[MAX_BOMB_TARGETS];
            int nt = select_bomb_targets(board, cnt, targets, MAX_BOMB_TARGETS);
            for (int t = 0; t < nt; t++) {
                int slot = base + 2 + t;
                Orb tmp[MAX_ORBS];
                int oc = 0, merges = 0, mt = 0, sup = 0, go = 0;
                float rew = 0.0f;
                simulate_bomb(board, cnt, targets[t], max_frames, tmp, &oc, &rew, &merges, &mt, &sup, &go);
                extract_features(tmp, oc, ctier, out_features + slot * FEAT_DIM);
                out_rewards[slot] = rew;
                out_game_overs[slot] = go;
                out_valid[slot] = 1;
                out_param[slot] = targets[t];
            }
        }
    }
}
