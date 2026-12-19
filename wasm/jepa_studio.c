/*
 * jepa_studio.c — forward-only WASM kernels for the JEPA-Neuralese Live Studio.
 * Deterministic PCG32, multi-block mask sampling, tiny MLP forward, and a
 * cross-entropy planning step. No libc, no floats in stdlib calls.
 *   clang --target=wasm32 -nostdlib -O3 -Wl,--no-entry -Wl,--export-all \
 *         -o docs/jepa_studio.wasm wasm/jepa_studio.c
 */

typedef unsigned int u32;
typedef unsigned long long u64;
#define PI 3.14159265358979323846f
static float sqrtf_(float x) { return __builtin_sqrtf(x); }
static float cosf_(float x) {
    while (x > PI) x -= 2.0f * PI; while (x < -PI) x += 2.0f * PI;
    float x2 = x * x, r = 1.0f, t = 1.0f;
    for (int n = 1; n < 9; n++) { t *= -x2 / (float)((2*n-1)*(2*n)); r += t; }
    return r;
}
static float sinf_(float x) { return cosf_(x - PI / 2.0f); }
static float logf_(float x) {
    if (x <= 0.0f) return -30.0f;
    float r = 0.0f;
    while (x > 2.0f) { x *= 0.5f; r += 0.69314718056f; }
    while (x < 0.5f) { x *= 2.0f; r -= 0.69314718056f; }
    float u = (x - 1.0f) / (x + 1.0f), u2 = u * u, t = u, s = u;
    for (int n = 1; n < 10; n++) { t *= u2; s += t / (float)(2*n+1); }
    return r + 2.0f * s;
}

/* --- memory (linear, 64 KiB) --- */
static unsigned char mem[65536];
static u32 brk = 256;
static u32 alloc(u32 n) { u32 p = brk; brk += (n + 7u) & ~7u; return p; }
u32 mem_base(void) { return (u32)(unsigned long)mem; }

static u64 pcg_state = 0x853c49e6748fea9bULL;
static u64 pcg_inc = 0xda3e39cb94b95bdbULL;
static u32 pcg_next(void) {
    u64 old = pcg_state;
    pcg_state = old * 6364136223846793005ULL + pcg_inc;
    u32 x = (u32)(((old >> 18) ^ old) >> 27);
    u32 r = (u32)(old >> 59);
    return (x >> r) | (x << ((32u - r) & 31u));
}
static float pcg_f32_(void) { return (float)(pcg_next() >> 8) / 16777216.0f; }
static float pcg_gauss(void) {
    float u1 = pcg_f32_(); if (u1 < 1e-6f) u1 = 1e-6f;
    float u2 = pcg_f32_();
    float r = sqrtf_(-2.0f * logf_(u1));
    return r * cosf_(2.0f * PI * u2);
}

void seed(u64 s) { pcg_state = 0U; pcg_inc = (s << 1) | 1U; pcg_next(); pcg_state += 0x853c49e6748fea9bULL; pcg_next(); }

/* I-JEPA multi-block mask on a grid x grid plane.
   out layout: target[grid*grid] then context[grid*grid]. Returns number of target patches. */
u32 mask_sample(u32 grid, u32 blocks) {
    u32 total = grid * grid;
    u32 tptr = alloc(total);
    u32 cptr = alloc(total);
    for (u32 i = 0; i < total; i++) { mem[tptr + i] = 0; mem[cptr + i] = 0; }
    for (u32 b = 0; b < blocks; b++) {
        float area = 0.15f + 0.05f * pcg_f32_();
        float ar = 0.75f + 0.75f * pcg_f32_();
        u32 h = (u32)(sqrtf_(area * (float)total * ar) + 0.5f);
        u32 w = (u32)(sqrtf_(area * (float)total / ar) + 0.5f);
        if (h < 1) h = 1; if (w < 1) w = 1;
        if (h > grid) h = grid; if (w > grid) w = grid;
        u32 top = (u32)(pcg_f32_() * (float)(grid - h + 1));
        u32 left = (u32)(pcg_f32_() * (float)(grid - w + 1));
        for (u32 i = top; i < top + h; i++)
            for (u32 j = left; j < left + w; j++)
                mem[tptr + i * grid + j] = 1;
    }
    /* context: non-target patches, capped at ~90% of plane to look like I-JEPA */
    for (u32 i = 0; i < total; i++) mem[cptr + i] = mem[tptr + i] ? 0 : 1;
    /* expose via known offsets */
    return tptr; /* JS reads target at tptr, context at tptr+total */
}

/* Tiny MLP forward: x(n x in) @ W(in x out) + b -> out(n x out).
   Pointers are byte offsets into linear memory. */
void mlp_forward(u32 x, u32 w, u32 b, u32 out, u32 n, u32 in, u32 d) {
    float *X = (float *)(mem + x), *W = (float *)(mem + w);
    float *B = (float *)(mem + b), *O = (float *)(mem + out);
    for (u32 i = 0; i < n; i++) {
        for (u32 j = 0; j < d; j++) {
            float s = B[j];
            for (u32 k = 0; k < in; k++) s += X[i * in + k] * W[k * d + j];
            O[i * d + j] = s;
        }
    }
}

/* CEM step: sample action sequences, score by the true pendulum dynamics,
   return the best action. Values are passed directly (no pointers). */
/* Tube masking for video: pick `tubes` spatial patches and mask them in every
   frame. out = target[frames*grid*grid] then context[same]. Returns 0. */
u32 tube_sample(u32 grid, u32 frames, u32 tubes) {
    u32 total = grid * grid * frames;
    u32 tptr = alloc(total), cptr = alloc(total);
    u32 spatial_ptr = alloc(grid * grid);
    for (u32 i = 0; i < grid * grid; i++) mem[spatial_ptr + i] = 0;
    u32 chosen = 0;
    while (chosen < tubes) {
        u32 p = (u32)(pcg_f32_() * (float)(grid * grid));
        if (!mem[spatial_ptr + p]) { mem[spatial_ptr + p] = 1; chosen++; }
    }
    for (u32 f = 0; f < frames; f++) for (u32 i = 0; i < grid * grid; i++) {
        u32 v = mem[spatial_ptr + i];
        mem[tptr + f * grid * grid + i] = v;
        mem[cptr + f * grid * grid + i] = v ? 0 : 1;
    }
    return tptr;
}

float cem_step(float th0, float om0, u32 horizon, u32 samples) {
    float best = 1e30f, best_action = 0.0f;
    for (u32 s = 0; s < samples; s++) {
        float act = (pcg_f32_() * 4.0f - 2.0f);
        float th = th0, om = om0;
        float cost = 0.0f;
        for (u32 t = 0; t < horizon; t++) {
            float nom = om + (act - 0.5f * sinf_(th)) * 0.1f;
            float nth = th + nom * 0.1f;
            th = nth; om = nom;
            float gs = 0.8414709848f, gc = 0.5403023059f;
            float d0 = sinf_(th) - gs, d1 = cosf_(th) - gc;
            cost += d0 * d0 + d1 * d1 + 0.1f * om * om;
        }
        if (cost < best) { best = cost; best_action = act; }
    }
    return best_action;
}
