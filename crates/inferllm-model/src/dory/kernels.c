// The gated delta products of Dory 2.0 for CUDA, HIP and OpenCL, after the macros of forja's custom
// kernels. `kernels.rs` says what each one computes, and has the same in WGSL.
#ifdef __OPENCL_VERSION__
#define SHARED __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#else
#define SHARED __shared__
#define SYNC __syncthreads()
#endif
#define UNROLL _Pragma("unroll")

FN float silu(float x) { return x / (1.0f + F(exp)(-x)); }

// Four sums, so that a product does not wait for the one before.
FN float four(const float* s) { return (s[0] + s[1]) + (s[2] + s[3]); }

// What a product keeps of a sequence: the matrices of the heads, [heads, dk, dv], and the last inputs of the convolution,
// [taps - 1, channels]. A row of these inputs has the values, the keys and the queries, which come apart. The outputs have the
// same, and then what the heads answer, [time, heads * dv]. `fixed` has dt and a, [heads] each, and the convolution, [channels, taps].
#define SIZES \
    idx time = PARAM(0), heads = PARAM(1), of_keys = PARAM(2), m = PARAM(3), dk = PARAM(4), dv = PARAM(5), before = PARAM(6) - 1; \
    idx nv = m * heads * dv, nk = m * of_keys * dk, n = nv + nk + of_keys * dk, memory = heads * dk * dv; \
    GLOBAL const float* a = fixed + heads; \
    GLOBAL const float* w = a + heads; \
    GLOBAL const float* rows = kept + memory;
#define INPUTS GLOBAL const float* kept, GLOBAL const float* v, GLOBAL const float* k, GLOBAL const float* q, GLOBAL const float* fixed
// Channel c of row r, which counts from the first one that is kept.
FN float input(GLOBAL const float* rows, GLOBAL const float* v, GLOBAL const float* k, GLOBAL const float* q, idx r, idx c, idx before,
               idx n, idx nv, idx nk) {
    if (r < before) return rows[r * n + c];
    r -= before;
    if (c < nv) return v[r * nv + c];
    c -= nv;
    return c < nk ? k[r * nk + c] : q[r * (n - nv - nk) + c - nk];
}
#define INPUT(r, c) input(rows, v, k, q, r, c, before, n, nv, nk)
// The SiLU of the convolution of channel c for token t.
#define MIXED(y, t, c) { \
    idx c_ = c; \
    float y_ = 0.0f; \
    for (idx u_ = 0; u_ <= before; u_++) y_ = FMA(INPUT(t + u_, c_), w[c_ * (before + 1) + u_], y_); \
    y = silu(y_); }
// What a head keeps of its matrix: e^(a log(1 + e^x)), without overflow.
FN float kept_part(float x, float a) {
    return F(exp)(((x > 0.0f ? x : 0.0f) + F(log1p)(F(exp)(-F(fabs)(x)))) * a);
}

// Values of a key at most.
#define KEY 64
#define EACH(u) UNROLL for (idx u = 0; u < KEY; u++)

// Values that the keys of the heads of a group have at most.
#define KEYS 1024
// PARAM: tokens, heads, heads of the keys, corrections, dk, dv, taps. For a few tokens.
// An item keeps a column of the matrix of a head in its registers. Those of a group share out the keys of its heads.
KERNEL dory_step(GLOBAL float* o, INPUTS, GLOBAL const float* alpha, GLOBAL const float* beta, Params p) {
    SHARED float keys[KEYS];
    SIZES
    idx l = LOCAL_ID, first = GROUP_ID * GROUP, i = first + l;
    if (i < before * n) o[memory + i] = INPUT(time + i / n, i % n);
    if (first >= heads * dv) return;
    bool on = i < heads * dv;
    idx h = i / dv, j = i % dv, each = heads / of_keys, from = h * dk * dv + j;
    idx last = (first + GROUP < heads * dv ? first + GROUP : heads * dv) - 1;
    idx g = first / dv / each, many = (last / dv / each + 1 - g) * dk, mine = (h / each - g) * dk;
    float s[KEY], keep = 0.0f, x;
    if (on) { EACH(e) s[e] = e < dk ? kept[from + e * dv] : 0.0f; }
    for (idx t = 0; t < time; t++) {
        if (on) keep = kept_part(alpha[t * heads + h] + fixed[h], a[h]);
        // The queries come after the keys of all the corrections.
        for (idx c = 0; c <= m; c++) {
            SYNC;
            for (idx e = l; e < many; e += GROUP) {
                MIXED(x, t, nv + (c * of_keys + g) * dk + e)
                keys[e] = x;
            }
            SYNC;
            if (!on) continue;
            float key[KEY], dot[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            EACH(e) key[e] = e < dk ? keys[mine + e] : 0.0f;
            EACH(e) {
                dot[e % 4] = FMA(key[e], s[e], dot[e % 4]);
                sum[e % 4] = FMA(key[e], key[e], sum[e % 4]);
            }
            float size = four(sum) + 1e-6f;
            if (c == m) {
                o[memory + before * n + t * heads * dv + i] = four(dot) / F(sqrt)(size * (float)dk);
                continue;
            }
            MIXED(x, t, (c * heads + h) * dv + j)
            float unit = 1.0f / F(sqrt)(size);
            float change = (x - keep * unit * four(dot)) * unit / (1.0f + F(exp)(-beta[(t * m + c) * heads + h]));
            EACH(e) s[e] = FMA(key[e], change, keep * s[e]);
            keep = 1.0f;
        }
    }
    if (on) { EACH(e) if (e < dk) o[from + e * dv] = s[e]; }
}

// As `dory_step` for many tokens, with dk = 64, dv = 32, 3 corrections and 4 taps. There each row
// waits for the memory and each correction for the one before. Here a group brings those of BLOCK tokens together, and
// what a token does to a matrix S comes from its products with all the rows k of the token before any correction:
//     k_c S_c = keep k_c S + sum over r < c of (k_c k_r) w_r, where w_r is what correction r adds of its key
// The products between rows are the same for all the heads of a key. Two items have half a column each of a matrix.
#define BLOCK 8
#define TURNS 4
#define TAPS 4
#define WIDE 32
#define SHARE 4
#define HALF (KEY / 8)
#ifdef __OPENCL_VERSION__
#define FOUR_AT(p) vload4(0, p)
#define WORDS_AT(p) vload4(0, p)
#else
#define FOUR_AT(p) (*(const float4*)(p))
#define WORDS_AT(p) (*(const uint4*)(p))
#endif
#define ADD_DOT(sum, a, b) { \
    float4 a_ = a, b_ = b; \
    sum[0] = FMA(a_.x, b_.x, sum[0]); \
    sum[1] = FMA(a_.y, b_.y, sum[1]); \
    sum[2] = FMA(a_.z, b_.z, sum[2]); \
    sum[3] = FMA(a_.w, b_.w, sum[3]); }
// Row r of what is `more` values further in each, or of the tail for the first ones.
#define ROW_OF(tail, all, more, r) ((r) < TAPS - 1 ? (tail) + (r) * n : (all) + ((r) - (TAPS - 1)) * (more))
KERNEL dory_steps(GLOBAL float* o, INPUTS, GLOBAL const float* alpha, GLOBAL const float* beta, Params p) {
    SHARED float4 keys[BLOCK * TURNS][KEY / 4];
    // Of row c with each r before it, and in place c what normalizes it.
    SHARED float grams[BLOCK][TURNS][TURNS];
    SHARED float values[BLOCK * (TURNS - 1)][SHARE * WIDE];
    SHARED float keeps[SHARE][BLOCK];
    SHARED float gains[SHARE][BLOCK * (TURNS - 1)];
    // The products of half a column, for the other half. Those of a token stay until the one after the next.
    SHARED float halves[2][TURNS][2 * SHARE * WIDE];
    SIZES
    idx item = GROUP_ID * GROUP + LOCAL_ID;
    if (item < before * n) o[memory + item] = INPUT(time + item / n, item % n);
    idx each = heads / of_keys, parts = (each + SHARE - 1) / SHARE, g = GROUP_ID / parts;
    if (g >= of_keys) return;
    idx l = LOCAL_ID, side = l / (SHARE * WIDE), at = l % (SHARE * WIDE), z = at / WIDE, j = at % WIDE;
    idx at_head = GROUP_ID % parts * SHARE + z, h = g * each + at_head;
    bool on = side < 2 && at_head < each;
    idx other = at + (1 - side) * SHARE * WIDE, from = (h * KEY + side * (KEY / 2)) * WIDE + j;
    GLOBAL float* y = o + memory + before * n;
    float s[KEY / 2];
    if (on) { UNROLL for (idx e = 0; e < KEY / 2; e++) s[e] = kept[from + e * WIDE]; }
    // An item makes four values of the keys of two tokens of a block, always the same ones, and those of its column of half of
    // the tokens. For that it reads the rows that the convolution of these sees.
    idx turn = l / (KEY / 4) % TURNS, column = (turn * of_keys + g) * KEY + l % (KEY / 4) * 4, token = l / (KEY / 4 * TURNS);
    GLOBAL const float* key_at = turn < TURNS - 1 ? k + column : q + column - nk;
    idx key_more = turn < TURNS - 1 ? nk : n - nv - nk;
    float4 key_taps[4];
    float taps[TURNS - 1][TAPS];
    UNROLL for (idx e = 0; e < 4; e++) key_taps[e] = FOUR_AT(w + (nv + column + e) * TAPS);
    if (on) {
        UNROLL for (idx c = 0; c < TURNS - 1; c++) {
            UNROLL for (idx e = 0; e < TAPS; e++) taps[c][e] = w[((c * heads + h) * WIDE + j) * TAPS + e];
        }
    }
    for (idx t = 0; t < time; t += BLOCK) {
        idx some = time - t < BLOCK ? time - t : BLOCK;
        SYNC;
        {
            float4 f[BLOCK / 2 + TAPS];
            UNROLL for (idx e = 0; e < BLOCK / 2 + TAPS; e++) {
                idx row = t + token + e;
                f[e] = FOUR_AT(ROW_OF(rows + nv + column, key_at, key_more, row < time + TAPS - 1 ? row : 0));
            }
            UNROLL for (idx u = 0; u < 2; u++) {
                float4 y;
                #define TAPPED(at, e) silu(FMA(f[u * 4].at, key_taps[e].x, FMA(f[u * 4 + 1].at, key_taps[e].y, \
                                           FMA(f[u * 4 + 2].at, key_taps[e].z, f[u * 4 + 3].at * key_taps[e].w))))
                y.x = TAPPED(x, 0);
                y.y = TAPPED(y, 1);
                y.z = TAPPED(z, 2);
                y.w = TAPPED(w, 3);
                keys[(u * GROUP + l) / (KEY / 4)][l % (KEY / 4)] = y;
            }
        }
        if (on) {
            // It asks for all of them, and then keeps them.
            float f[TURNS - 1][BLOCK / 2 + TAPS - 1];
            idx from_ = side * (BLOCK / 2);
            UNROLL for (idx c = 0; c < TURNS - 1; c++) {
                idx at_ = (c * heads + h) * WIDE + j;
                UNROLL for (idx e = 0; e < BLOCK / 2 + TAPS - 1; e++) {
                    idx row = t + from_ + e;
                    f[c][e] = *ROW_OF(rows + at_, v + at_, nv, row < time + TAPS - 1 ? row : 0);
                }
            }
            UNROLL for (idx c = 0; c < TURNS - 1; c++) {
                UNROLL for (idx u = 0; u < BLOCK / 2; u++) {
                    float y = f[c][u] * taps[c][0];
                    UNROLL for (idx e = 1; e < TAPS; e++) y = FMA(f[c][u + e], taps[c][e], y);
                    values[(from_ + u) * m + c][at] = silu(y);
                }
            }
            if (side == 0 && j < some) keeps[z][j] = kept_part(alpha[(t + j) * heads + h] + fixed[h], a[h]);
            if (side == 0 && j < some * m) gains[z][j] = 1.0f / (1.0f + F(exp)(-beta[(t * m + j) * heads + h]));
        }
        SYNC;
        if (l < some * TURNS * TURNS && l % TURNS <= l / TURNS % TURNS) {
            idx r = l % TURNS, c = l / TURNS % TURNS, u = l / (TURNS * TURNS);
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            UNROLL for (idx e = 0; e < KEY / 4; e++) ADD_DOT(sum, keys[u * TURNS + c][e], keys[u * TURNS + r][e])
            float all = four(sum);
            grams[u][c][r] = r < c ? all : 1.0f / F(sqrt)((all + 1e-6f) * (c == TURNS - 1 ? (float)KEY : 1.0f));
        }
        SYNC;
        for (idx u = 0; u < some; u++) {
            float4 key[TURNS][HALF];
            float mine[TURNS];
            if (on) {
                UNROLL for (idx c = 0; c < TURNS; c++) {
                    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    UNROLL for (idx e = 0; e < HALF; e++) {
                        key[c][e] = keys[u * TURNS + c][side * HALF + e];
                        sum[0] = FMA(key[c][e].x, s[4 * e], sum[0]);
                        sum[1] = FMA(key[c][e].y, s[4 * e + 1], sum[1]);
                        sum[2] = FMA(key[c][e].z, s[4 * e + 2], sum[2]);
                        sum[3] = FMA(key[c][e].w, s[4 * e + 3], sum[3]);
                    }
                    mine[c] = four(sum);
                    halves[u % 2][c][l] = mine[c];
                }
            }
            SYNC;
            if (!on) continue;
            float keep = keeps[z][u], w[TURNS];
            UNROLL for (idx c = 0; c < TURNS; c++) {
                float dot = keep * (mine[c] + halves[u % 2][c][other]), unit = grams[u][c][c];
                UNROLL for (idx r = 0; r < c; r++) dot = FMA(grams[u][c][r], w[r], dot);
                if (c < TURNS - 1) w[c] = (values[u * m + c][at] - unit * dot) * gains[z][u * m + c] * unit;
                else if (side == 0) y[((t + u) * heads + h) * WIDE + j] = unit * dot;
            }
            UNROLL for (idx e = 0; e < KEY / 2; e++) s[e] *= keep;
            UNROLL for (idx c = 0; c < TURNS - 1; c++) {
                UNROLL for (idx e = 0; e < HALF; e++) {
                    s[4 * e] = FMA(key[c][e].x, w[c], s[4 * e]);
                    s[4 * e + 1] = FMA(key[c][e].y, w[c], s[4 * e + 1]);
                    s[4 * e + 2] = FMA(key[c][e].z, w[c], s[4 * e + 2]);
                    s[4 * e + 3] = FMA(key[c][e].w, w[c], s[4 * e + 3]);
                }
            }
        }
    }
    if (on) { UNROLL for (idx e = 0; e < KEY / 2; e++) o[from + e * WIDE] = s[e]; }
}

// What the heads answer, from value PARAM(3) of `y` on, times the SiLU of `gate`, normalized and scaled.
// PARAM: values of a row, values that are normalized together, eps, where the first one is
KERNEL dory_gate(GLOBAL float* o, GLOBAL const float* y, GLOBAL const float* gate, GLOBAL const float* scale,
                 Params p) {
    ITEM;
    idx n = PARAM(1), first = i / n * n;
    y += PARAM(3);
    float sum = 0.0f;
    for (idx e = first; e < first + n; e++) {
        float z = y[e] * silu(gate[e]);
        sum = FMA(z, z, sum);
    }
    o[i] = y[i] * silu(gate[i]) / F(sqrt)(sum / (float)n + AS_FLOAT(PARAM(2))) * scale[i % PARAM(0)];
}

// The `sum` of every item of a group becomes that of all, through `sums`.
#define ADD_UP(sum) { \
    idx l_ = LOCAL_ID; \
    sums[l_] = sum; \
    SYNC; \
    if (l_ < 16) { \
        sum = 0.0f; \
        UNROLL for (idx e_ = 0; e_ < GROUP / 16; e_++) sum += sums[e_ * 16 + l_]; \
    } \
    SYNC; \
    if (l_ < 16) sums[l_] = sum; \
    SYNC; \
    sum = 0.0f; \
    UNROLL for (idx e_ = 0; e_ < 16; e_++) sum += sums[e_]; }
// The same for many rows. The items of a group share out the PARAM(1) values that are normalized together, from GROUP to 4 GROUP.
KERNEL dory_gates(GLOBAL float* o, GLOBAL const float* y, GLOBAL const float* gate, GLOBAL const float* scale,
                  Params p) {
    SHARED float sums[GROUP];
    idx n = PARAM(1), l = LOCAL_ID, first = GROUP_ID * n;
    if (first >= p.v[0]) return;
    y += PARAM(3);
    float z[4], sum = 0.0f;
    UNROLL for (idx u = 0; u < 4; u++) {
        idx e = u * GROUP + l;
        z[u] = e < n ? y[first + e] * silu(gate[first + e]) : 0.0f;
        sum = FMA(z[u], z[u], sum);
    }
    ADD_UP(sum)
    float unit = 1.0f / F(sqrt)(sum / (float)n + AS_FLOAT(PARAM(2)));
    UNROLL for (idx u = 0; u < 4; u++) {
        idx e = u * GROUP + l;
        if (e < n) o[first + e] = z[u] * unit * scale[(first + e) % PARAM(0)];
    }
}

// PARAM: values. The values of `gate` are those of a row.
KERNEL dory_add(GLOBAL float* o, GLOBAL const float* x, GLOBAL const float* y, GLOBAL const float* gate, Params p) {
    ITEM;
    o[i] = x[i] + y[i] * gate[i % PARAM(0)];
}

// x + y * gate + y2 * gate2
KERNEL dory_add_two(GLOBAL float* o, GLOBAL const float* x, GLOBAL const float* y, GLOBAL const float* gate,
                    GLOBAL const float* y2, GLOBAL const float* gate2, Params p) {
    ITEM;
    idx at = i % PARAM(0);
    o[i] = FMA(y2[i], gate2[at], FMA(y[i], gate[at], x[i]));
}
// x + y * gate, whose rows are then normalized and scaled. PARAM: values of a row, a multiple of GROUP; eps
KERNEL dory_norm(GLOBAL float* o, GLOBAL const float* x, GLOBAL const float* y, GLOBAL const float* gate,
                 GLOBAL const float* scale, Params p) {
    SHARED float sums[GROUP];
    idx n = PARAM(0), i = GROUP_ID * GROUP + LOCAL_ID, at = i % n, first = i - at;
    if (GROUP_ID * GROUP >= p.v[0]) return;
    float sum = 0.0f;
    for (idx e = LOCAL_ID; e < n; e += GROUP) {
        float z = FMA(y[first + e], gate[e], x[first + e]);
        sum = FMA(z, z, sum);
    }
    ADD_UP(sum)
    o[i] = FMA(y[i], gate[at], x[i]) / F(sqrt)(sum / (float)n + AS_FLOAT(PARAM(1))) * scale[at];
}
KERNEL dory_sum(GLOBAL float* o, GLOBAL const float* x, GLOBAL const float* y, GLOBAL const float* shift, Params p) {
    ITEM;
    o[i] = x[i] + y[i] + shift[i % PARAM(0)];
}

KERNEL dory_square(GLOBAL float* o, GLOBAL const float* x, Params p) {
    ITEM;
    float y = x[i] > 0.0f ? x[i] : 0.0f;
    o[i] = y * y;
}

// A positive or negative number of 16 bits, also those too small to be normal.
FN float scale_of(idx h) {
    idx e = h >> 10 & 31u, m = h & 1023u;
    float y = e ? AS_FLOAT((e + 112) << 23 | m << 13) : (float)m * 5.9604644775390625e-8f;
    return h >> 15 ? -y : y;
}
// h + (x * gate) W^T + shift for a few rows, with W in Q8_0, where two blocks are 17 words. A group makes GROUP values of a
// row, each with a row of W, whose columns are 256 or 512.
// PARAM: values of a row of h, columns of W
KERNEL dory_up(GLOBAL float* o, GLOBAL const float* h, GLOBAL const float* x, GLOBAL const float* gate, GLOBAL const idx* w,
               GLOBAL const float* shift, Params p) {
    SHARED float4 in[512 / 4];
    idx n = PARAM(0), k = PARAM(1), l = LOCAL_ID, i = GROUP_ID * GROUP + l, r = i % n;
    if (GROUP_ID * GROUP >= p.v[0]) return;
    x += i / n * k;
    if (l < k / 4) {
        float4 f = FOUR_AT(x + 4 * l), g = FOUR_AT(gate + 4 * l);
        f.x *= g.x;
        f.y *= g.y;
        f.z *= g.z;
        f.w *= g.w;
        in[l] = f;
    }
    SYNC;
    w += r * (k / 64 * 17);
    float all = 0.0f;
    for (idx b = 0; b < k / 4; b += 64) {
        // It asks for the 8 blocks together.
        uint4 q4[17];
        idx q[68];
        UNROLL for (idx e = 0; e < 17; e++) q4[e] = WORDS_AT(w + 4 * e);
        UNROLL for (idx e = 0; e < 17; e++) {
            q[4 * e] = q4[e].x;
            q[4 * e + 1] = q4[e].y;
            q[4 * e + 2] = q4[e].z;
            q[4 * e + 3] = q4[e].w;
        }
        UNROLL for (idx c = 0; c < 8; c++) {
            // The words of the block, from the one with its scale on.
            idx first = c / 2 * 17 + c % 2 * 8;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            UNROLL for (idx e = 0; e < 8; e++) {
                idx y = c % 2 ? q[first + 1 + e] : q[first + e] >> 16 | q[first + 1 + e] << 16;
                float4 f = in[b + c * 8 + e];
                sum[0] = FMA((float)((int)(y << 24) >> 24), f.x, sum[0]);
                sum[1] = FMA((float)((int)(y << 16) >> 24), f.y, sum[1]);
                sum[2] = FMA((float)((int)(y << 8) >> 24), f.z, sum[2]);
                sum[3] = FMA((float)((int)y >> 24), f.w, sum[3]);
            }
            all = FMA(scale_of(c % 2 ? q[first] >> 16 : q[first] & 0xFFFFu), four(sum), all);
        }
        w += 68;
    }
    o[i] = h[i] + all + shift[r];
}
