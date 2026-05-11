// equihash.cl — OpenCL kernels for Equihash (96, 5).
// Identical algorithm to equihash.cu but written in OpenCL C for AMD / Intel
// / NVIDIA fallback.

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

#define EQM_N         96u
#define EQM_K         5u
#define CBITS         16u
#define CBYTES        2u
#define HASH_LEN      12u
#define INIT_ROWS     131072u
#define SOLN_INDICES  32u
#define HASH_OUT_LEN  60u
#define MAX_INDICES   32u

// ─────────────────────────────────────────────────────────────────────────────
// BLAKE2b
// ─────────────────────────────────────────────────────────────────────────────

__constant ulong BLAKE2B_IV[8] = {
    0x6a09e667f3bcc908UL, 0xbb67ae8584caa73bUL,
    0x9c0b02313c6ef372UL, 0x54ff53a5f1d36f1dUL,
    0x10e527fade682d10UL, 0x9b05688c2b3e6c1fUL,
    0x1f83d9abfb41bd6bUL, 0x5be0cd19137e2179UL,
};

__constant uchar SIGMA[12][16] = {
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
    {11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},
    {7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
    {9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},
    {2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
    {12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},
    {13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
    {6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},
    {10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
};

#define ROTR64(x, n) (((x) >> (n)) | ((x) << (64 - (n))))

#define G(a, b, c, d, x, y)     \
    do {                         \
        a = a + b + x;           \
        d = ROTR64(d ^ a, 32);  \
        c = c + d;               \
        b = ROTR64(b ^ c, 24);  \
        a = a + b + y;           \
        d = ROTR64(d ^ a, 16);  \
        c = c + d;               \
        b = ROTR64(b ^ c, 63);  \
    } while (0)

void blake2b_compress(
    ulong h[8],
    const uchar block[128],
    ulong t0, ulong t1,
    int f)
{
    ulong v[16], m[16];

    for (int i = 0; i < 8; i++) v[i] = h[i];
    v[8]  = BLAKE2B_IV[0];
    v[9]  = BLAKE2B_IV[1];
    v[10] = BLAKE2B_IV[2];
    v[11] = BLAKE2B_IV[3];
    v[12] = BLAKE2B_IV[4] ^ t0;
    v[13] = BLAKE2B_IV[5] ^ t1;
    v[14] = f ? (BLAKE2B_IV[6] ^ 0xFFFFFFFFFFFFFFFFUL) : BLAKE2B_IV[6];
    v[15] = BLAKE2B_IV[7];

    for (int i = 0; i < 16; i++) {
        // Manual 8-byte LE read (OpenCL doesn't guarantee unaligned ulong loads).
        m[i] = *(const ulong*)(block + i * 8);
    }

    for (int r = 0; r < 12; r++) {
        __constant const uchar* s = SIGMA[r];
        G(v[0], v[4], v[ 8], v[12], m[s[ 0]], m[s[ 1]]);
        G(v[1], v[5], v[ 9], v[13], m[s[ 2]], m[s[ 3]]);
        G(v[2], v[6], v[10], v[14], m[s[ 4]], m[s[ 5]]);
        G(v[3], v[7], v[11], v[15], m[s[ 6]], m[s[ 7]]);
        G(v[0], v[5], v[10], v[15], m[s[ 8]], m[s[ 9]]);
        G(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
        G(v[2], v[7], v[ 8], v[13], m[s[12]], m[s[13]]);
        G(v[3], v[4], v[ 9], v[14], m[s[14]], m[s[15]]);
    }

    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}

// ─────────────────────────────────────────────────────────────────────────────
// GPU state
// ─────────────────────────────────────────────────────────────────────────────

typedef struct {
    ulong  h[8];
    ulong  t;
    uint   pos;
    uchar  buf[128];
} GpuBlake2bState;

void clone_state(
    ulong h[8], ulong *t, uint *pos,
    uchar buf[128],
    __global const GpuBlake2bState *base)
{
    for (int i = 0; i < 8; i++) h[i] = base->h[i];
    *t   = base->t;
    *pos = base->pos;
    for (int i = 0; i < 128; i++) buf[i] = base->buf[i];
}

void state_update(
    ulong h[8], ulong *t, uint *pos,
    uchar buf[128],
    const uchar *data, uint len)
{
    for (uint i = 0; i < len; i++) {
        if (*pos == 128) {
            *t += 128;
            blake2b_compress(h, buf, *t, 0, 0);
            *pos = 0;
        }
        buf[(*pos)++] = data[i];
    }
}

void state_finalize(
    ulong h[8], ulong t, uint pos,
    uchar buf[128],
    uchar out[64])
{
    t += pos;
    for (uint i = pos; i < 128; i++) buf[i] = 0;
    blake2b_compress(h, buf, t, 0, 1);
    for (int i = 0; i < 8; i++) {
        ulong v = h[i];
        out[i*8+0] = (uchar)(v);
        out[i*8+1] = (uchar)(v >> 8);
        out[i*8+2] = (uchar)(v >> 16);
        out[i*8+3] = (uchar)(v >> 24);
        out[i*8+4] = (uchar)(v >> 32);
        out[i*8+5] = (uchar)(v >> 40);
        out[i*8+6] = (uchar)(v >> 48);
        out[i*8+7] = (uchar)(v >> 56);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Kernel 1: leaf-hash generation
// ─────────────────────────────────────────────────────────────────────────────

__kernel void kernel_leaf_hashes(
    __global const uchar *nonces,
    __global const uchar *base_state_raw,
    __global       uchar *leaf_hashes,
    uint batch_size)
{
    uint row_idx   = get_global_id(0);
    uint nonce_idx = get_global_id(1);

    if (row_idx >= INIT_ROWS || nonce_idx >= batch_size) return;

    __global const GpuBlake2bState *base =
        (__global const GpuBlake2bState*)base_state_raw;

    ulong h[8], t;
    uint pos;
    uchar buf[128];
    clone_state(h, &t, &pos, buf, base);

    __global const uchar *nonce = nonces + nonce_idx * 32;
    uchar local_nonce[32];
    for (int i = 0; i < 32; i++) local_nonce[i] = nonce[i];
    state_update(h, &t, &pos, buf, local_nonce, 32);

    uint counter = row_idx / 5;
    uint sub_idx = row_idx % 5;
    uchar ctr_bytes[4];
    ctr_bytes[0] = (uchar)(counter);
    ctr_bytes[1] = (uchar)(counter >> 8);
    ctr_bytes[2] = (uchar)(counter >> 16);
    ctr_bytes[3] = (uchar)(counter >> 24);
    state_update(h, &t, &pos, buf, ctr_bytes, 4);

    uchar full_hash[64];
    state_finalize(h, t, pos, buf, full_hash);

    uint byte_off = sub_idx * HASH_LEN;
    uint out_base = nonce_idx * INIT_ROWS * HASH_LEN + row_idx * HASH_LEN;
    for (uint i = 0; i < HASH_LEN; i++) {
        leaf_hashes[out_base + i] = full_hash[byte_off + i];
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Kernel 2: Wagner collision round
// ─────────────────────────────────────────────────────────────────────────────

__kernel void kernel_wagner_round(
    __global const uchar *in_hashes,
    __global const uint  *in_indices,
    __global       uchar *out_hashes,
    __global       uint  *out_indices,
    __global volatile uint *out_counts,
    uint in_idx_count,
    uint num_rows,
    uint cbytes,
    uint out_capacity)
{
    uint row       = get_global_id(0);
    uint nonce_idx = get_global_id(1);

    if (row >= num_rows) return;

    uint batch_off = nonce_idx * num_rows;
    uint in_base   = (batch_off + row) * HASH_LEN;
    uint idx_base  = (batch_off + row) * MAX_INDICES;

    // Find group end.
    uint group_end = row + 1;
    for (uint probe = row + 1; probe < num_rows && probe < row + 256; probe++) {
        bool match = true;
        for (uint b = 0; b < cbytes; b++) {
            if (in_hashes[(batch_off + row) * HASH_LEN + b] !=
                in_hashes[(batch_off + probe) * HASH_LEN + b]) {
                match = false;
                break;
            }
        }
        if (!match) break;
        group_end = probe + 1;
    }

    uint group_size = group_end - row;
    uint pos_in_group = 0;
    for (uint probe = row; probe > 0 && probe > row - 256; probe--) {
        bool match = true;
        for (uint b = 0; b < cbytes; b++) {
            if (in_hashes[(batch_off + row) * HASH_LEN + b] !=
                in_hashes[(batch_off + (probe - 1)) * HASH_LEN + b]) {
                match = false;
                break;
            }
        }
        if (!match) { pos_in_group = row - probe; break; }
        if (probe == 1) { pos_in_group = row; break; }
    }

    uint pair_count = (group_size - 1) - pos_in_group;
    if (pair_count == 0) return;

    uint out_batch_base = nonce_idx * out_capacity;

    for (uint p = 0; p < pair_count; p++) {
        uint other = row + 1 + p;
        uint other_idx_base = (batch_off + other) * MAX_INDICES;

        bool disjoint = true;
        for (uint a = 0; a < in_idx_count && disjoint; a++) {
            for (uint b = 0; b < in_idx_count; b++) {
                if (in_indices[idx_base + a] == in_indices[other_idx_base + b]) {
                    disjoint = false;
                    break;
                }
            }
        }
        if (!disjoint) continue;

        // Atomic claim via compare-and-swap loop.
        uint slot;
        uint expected = out_counts[nonce_idx];
        do {
            slot = expected;
            if (slot >= out_capacity) break;
            expected = atomic_cmpxchg(&out_counts[nonce_idx], slot, slot + 1);
        } while (expected != slot);

        if (slot >= out_capacity) break;

        uint out_base  = (out_batch_base + slot) * HASH_LEN;
        uint out_ibase = (out_batch_base + slot) * MAX_INDICES;

        for (uint b = cbytes; b < HASH_LEN; b++) {
            out_hashes[out_base + (b - cbytes)] =
                in_hashes[in_base + b] ^ in_hashes[(batch_off + other) * HASH_LEN + b];
        }

        uint min_a = 0xFFFFFFFF, min_b = 0xFFFFFFFF;
        for (uint i = 0; i < in_idx_count; i++) {
            if (in_indices[idx_base + i] < min_a) min_a = in_indices[idx_base + i];
            if (in_indices[other_idx_base + i] < min_b) min_b = in_indices[other_idx_base + i];
        }

        if (min_a <= min_b) {
            for (uint i = 0; i < in_idx_count; i++) {
                out_indices[out_ibase + i] = in_indices[idx_base + i];
                out_indices[out_ibase + in_idx_count + i] = in_indices[other_idx_base + i];
            }
        } else {
            for (uint i = 0; i < in_idx_count; i++) {
                out_indices[out_ibase + i] = in_indices[other_idx_base + i];
                out_indices[out_ibase + in_idx_count + i] = in_indices[idx_base + i];
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Kernel 3: Solution check
// ─────────────────────────────────────────────────────────────────────────────

__kernel void kernel_check_solutions(
    __global const uchar *hashes,
    __global const uint  *indices,
    __global       uint  *solution_nonces,
    __global       uint  *solution_rows,
    __global volatile uint *solution_count,
    uint num_rows,
    uint final_hash_len,
    uint out_capacity)
{
    uint row       = get_global_id(0);
    uint nonce_idx = get_global_id(1);

    if (row >= num_rows) return;

    uint base = nonce_idx * num_rows * final_hash_len + row * final_hash_len;

    bool all_zero = true;
    for (uint i = 0; i < final_hash_len; i++) {
        if (hashes[base + i] != 0) { all_zero = false; break; }
    }

    if (all_zero) {
        uint slot;
        uint expected = *solution_count;
        do {
            slot = expected;
            if (slot >= out_capacity) return;
            expected = atomic_cmpxchg(solution_count, slot, slot + 1);
        } while (expected != slot);

        solution_nonces[slot] = nonce_idx;
        solution_rows[slot]   = row;
    }
}
