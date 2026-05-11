// equihash.cu — GPU kernels for Equihash (96, 5) leaf-hash generation and
// Wagner collision rounds.  Compiled to PTX at build time (nvcc) or at
// runtime (NVRTC).  Target: sm_70+ (Volta and newer).
//
// Terminology
//   leaf hash  = one 12-byte BLAKE2b fragment extracted from a 60-byte digest
//   row        = { 12-byte hash || 32 × u32 indices }  — 140 bytes, padded
//   round      = one Wagner collision round (sort → pair → XOR → trim)
//
// Memory layout
//   The kernels operate on structure-of-arrays: separate byte buffers for
//   hashes and indices.  The Rust host swaps buffers between rounds.

#include <cstdint>
#include <cstring>

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

#define EQM_N         96u
#define EQM_K         5u
#define CBITS         16u   // n / (k+1)
#define CBYTES        2u    // ceil(cbits / 8)
#define HASH_LEN      12u   // n / 8
#define INIT_ROWS     131072u  // 2^(cbits + 1)
#define SOLN_INDICES  32u   // 2^k
#define HASH_OUT_LEN  60u   // (512/n) * (n/8) = 5 * 12
#define MAX_INDICES   32u

// ─────────────────────────────────────────────────────────────────────────────
// BLAKE2b
// ─────────────────────────────────────────────────────────────────────────────

__constant__ uint64_t BLAKE2B_IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x9c0b02313c6ef372ULL, 0x54ff53a5f1d36f1dULL,
    0x10e527fade682d10ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

__constant__ uint8_t SIGMA[12][16] = {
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

// BLAKE2b compression.  `block` is 128 bytes.  `f` = 1 for final block.
__device__ __forceinline__ void blake2b_compress(
    uint64_t h[8],
    const uint8_t block[128],
    uint64_t t0, uint64_t t1,
    int f)
{
    uint64_t v[16], m[16];

    #pragma unroll
    for (int i = 0; i < 8; i++) v[i] = h[i];
    v[8]  = BLAKE2B_IV[0];
    v[9]  = BLAKE2B_IV[1];
    v[10] = BLAKE2B_IV[2];
    v[11] = BLAKE2B_IV[3];
    v[12] = BLAKE2B_IV[4] ^ t0;
    v[13] = BLAKE2B_IV[5] ^ t1;
    if (f) {
        v[14] = BLAKE2B_IV[6] ^ 0xFFFFFFFFFFFFFFFFULL;
    } else {
        v[14] = BLAKE2B_IV[6];
    }
    v[15] = BLAKE2B_IV[7];

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        m[i] = *(const uint64_t*)(block + i * 8);
    }

    #pragma unroll
    for (int r = 0; r < 12; r++) {
        const uint8_t* s = SIGMA[r];
        G(v[0], v[4], v[ 8], v[12], m[s[ 0]], m[s[ 1]]);
        G(v[1], v[5], v[ 9], v[13], m[s[ 2]], m[s[ 3]]);
        G(v[2], v[6], v[10], v[14], m[s[ 4]], m[s[ 5]]);
        G(v[3], v[7], v[11], v[15], m[s[ 6]], m[s[ 7]]);
        G(v[0], v[5], v[10], v[15], m[s[ 8]], m[s[ 9]]);
        G(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
        G(v[2], v[7], v[ 8], v[13], m[s[12]], m[s[13]]);
        G(v[3], v[4], v[ 9], v[14], m[s[14]], m[s[15]]);
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}

// ─────────────────────────────────────────────────────────────────────────────
// Hash helpers  (host ↔ device state)
// ─────────────────────────────────────────────────────────────────────────────

// Mirrors equihash_core::solver::hash_output_len: (512 / n) * (n / 8) = 60
// and cbits_of / cbytes_of.
// Leaf hash: clone base state, update with (counter || nonce), finalize,
// extract 12 bytes at offset (leaf_idx % 5) * 12.

// GPU-side state after base initialization (input absorbed).
// Clone this per-nonce, then update with nonce + counter.
struct GpuBlake2bState {
    uint64_t h[8];
    uint64_t t;        // byte counter (lower 64 bits)
    uint32_t pos;      // buffer position (0..127)
    uint8_t  buf[128]; // partial block buffer
    uint8_t  personal[16];
    uint8_t  input[45]; // personalization(9) + input(32) + padding(4)
};

__device__ __forceinline__ void clone_state(
    uint64_t h[8], uint64_t &t, uint32_t &pos,
    uint8_t buf[128],
    const GpuBlake2bState &base)
{
    #pragma unroll
    for (int i = 0; i < 8; i++) h[i] = base.h[i];
    t   = base.t;
    pos = base.pos;
    #pragma unroll
    for (int i = 0; i < 128; i++) buf[i] = base.buf[i];
}

__device__ __forceinline__ void state_update(
    uint64_t h[8], uint64_t &t, uint32_t &pos,
    uint8_t buf[128],
    const uint8_t *data, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        if (pos == 128) {
            t += 128;
            blake2b_compress(h, buf, t, 0, 0);
            pos = 0;
        }
        buf[pos++] = data[i];
    }
}

__device__ __forceinline__ void state_finalize(
    uint64_t h[8], uint64_t t, uint32_t pos,
    uint8_t buf[128],
    uint8_t out[64])
{
    t += pos;
    // Pad remaining buffer with zeros.
    for (uint32_t i = pos; i < 128; i++) buf[i] = 0;
    blake2b_compress(h, buf, t, 0, 1);
    // Output full hash (64 bytes).
    memcpy(out, h, 64);
}

// ─────────────────────────────────────────────────────────────────────────────
// Kernel 1: leaf-hash generation
// ─────────────────────────────────────────────────────────────────────────────
//
// Each thread computes one leaf hash for one nonce.
// Grid:  (ceil(INIT_ROWS / blockDim.x), batch_size)
// Block: (256, 1, 1)
//
// Outputs:
//   leaf_hashes  — batch_size × INIT_ROWS × HASH_LEN  (12 bytes per leaf)
//   if found_any != NULL: per-nonce flag set to 1 if *any* valid equihash
//   solution exists (quick scan after Wagner).  (Unused in leaf-only mode.)

extern "C" __global__ void kernel_leaf_hashes(
    const uint8_t  *nonces,       // batch_size × 32
    const uint8_t  *base_state,   // GpuBlake2bState (serialised)
    uint8_t        *leaf_hashes,  // output
    uint32_t        batch_size)
{
    uint32_t row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t nonce_idx = blockIdx.y;

    if (row_idx >= INIT_ROWS || nonce_idx >= batch_size) return;

    // Load base state from global memory (single copy per block via first
    // thread, then shared — but for simplicity, each thread loads directly).
    const GpuBlake2bState *base =
        reinterpret_cast<const GpuBlake2bState*>(base_state);

    uint64_t h[8], t;
    uint32_t pos;
    uint8_t buf[128];
    clone_state(h, t, pos, buf, *base);

    // Update with this nonce's 32 bytes.
    const uint8_t *nonce = nonces + nonce_idx * 32;
    state_update(h, t, pos, buf, nonce, 32);

    // Counter = row_idx / 5  (5 leaves per BLAKE2b digest).
    uint32_t counter = row_idx / 5;
    uint32_t sub_idx = row_idx % 5;
    uint8_t ctr_bytes[4];
    ctr_bytes[0] = (uint8_t)(counter);
    ctr_bytes[1] = (uint8_t)(counter >> 8);
    ctr_bytes[2] = (uint8_t)(counter >> 16);
    ctr_bytes[3] = (uint8_t)(counter >> 24);
    state_update(h, t, pos, buf, ctr_bytes, 4);

    // Pad remaining buffer to 128 bytes.
    for (uint32_t i = pos; i < 128; i++) buf[i] = 0;

    // Finalize and extract 12 bytes.
    uint8_t full_hash[64];
    state_finalize(h, t, pos, buf, full_hash);

    uint32_t byte_off = sub_idx * HASH_LEN;
    uint32_t out_base = nonce_idx * INIT_ROWS * HASH_LEN + row_idx * HASH_LEN;
    for (uint32_t i = 0; i < HASH_LEN; i++) {
        leaf_hashes[out_base + i] = full_hash[byte_off + i];
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Kernel 2: Wagner collision round
// ─────────────────────────────────────────────────────────────────────────────
//
// Precondition: `in_hashes` is sorted by the first `cbytes` (= 2) bytes.
// Each thread handles one row.  For every row whose successor has the same
// first `cbytes`, the thread computes XOR + trim and writes the result to
// the output buffer.
//
// An atomic counter tracks output positions.
//
// Grid:  (ceil(num_rows / 256), batch_size)
// Block: (256, 1, 1)
//
// Inputs:
//   in_hashes, in_indices  — sorted rows (per nonce, contiguous)
//   in_idx_count           — number of indices per row (1, 2, 4, …)
//   num_rows               — current row count
//   round                  — which Wagner round (0..k-1)
//   cbytes                 — collision bytes (always 2 for 96,5)
//
// Outputs:
//   out_hashes, out_indices — collision results (unsorted)
//   out_counts              — per-nonce output count (atomic, batch_size × u32)
//   out_capacity            — max outputs per nonce

extern "C" __global__ void kernel_wagner_round(
    const uint8_t  *in_hashes,      // batch × num_rows × HASH_LEN
    const uint32_t *in_indices,     // batch × num_rows × MAX_INDICES
    uint8_t        *out_hashes,     // batch × out_capacity × HASH_LEN
    uint32_t       *out_indices,    // batch × out_capacity × MAX_INDICES
    uint32_t       *out_counts,     // batch × 1  (atomic counters)
    uint32_t        in_idx_count,
    uint32_t        num_rows,
    uint32_t        cbytes,
    uint32_t        out_capacity)
{
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t nonce_idx = blockIdx.y;

    if (row >= num_rows) return;

    uint32_t batch_off  = nonce_idx * num_rows;
    uint32_t in_base    = (batch_off + row) * HASH_LEN;
    uint32_t idx_base   = (batch_off + row) * MAX_INDICES;

    // Find the end of this group (first row with different prefix).
    uint32_t group_end = row + 1;
    for (uint32_t probe = row + 1; probe < num_rows && probe < row + 256; probe++) {
        bool match = true;
        for (uint32_t b = 0; b < cbytes; b++) {
            if (in_hashes[(batch_off + row) * HASH_LEN + b] !=
                in_hashes[(batch_off + probe) * HASH_LEN + b]) {
                match = false;
                break;
            }
        }
        if (!match) break;
        group_end = probe + 1;
    }

    uint32_t group_size = group_end - row;
    uint32_t pos_in_group = 0;
    // Find position within group (scan backwards for matching prefix).
    for (uint32_t probe = row; probe > 0 && probe > row - 256; probe--) {
        bool match = true;
        for (uint32_t b = 0; b < cbytes; b++) {
            if (in_hashes[(batch_off + row) * HASH_LEN + b] !=
                in_hashes[(batch_off + (probe - 1)) * HASH_LEN + b]) {
                match = false;
                break;
            }
        }
        if (!match) { pos_in_group = row - probe; break; }
        if (probe == 1) { pos_in_group = row; break; }
    }

    // Number of pairs this row contributes: rows after it in the group.
    uint32_t pair_count = (group_size - 1) - pos_in_group;
    if (pair_count == 0) return;

    uint32_t out_batch_base = nonce_idx * out_capacity;

    for (uint32_t p = 0; p < pair_count; p++) {
        uint32_t other = row + 1 + p;
        uint32_t other_idx_base = (batch_off + other) * MAX_INDICES;

        // Check index disjointness.
        bool disjoint = true;
        for (uint32_t a = 0; a < in_idx_count && disjoint; a++) {
            for (uint32_t b = 0; b < in_idx_count; b++) {
                if (in_indices[idx_base + a] == in_indices[other_idx_base + b]) {
                    disjoint = false;
                    break;
                }
            }
        }
        if (!disjoint) continue;

        // Atomically claim output slot.
        uint32_t slot = atomicAdd(&out_counts[nonce_idx], 1u);
        if (slot >= out_capacity) {
            // Overflow — restore counter and skip.
            atomicSub(&out_counts[nonce_idx], 1u);
            break;
        }

        uint32_t out_base  = (out_batch_base + slot) * HASH_LEN;
        uint32_t out_ibase = (out_batch_base + slot) * MAX_INDICES;

        // XOR hashes, trim first cbytes.
        for (uint32_t b = cbytes; b < HASH_LEN; b++) {
            out_hashes[out_base + (b - cbytes)] =
                in_hashes[in_base + b] ^ in_hashes[(batch_off + other) * HASH_LEN + b];
        }

        // Concatenate indices in canonical tree order (smaller min index first).
        uint32_t min_a = 0xFFFFFFFF, min_b = 0xFFFFFFFF;
        for (uint32_t i = 0; i < in_idx_count; i++) {
            if (in_indices[idx_base + i] < min_a) min_a = in_indices[idx_base + i];
            if (in_indices[other_idx_base + i] < min_b) min_b = in_indices[other_idx_base + i];
        }

        if (min_a <= min_b) {
            for (uint32_t i = 0; i < in_idx_count; i++) {
                out_indices[out_ibase + i] = in_indices[idx_base + i];
                out_indices[out_ibase + in_idx_count + i] = in_indices[other_idx_base + i];
            }
        } else {
            for (uint32_t i = 0; i < in_idx_count; i++) {
                out_indices[out_ibase + i] = in_indices[other_idx_base + i];
                out_indices[out_ibase + in_idx_count + i] = in_indices[idx_base + i];
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Kernel 3: Solution check  (after final Wagner round)
// ─────────────────────────────────────────────────────────────────────────────
//
// Scans rows for all-zero hash (10 bytes after k=5 rounds, trimmed to 0).
// Writes winning (nonce_idx, row) pairs to a compact output.

extern "C" __global__ void kernel_check_solutions(
    const uint8_t  *hashes,         // batch × num_rows × final_hash_len
    const uint32_t *indices,        // batch × num_rows × MAX_INDICES
    uint32_t       *solution_nonces, // output: nonce indices
    uint32_t       *solution_rows,   // output: row indices
    uint32_t       *solution_count,  // atomic counter
    uint32_t        num_rows,
    uint32_t        final_hash_len,
    uint32_t        out_capacity)
{
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t nonce_idx = blockIdx.y;

    if (row >= num_rows) return;

    uint32_t base = nonce_idx * num_rows * final_hash_len + row * final_hash_len;

    bool all_zero = true;
    for (uint32_t i = 0; i < final_hash_len; i++) {
        if (hashes[base + i] != 0) { all_zero = false; break; }
    }

    if (all_zero) {
        uint32_t slot = atomicAdd(solution_count, 1u);
        if (slot < out_capacity) {
            solution_nonces[slot] = nonce_idx;
            solution_rows[slot]   = row;
        } else {
            atomicSub(solution_count, 1u);
        }
    }
}
