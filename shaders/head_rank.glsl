#ifndef BOTPSY_HEAD_RANK_GLSL
#define BOTPSY_HEAD_RANK_GLSL
#extension GL_KHR_memory_scope_semantics : require
#include "sampling_math.glsl"
#include "history.glsl"

const uint HEAD_ROWS = 128u;
shared uint keys[HEAD_ROWS];
shared uint ids[HEAD_ROWS];

bool ranked_head_active() {
    // Other workgroups in this dispatch can report nonfinite logits.
    return sample_requested()
        && atomicLoad(pc.control.w[5], gl_ScopeDevice, gl_StorageSemanticsNone, gl_SemanticsRelaxed) == 0u;
}

float penalize(float score, uint token) {
    if (isnan(score) || isinf(score)) {
        atomicOr(pc.control.w[5], 1u);
        return uintBitsToFloat(0xff800000u);
    }
    uint mode = pc.a[9];
    if (mode == 0u) return score;
    uint count = history_count(pc.a[7], token);
    if (count == 0u) return score;

    precise float adjusted = score;
    if (mode == 2u) {
        uint repeat_bits = pc.a[12];
        if (repeat_bits != 0x3f800000u) {
            float repeat = uintBitsToFloat(repeat_bits);
            uint bits = floatBitsToUint(score);
            if (bits != 0u && bits < 0x80000000u) {
                // MIN_NORMAL * repeat is exact. Compare bits to include
                // subnormal scores even if the device flushes them.
                uint cutoff = floatBitsToUint(uintBitsToFloat(0x00800000u) * repeat);
                adjusted = bits <= cutoff ? divide_subnormal_score(bits, repeat_bits)
                                          : sampling_divide(score, repeat);
            } else if (bits >= 0x80800000u) {
                adjusted *= repeat;
            } else if (bits > 0x80000000u) {
                adjusted = f32_mul_tiny(bits, repeat, 0u);
            }
        }
    }
    uint presence = pc.a[10] & 0x7fffffffu;
    if (presence != 0u) {
        // Flip the sign in the bits, then reuse the denormal-safe residual add.
        adjusted = add_residual(adjusted, uintBitsToFloat(presence | 0x80000000u));
    }
    if (mode == 2u) {
        uint frequency = pc.a[11] & 0x7fffffffu;
        if (frequency != 0u) {
            uint cost;
            if (frequency < 0x00800000u) {
                // Multiply in units of 2^-149; count <= 64 keeps this in
                // 29 bits. For a normal result, round the integer once,
                // then subtract 149 from its exponent without using FP.
                uint units = frequency * count;
                cost = units < 0x00800000u ? units : floatBitsToUint(float(units)) - (149u << 23u);
            } else {
                precise float product = uintBitsToFloat(frequency) * float(count);
                cost = floatBitsToUint(product);
            }
            adjusted = add_residual(adjusted, uintBitsToFloat(cost | 0x80000000u));
        }
    }
    // Clamp negative overflow without feeding a subnormal to an FP max.
    return uintBitsToFloat(min(floatBitsToUint(adjusted), 0xff7fffffu));
}

uvec2 best_shared_stride(uint first, uint stride, uint count) {
    uvec2 best = uvec2(keys[first], ids[first]);
    for (uint i = 1u; i < count; ++i) {
        uint at = first + i * stride;
        uvec2 next = uvec2(keys[at], ids[at]);
        best = mix(best, next, bvec2(rank_better(next.x, next.y, best.x, best.y)));
    }
    return best;
}

void write_ranked_head(uint lane, uint top) {
    if (top == 1u) {
        // Fold eight candidates in registers per lane. Each active lane
        // reads its own stripe and overwrites only the first slot in it.
        const uint stripes = 16u;
        if (lane < stripes) {
            uvec2 best = best_shared_stride(lane, stripes, HEAD_ROWS / stripes);
            keys[lane] = best.x;
            ids[lane] = best.y;
        }
        barrier();
        if (lane == 0u) {
            uvec2 best = best_shared_stride(0u, 1u, stripes);
            uint dst = pc.a[6] + 2u * gl_WorkGroupID.x;
            pc.arena.w[dst] = best.x;
            pc.arena.w[dst + 1u] = best.y;
        }
        return;
    }
    for (uint width = 2u; width <= HEAD_ROWS; width <<= 1u) {
        for (uint stride = width >> 1u; stride != 0u; stride >>= 1u) {
            uint peer = lane ^ stride;
            // Later passes in the final merge cannot move an entry
            // outside its stride-sized block. Only blocks intersecting
            // the requested prefix need their output from this pass.
            bool live = width != HEAD_ROWS || (lane & ~(stride - 1u)) < top;
            if (lane < peer && live) {
                bool descending = (lane & width) == 0u;
                if (rank_better(keys[peer], ids[peer], keys[lane], ids[lane]) == descending) {
                    uint k = keys[lane]; keys[lane] = keys[peer]; keys[peer] = k;
                    uint id = ids[lane]; ids[lane] = ids[peer]; ids[peer] = id;
                }
            }
            barrier();
        }
    }
    if (lane < top) {
        uint dst = pc.a[6] + 2u * (gl_WorkGroupID.x * top + lane);
        pc.arena.w[dst] = keys[lane];
        pc.arena.w[dst + 1u] = ids[lane];
    }
}
#endif
