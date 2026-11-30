#ifndef BOTPSY_HISTORY_GLSL
#define BOTPSY_HISTORY_GLSL

const uint HISTORY_WINDOW = 64u;

uint history_word(uint counts, uint id) {
    return counts + (id >> 2u);
}

uint history_shift(uint id) {
    return (id & 3u) << 3u;
}

uint history_count(uint counts, uint id) {
    return bitfieldExtract(pc.arena.w[history_word(counts, id)], int(history_shift(id)), 8);
}

// The append and sample commits each have a single writer. Counts range
// from 0 to 64, so a live decrement or insertion cannot borrow from or
// carry into an adjacent byte.
uint history_unit(uint id) {
    return 1u << history_shift(id);
}

void history_write_slot(uint slot, uint counts, uint id, bool evict) {
    if (evict) {
        uint old = pc.arena.w[slot];
        if (old == id) return;
        pc.arena.w[history_word(counts, old)] -= history_unit(old);
    }
    pc.arena.w[slot] = id;
    pc.arena.w[history_word(counts, id)] += history_unit(id);
}

void history_push(uint ring, uint counts, uint id) {
    uint cursor = pc.arena.w[ring];
    uint n = pc.arena.w[ring + 1u];
    history_write_slot(ring + 2u + cursor, counts, id, n == HISTORY_WINDOW);
    pc.arena.w[ring] = (cursor + 1u) & (HISTORY_WINDOW - 1u);
    if (n < HISTORY_WINDOW) pc.arena.w[ring + 1u] = n + 1u;
}

void history_append(uint ring, uint counts, uint begin, uint end, bool reset) {
    uint n = pc.arena.w[ring + 1u];
    uint cursor = 0u;
    uint occupied = n;
    if (reset) {
        // Every old count is dead. Clear each touched word, including any
        // neighbors of its live IDs, before adding the new prefix.
        for (uint i = 0u; i < n; ++i) {
            pc.arena.w[history_word(counts, pc.arena.w[ring + 2u + i])] = 0u;
        }
        occupied = 0u;
    } else {
        cursor = pc.arena.w[ring];
    }
    // The first free slots never evict, even if they contain stale IDs.
    // Only the committing invocation uses the header, so publish it once.
    uint first_eviction = begin + HISTORY_WINDOW - occupied;
    for (uint i = begin; i < end; ++i) {
        history_write_slot(ring + 2u + cursor, counts, pc.control.w[IO_INPUT + i], i >= first_eviction);
        cursor = (cursor + 1u) & (HISTORY_WINDOW - 1u);
    }
    pc.arena.w[ring] = cursor;
    uint live = min(HISTORY_WINDOW, occupied + end - begin);
    if (live != n) pc.arena.w[ring + 1u] = live;
}
#endif
