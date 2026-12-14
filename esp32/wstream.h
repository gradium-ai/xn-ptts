// Weight streamer: a fixed list of PSRAM chunks ("tape") copied by the GDMA, one after the other,
// into a ring of internal RAM slots while the cores compute something else. The consumer takes
// chunk i in order (ws_get waits for it), uses it, and gives the slot back (ws_put).
// On the host the chunks are used in place.
#pragma once
#include <stdint.h>
#include <stddef.h>

typedef struct { const void *src; uint32_t len; } ws_chunk_t;

#define WS_SLOT (9 * 1024)    // largest chunk
#define WS_NSLOTS 3

int ws_init(void);                                   // 1 when the GDMA is set up (ESP), 1 on the host
void ws_begin(const ws_chunk_t *tape, int n);        // start streaming the tape from its first chunk
const void *ws_get(int i);                           // wait for chunk i, return its copy
void ws_put(int i);                                  // chunk i's slot is free again
