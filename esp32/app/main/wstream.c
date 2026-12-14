// The weight streamer on the AXI GDMA (see wstream.h). One memory-to-memory channel pair; the
// descriptors are written here directly (through the non-cached alias), one transfer in flight,
// the next started from the RX EOF interrupt while a slot is free.
#include <string.h>
#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "esp_heap_caps.h"
#include "esp_private/gdma.h"
#include "esp32p4/rom/cache.h"
#include "esp_cache.h"
#include "soc/ext_mem_defs.h"
#include "wstream.h"

typedef struct desc_s desc_t;
struct desc_s {
    struct { uint32_t size : 12, length : 12, rsv : 4, err_eof : 1, rsv2 : 1, suc_eof : 1, owner : 1; } dw0;
    void *buf;
    desc_t *next;
    uint32_t pad; // 16 bytes per item
};
#define NC(p) ((__typeof__(p))((uintptr_t)(p) + SOC_NON_CACHEABLE_OFFSET))
#define DBYTES 4032 // per descriptor: a multiple of 64 under 4096
#define TXD 8       // per transfer: (WS_SLOT + 128) / DBYTES rounded up

static gdma_channel_handle_t g_tx, g_rx;
static desc_t *g_txd, *g_rxd[WS_NSLOTS];
static uint8_t *g_slot[WS_NSLOTS];
static const ws_chunk_t *g_tape; static int g_n;
static volatile int g_started, g_freed, g_landed; // chunks started / given back / landed
static volatile int g_busy;
static uint16_t g_off[WS_NSLOTS]; // where the chunk starts in its slot (the source rounded down to 64)
static portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED; // either core may give a slot back while the EOF interrupt starts the next copy

static void IRAM_ATTR start_next(void) { // the next chunk if a slot is free and the channel idle
    int i = g_started;
    if (g_busy || i >= g_n || i - g_freed >= WS_NSLOTS) return;
    int s = i % WS_NSLOTS;
    uintptr_t src = (uintptr_t)g_tape[i].src, a = src & ~(uintptr_t)63;
    uint32_t len = (uint32_t)((src - a + g_tape[i].len + 63) & ~(uintptr_t)63);
    g_off[s] = (uint16_t)(src - a);
    // TX and RX chains of exactly the transfer's length: an RX chain longer than the data leaves the
    // channel holding its next descriptor, which then swallows the start of the next transfer
    desc_t *t = NC(g_txd), *r = NC(g_rxd[s]); int k = 0;
    for (uint32_t o = 0; o < len; o += DBYTES, k++) {
        uint32_t n = len - o < DBYTES ? len - o : DBYTES; int last = o + n == len;
        t[k].dw0.size = n; t[k].dw0.length = n; t[k].dw0.suc_eof = last; t[k].dw0.owner = 1; t[k].dw0.err_eof = 0;
        t[k].buf = (void *)(a + o); t[k].next = last ? NULL : &g_txd[k + 1];
        r[k].dw0.size = n; r[k].dw0.length = 0; r[k].dw0.suc_eof = 0; r[k].dw0.owner = 1; r[k].dw0.err_eof = 0;
        r[k].buf = g_slot[s] + o; r[k].next = last ? NULL : &g_rxd[s][k + 1];
    }
    g_busy = 1; g_started = i + 1;
    gdma_start(g_rx, (intptr_t)g_rxd[s]);
    gdma_start(g_tx, (intptr_t)g_txd);
}
static bool IRAM_ATTR on_eof(gdma_channel_handle_t ch, gdma_event_data_t *e, void *arg) {
    portENTER_CRITICAL_ISR(&g_mux);
    if (g_busy) { g_landed = g_landed + 1; g_busy = 0; start_next(); }
    portEXIT_CRITICAL_ISR(&g_mux);
    return false;
}

int ws_init(void) {
    gdma_channel_alloc_config_t tc = { .direction = GDMA_CHANNEL_DIRECTION_TX, .flags.reserve_sibling = 1 };
    if (gdma_new_axi_channel(&tc, &g_tx) != ESP_OK) return 0;
    gdma_channel_alloc_config_t rc = { .direction = GDMA_CHANNEL_DIRECTION_RX, .sibling_chan = g_tx };
    if (gdma_new_axi_channel(&rc, &g_rx) != ESP_OK) return 0;
    gdma_trigger_t trig = GDMA_MAKE_TRIGGER(GDMA_TRIG_PERIPH_M2M, 0);
    uint32_t mask = 0; gdma_get_free_m2m_trig_id_mask(g_tx, &mask); trig.instance_id = __builtin_ctz(mask);
    if (gdma_connect(g_rx, trig) != ESP_OK || gdma_connect(g_tx, trig) != ESP_OK) return 0;
    gdma_strategy_config_t st = { .owner_check = false, .auto_update_desc = false, .eof_till_data_popped = true };
    gdma_apply_strategy(g_tx, &st); gdma_apply_strategy(g_rx, &st);
    gdma_transfer_config_t xc = { .max_data_burst_size = 64, .access_ext_mem = true };
    if (gdma_config_transfer(g_tx, &xc) != ESP_OK || gdma_config_transfer(g_rx, &xc) != ESP_OK) return 0;
    gdma_rx_event_callbacks_t cb = { .on_recv_eof = on_eof };
    if (gdma_register_rx_event_callbacks(g_rx, &cb, NULL) != ESP_OK) return 0;
    // descriptors and slots in internal RAM; the slots one block so they stay out of the heap's small holes
    g_txd = heap_caps_aligned_calloc(64, TXD + WS_NSLOTS * TXD, sizeof(desc_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    for (int s = 0; s < WS_NSLOTS; s++) {
        g_slot[s] = heap_caps_aligned_alloc(128, WS_SLOT + 128, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
        if (!g_slot[s]) { printf("wstream: no internal memory for slot %d (largest block %u)\n", s, (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA)); return 0; }
        Cache_WriteBack_Invalidate_Addr(CACHE_MAP_L1_DCACHE, (uint32_t)(uintptr_t)g_slot[s], WS_SLOT + 128);
    }
    if (!g_txd) { printf("wstream: no internal memory\n"); return 0; }
    // no dirty lines of the descriptors or the slots may stay in the L1 cache: written back later, they
    // would land over what the DMA wrote
    Cache_WriteBack_Invalidate_Addr(CACHE_MAP_L1_DCACHE, (uint32_t)(uintptr_t)g_txd, (TXD + WS_NSLOTS * TXD) * sizeof(desc_t));
    for (int s = 0; s < WS_NSLOTS; s++) g_rxd[s] = g_txd + TXD + s * TXD;
    return 1;
}
void ws_begin(const ws_chunk_t *tape, int n) {
    while (g_busy) {}
    portENTER_CRITICAL(&g_mux);
    g_tape = tape; g_n = n; g_started = g_landed = g_freed = 0;
    start_next();
    portEXIT_CRITICAL(&g_mux);
}
const void *ws_get(int i) {
    while (g_landed <= i) {}
    int s = i % WS_NSLOTS;
    // drop the slot's lines from the L1 cache through the IDF API: it takes the cache lock and handles
    // the autoload; the bare ROM call now and then left lines of the slot's previous chunk behind
    esp_cache_msync(g_slot[s], (g_off[s] + g_tape[i].len + 127) & ~127u, ESP_CACHE_MSYNC_FLAG_DIR_M2C);
    return g_slot[s] + g_off[s];
}
void ws_put(int i) {
    portENTER_CRITICAL_SAFE(&g_mux);
    if (g_freed <= i) g_freed = i + 1;
    start_next();
    portEXIT_CRITICAL_SAFE(&g_mux);
}
