
/*
 * CM55 tile-streaming image processing (IMG2/IM2O)
 * - No cyhal_* headers (PDL/BSP only) -> compiles in CM55 app without cyhal include paths
 * - Input: GRAY10 as uint16 (0..1023), sent tile-by-tile with halo
 * - Output: RGB565 tile with optional red overlays + metrics m0/m1/m2
 *
 * NOTE: Baud rate is configured via Device Configurator / clock divider for CYBSP_DEBUG_UART.
 */

#include "cybsp.h"
#include "cy_pdl.h"
#include "cy_scb_uart.h"
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

/* ---------- UART (PDL) ---------- */
static cy_stc_scb_uart_context_t g_uart_ctx;

static void die(void)
{
    __disable_irq();
    while (1) {}
}

static void uart_init_pdl(void)
{
    cy_stc_scb_uart_config_t cfg = CYBSP_DEBUG_UART_config;
    if (Cy_SCB_UART_Init(CYBSP_DEBUG_UART_HW, &cfg, &g_uart_ctx) != CY_SCB_UART_SUCCESS)
        die();
    Cy_SCB_UART_Enable(CYBSP_DEBUG_UART_HW);
}

static void uart_read_exact(uint8_t *buf, uint32_t len)
{
    Cy_SCB_UART_GetArrayBlocking(CYBSP_DEBUG_UART_HW, buf, len);
}

static void uart_write_exact(const uint8_t *buf, uint32_t len)
{
    Cy_SCB_UART_PutArrayBlocking(CYBSP_DEBUG_UART_HW, (void*)buf, len);
}

/* ---------- Timing (DWT CYCCNT) ---------- */
static void dwt_init(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
#if defined(DWT_LAR)
    DWT->LAR = 0xC5ACCE55;
#endif
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

static inline uint32_t dwt_cycles(void) { return DWT->CYCCNT; }

static uint32_t cycles_to_us(uint32_t cycles)
{
    uint32_t hz = SystemCoreClock ? SystemCoreClock : 1u;
    return (uint32_t)(((uint64_t)cycles * 1000000ull) / (uint64_t)hz);
}

/* ---------- Limits: tile-only ---------- */
#define MAX_TILE_W   (168u)
#define MAX_TILE_H   (128u)
#define MAX_TILE_PIX (MAX_TILE_W * MAX_TILE_H)

/* ---------- Formats ---------- */
#define IN_FMT_GRAY10_U16  (10u)
#define OUT_FMT_RGB565     (2u)

/* ---------- Algorithms ---------- */
enum {
    ALG_INVERT              = 1,
    ALG_ROBERTS             = 2,
    ALG_SOBEL               = 3,
    ALG_LAPLACIAN           = 4,

    ALG_CONTRAST_STRETCH    = 10,
    ALG_HIST_EQUALIZE       = 11,
    ALG_GAUSS_BLUR          = 12,
    ALG_UNSHARP             = 13,

    ALG_CANNY_LITE          = 20,
    ALG_OTSU_BINARY         = 21,
    ALG_ERODE               = 22,
    ALG_DILATE              = 23,
    ALG_SILHOUETTE_OUTLINE  = 24,

    ALG_DOG_BLOBS           = 30,

    ALG_HOG_VIS             = 40,
    ALG_ORB_FAST_KP         = 41,
    ALG_BRISK_FAST_KP       = 42,
    ALG_SIFT_DOG_KP         = 43,
    ALG_SURF_HESSIAN_KP     = 44,
};

/* ---------- Protocol v2 ---------- */
typedef struct __attribute__((packed)) {
    uint8_t  magic[4];     /* "IMG2" */
    uint8_t  algo_id;
    uint8_t  in_fmt;       /* 10 = GRAY10_U16 */
    uint8_t  r0;

    uint16_t full_w;
    uint16_t full_h;

    uint16_t x;
    uint16_t y;

    uint16_t tile_w;       /* includes halo */
    uint16_t tile_h;

    uint16_t halo;

    uint16_t p0;
    uint16_t p1;
    uint16_t p2;
    uint16_t p3;

    uint32_t len_bytes;    /* tile_w*tile_h*2 */
} req2_hdr_t;

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];     /* "IM2O" */
    uint8_t  algo_id;
    uint8_t  out_fmt;      /* 2 = RGB565 */
    uint8_t  r0;

    uint16_t full_w;
    uint16_t full_h;

    uint16_t x;
    uint16_t y;

    uint16_t tile_w;
    uint16_t tile_h;

    uint32_t out_len_bytes; /* tile_w*tile_h*2 */
    uint32_t proc_us;
    uint32_t ram_used;

    uint32_t m0;
    uint32_t m1;
    uint32_t m2;
} resp2_hdr_t;

/* ---------- Buffers ---------- */
/* input 10-bit as u16 */
static uint16_t g_in10[MAX_TILE_PIX];
/* working grayscale 8-bit */
static uint8_t  g_in8[MAX_TILE_PIX];
static uint8_t  g_tmp1[MAX_TILE_PIX];
static uint8_t  g_tmp2[MAX_TILE_PIX];
/* output */
static uint16_t g_out565[MAX_TILE_PIX];
/* canny/hog helpers */
static uint16_t g_mag[MAX_TILE_PIX];
static uint8_t  g_dir[MAX_TILE_PIX];

/* ---------- Helpers ---------- */
static inline uint8_t clamp_u8(int v) { return (v < 0) ? 0 : (v > 255 ? 255 : (uint8_t)v); }

static inline uint16_t rgb565(uint8_t r, uint8_t g, uint8_t b)
{
    return (uint16_t)(((uint16_t)(r >> 3) << 11) | ((uint16_t)(g >> 2) << 5) | ((uint16_t)(b >> 3)));
}

static void gray_to_rgb565(const uint8_t *gray, uint16_t *out, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        uint8_t v = gray[i];
        out[i] = rgb565(v, v, v);
    }
}

static void overlay_red_where(const uint8_t *mask255, uint16_t *img565, uint32_t n)
{
    uint16_t red = rgb565(255, 0, 0);
    for (uint32_t i = 0; i < n; i++)
        if (mask255[i]) img565[i] = red;
}

static void clear_border_mask(uint8_t *mask, uint32_t w, uint32_t h, uint32_t margin)
{
    if (margin == 0) return;
    if (margin * 2 >= w) margin = (w > 2) ? 1 : 0;
    if (margin * 2 >= h) margin = (h > 2) ? 1 : 0;
    /* top/bottom rows */
    for (uint32_t y = 0; y < margin; y++)
        memset(&mask[y * w], 0, w);
    for (uint32_t y = (h > margin ? (h - margin) : 0); y < h; y++)
        memset(&mask[y * w], 0, w);
    /* left/right columns */
    for (uint32_t y = margin; y + margin < h; y++) {
        memset(&mask[y * w], 0, margin);
        memset(&mask[y * w + (w - margin)], 0, margin);
    }
}


static void draw_red_cross(uint16_t *img565, uint32_t w, uint32_t h, uint32_t x, uint32_t y)
{
    uint16_t red = rgb565(255, 0, 0);
    if (x < w && y < h) img565[y * w + x] = red;
    if (x > 0)          img565[y * w + (x - 1)] = red;
    if (x + 1 < w)      img565[y * w + (x + 1)] = red;
    if (y > 0)          img565[(y - 1) * w + x] = red;
    if (y + 1 < h)      img565[(y + 1) * w + x] = red;
}

static void in10_to_in8(const uint16_t *in10, uint8_t *out8, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        uint16_t v = in10[i];
        if (v > 1023u) v = 1023u;
        out8[i] = (uint8_t)(v >> 2); /* 10-bit -> 8-bit */
    }
}

/* ---------- Core image ops ---------- */
static void invert_u8(const uint8_t *in, uint8_t *out, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) out[i] = (uint8_t)(255u - in[i]);
}

static void contrast_stretch(const uint8_t *in, uint8_t *out, uint32_t n, uint32_t *range_out)
{
    uint8_t mn = 255, mx = 0;
    for (uint32_t i = 0; i < n; i++) { uint8_t v = in[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
    if (range_out) *range_out = (uint32_t)(mx - mn);
    if (mx <= mn) { memcpy(out, in, n); return; }
    uint32_t range = (uint32_t)(mx - mn);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)(in[i] - mn) * 255u;
        out[i] = (uint8_t)(v / range);
    }
}

static void hist_equalize(const uint8_t *in, uint8_t *out, uint32_t n)
{
    uint32_t hist[256]; memset(hist, 0, sizeof(hist));
    for (uint32_t i = 0; i < n; i++) hist[in[i]]++;

    uint32_t cdf[256];
    uint32_t cum = 0;
    for (int i = 0; i < 256; i++) { cum += hist[i]; cdf[i] = cum; }

    uint32_t cdf_min = 0;
    for (int i = 0; i < 256; i++) { if (cdf[i] != 0) { cdf_min = cdf[i]; break; } }
    if (cdf_min == 0) { memcpy(out, in, n); return; }
    uint32_t denom = n - cdf_min;
    if (denom == 0) { memcpy(out, in, n); return; }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t v = in[i];
        uint32_t eq = (cdf[v] - cdf_min) * 255u / denom;
        if (eq > 255) eq = 255;
        out[i] = (uint8_t)eq;
    }
}

static void gauss3(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memcpy(out, in, w * h);
    for (uint32_t y = 1; y + 1 < h; y++)
    for (uint32_t x = 1; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        int p00 = in[(y - 1) * w + (x - 1)], p01 = in[(y - 1) * w + x],     p02 = in[(y - 1) * w + (x + 1)];
        int p10 = in[y * w + (x - 1)],       p11 = in[y * w + x],           p12 = in[y * w + (x + 1)];
        int p20 = in[(y + 1) * w + (x - 1)], p21 = in[(y + 1) * w + x],     p22 = in[(y + 1) * w + (x + 1)];
        int sum = (p00 + 2 * p01 + p02) + (2 * p10 + 4 * p11 + 2 * p12) + (p20 + 2 * p21 + p22);
        out[i] = (uint8_t)(sum >> 4);
    }
}

static void unsharp(const uint8_t *in, uint8_t *tmp_blur, uint8_t *out, uint32_t w, uint32_t h, uint32_t *clip_count)
{
    if (clip_count) *clip_count = 0;
    gauss3(in, tmp_blur, w, h);
    uint32_t n = w * h;
    for (uint32_t i = 0; i < n; i++) {
        int v = (int)in[i] + ((int)in[i] - (int)tmp_blur[i]); /* amount=1 */
        if (v < 0) { v = 0; if (clip_count) (*clip_count)++; }
        else if (v > 255) { v = 255; if (clip_count) (*clip_count)++; }
        out[i] = (uint8_t)v;
    }
}

static void roberts_edges(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w * h);
    for (uint32_t y = 0; y + 1 < h; y++)
    for (uint32_t x = 0; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        int gx = (int)in[i] - (int)in[i + w + 1];
        int gy = (int)in[i + 1] - (int)in[i + w];
        int mag = (gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy);
        if (mag > 255) mag = 255;
        out[i] = (uint8_t)mag;
    }
}

static void sobel_edges(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w * h);
    for (uint32_t y = 1; y + 1 < h; y++)
    for (uint32_t x = 1; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        int p00 = in[(y - 1) * w + (x - 1)], p01 = in[(y - 1) * w + x],     p02 = in[(y - 1) * w + (x + 1)];
        int p10 = in[y * w + (x - 1)],                                     p12 = in[y * w + (x + 1)];
        int p20 = in[(y + 1) * w + (x - 1)], p21 = in[(y + 1) * w + x],     p22 = in[(y + 1) * w + (x + 1)];
        int gx = (-p00 + p02) + (-2 * p10 + 2 * p12) + (-p20 + p22);
        int gy = ( p00 + 2 * p01 + p02) + (-p20 - 2 * p21 - p22);
        int ax = gx < 0 ? -gx : gx;
        int ay = gy < 0 ? -gy : gy;
        int mag = (ax + ay) >> 3;
        if (mag > 255) mag = 255;
        out[i] = (uint8_t)mag;
    }
}

static void laplacian_edges(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w * h);
    for (uint32_t y = 1; y + 1 < h; y++)
    for (uint32_t x = 1; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        int c = in[i];
        int v = 4 * c - in[i - 1] - in[i + 1] - in[i - w] - in[i + w];
        if (v < 0) v = -v;
        if (v > 255) v = 255;
        out[i] = (uint8_t)v;
    }
}

static uint8_t otsu_threshold(const uint8_t *in, uint32_t n)
{
    uint32_t hist[256]; memset(hist, 0, sizeof(hist));
    for (uint32_t i = 0; i < n; i++) hist[in[i]]++;

    uint64_t sum = 0;
    for (int t = 0; t < 256; t++) sum += (uint64_t)t * hist[t];

    uint64_t sumB = 0;
    uint32_t wB = 0, wF = 0;
    double varMax = -1.0;
    uint8_t thr = 128;

    for (int t = 0; t < 256; t++) {
        wB += hist[t];
        if (wB == 0) continue;
        wF = n - wB;
        if (wF == 0) break;
        sumB += (uint64_t)t * hist[t];
        double mB = (double)sumB / (double)wB;
        double mF = (double)(sum - sumB) / (double)wF;
        double varBetween = (double)wB * (double)wF * (mB - mF) * (mB - mF);
        if (varBetween > varMax) { varMax = varBetween; thr = (uint8_t)t; }
    }
    return thr;
}

static void binarize(const uint8_t *in, uint8_t *out, uint32_t n, uint8_t thr, uint32_t *fg_px)
{
    uint32_t fg = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t v = (in[i] >= thr) ? 255u : 0u;
        out[i] = v;
        if (v) fg++;
    }
    if (fg_px) *fg_px = fg;
}

static void erode3(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w * h);
    for (uint32_t y = 1; y + 1 < h; y++)
    for (uint32_t x = 1; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        uint8_t v = 255;
        v &= in[i]; v &= in[i - 1]; v &= in[i + 1]; v &= in[i - w]; v &= in[i + w];
        v &= in[i - w - 1]; v &= in[i - w + 1]; v &= in[i + w - 1]; v &= in[i + w + 1];
        out[i] = v;
    }
}

static void dilate3(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w * h);
    for (uint32_t y = 1; y + 1 < h; y++)
    for (uint32_t x = 1; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        uint8_t v = 0;
        v |= in[i]; v |= in[i - 1]; v |= in[i + 1]; v |= in[i - w]; v |= in[i + w];
        v |= in[i - w - 1]; v |= in[i - w + 1]; v |= in[i + w - 1]; v |= in[i + w + 1];
        out[i] = v ? 255u : 0u;
    }
}

static void silhouette_outline(const uint8_t *bin, uint8_t *outline, uint32_t w, uint32_t h, uint32_t *perim, uint32_t *area)
{
    if (area) {
        uint32_t a = 0;
        for (uint32_t i = 0; i < w * h; i++) if (bin[i]) a++;
        *area = a;
    }
    erode3(bin, g_tmp2, w, h);
    uint32_t p = 0;
    for (uint32_t i = 0; i < w * h; i++) {
        outline[i] = (bin[i] && !g_tmp2[i]) ? 255u : 0u;
        if (outline[i]) p++;
    }
    if (perim) *perim = p;
}

/* ---- Canny-lite ---- */
static uint8_t quant_dir(int gx, int gy)
{
    int ax = gx < 0 ? -gx : gx, ay = gy < 0 ? -gy : gy;
    if (ay * 2 < ax) return 0;
    if (ax * 2 < ay) return 2;
    return ((gx ^ gy) >= 0) ? 1 : 3;
}

static void sobel_mag_dir(const uint8_t *in, uint16_t *mag, uint8_t *dir, uint32_t w, uint32_t h)
{
    memset(mag, 0, sizeof(uint16_t) * w * h);
    memset(dir, 0, w * h);

    for (uint32_t y = 1; y + 1 < h; y++)
    for (uint32_t x = 1; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        int p00 = in[(y - 1) * w + (x - 1)], p01 = in[(y - 1) * w + x],     p02 = in[(y - 1) * w + (x + 1)];
        int p10 = in[y * w + (x - 1)],                                     p12 = in[y * w + (x + 1)];
        int p20 = in[(y + 1) * w + (x - 1)], p21 = in[(y + 1) * w + x],     p22 = in[(y + 1) * w + (x + 1)];
        int gx = (-p00 + p02) + (-2 * p10 + 2 * p12) + (-p20 + p22);
        int gy = ( p00 + 2 * p01 + p02) + (-p20 - 2 * p21 - p22);
        int ax = gx < 0 ? -gx : gx, ay = gy < 0 ? -gy : gy;
        mag[i] = (uint16_t)(ax + ay);
        dir[i] = quant_dir(gx, gy);
    }
}

static void nonmax_suppress(const uint16_t *mag, const uint8_t *dir, uint8_t *nms, uint32_t w, uint32_t h)
{
    memset(nms, 0, w * h);
    for (uint32_t y = 1; y + 1 < h; y++)
    for (uint32_t x = 1; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        uint16_t m = mag[i], m1 = 0, m2 = 0;
        switch (dir[i]) {
            case 0:  m1 = mag[i - 1];     m2 = mag[i + 1];     break;
            case 1:  m1 = mag[i - w - 1]; m2 = mag[i + w + 1]; break;
            case 2:  m1 = mag[i - w];     m2 = mag[i + w];     break;
            default: m1 = mag[i - w + 1]; m2 = mag[i + w - 1]; break;
        }
        if (m >= m1 && m >= m2) {
            uint32_t v = ((uint32_t)m) >> 3;
            if (v > 255) v = 255;
            nms[i] = (uint8_t)v;
        }
    }
}

static void hysteresis_simple(uint8_t *edges, uint8_t low, uint8_t high, uint32_t w, uint32_t h)
{
    uint32_t n = w * h;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t v = edges[i];
        if (v >= high) edges[i] = 255;
        else if (v >= low) edges[i] = 128;
        else edges[i] = 0;
    }
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t y = 1; y + 1 < h; y++)
        for (uint32_t x = 1; x + 1 < w; x++) {
            uint32_t i = y * w + x;
            if (edges[i] != 128) continue;
            if (edges[i - 1] == 255 || edges[i + 1] == 255 || edges[i - w] == 255 || edges[i + w] == 255 ||
                edges[i - w - 1] == 255 || edges[i - w + 1] == 255 || edges[i + w - 1] == 255 || edges[i + w + 1] == 255)
                edges[i] = 255;
        }
    }
    for (uint32_t i = 0; i < n; i++) if (edges[i] != 255) edges[i] = 0;
}

static void canny_lite(const uint8_t *in, uint8_t *edges255, uint32_t w, uint32_t h, uint8_t low, uint8_t high, uint32_t *edge_px)
{
    gauss3(in, g_tmp1, w, h);
    sobel_mag_dir(g_tmp1, g_mag, g_dir, w, h);
    nonmax_suppress(g_mag, g_dir, g_tmp2, w, h);
    hysteresis_simple(g_tmp2, low, high, w, h);
    memcpy(edges255, g_tmp2, w * h);
    if (edge_px) {
        uint32_t c = 0;
        for (uint32_t i = 0; i < w * h; i++) if (edges255[i]) c++;
        *edge_px = c;
    }
}

/* ---- DoG blobs (and SIFT-like keypoints proxy) ---- */
static void dog_points_mask(const uint8_t *in, uint8_t *mask, uint32_t w, uint32_t h, uint8_t thr, uint32_t *count)
{
    gauss3(in, g_tmp1, w, h);
    gauss3(g_tmp1, g_tmp2, w, h);

    uint32_t n = w * h;
    for (uint32_t i = 0; i < n; i++) {
        int d = (int)g_tmp1[i] - (int)g_tmp2[i];
        if (d < 0) d = -d;
        if (d > 255) d = 255;
        g_tmp1[i] = (uint8_t)d;
    }

    memset(mask, 0, n);
    uint32_t c = 0;
    for (uint32_t y = 1; y + 1 < h; y++)
    for (uint32_t x = 1; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        uint8_t v = g_tmp1[i];
        if (v < thr) continue;
        if (v >= g_tmp1[i - 1] && v >= g_tmp1[i + 1] && v >= g_tmp1[i - w] && v >= g_tmp1[i + w] &&
            v >= g_tmp1[i - w - 1] && v >= g_tmp1[i - w + 1] && v >= g_tmp1[i + w - 1] && v >= g_tmp1[i + w + 1]) {
            mask[i] = 255;
            c++;
        }
    }
    if (count) *count = c;
}

/* ---- FAST corners (ORB/BRISK visualization proxy) ---- */
static inline uint8_t getp(const uint8_t *img, uint32_t w, uint32_t x, uint32_t y) { return img[y * w + x]; }

static int fast9_is_corner(const uint8_t *img, uint32_t w, uint32_t h, uint32_t x, uint32_t y, int t)
{
    if (x < 3 || y < 3 || x + 3 >= w || y + 3 >= h) return 0;
    int c = getp(img, w, x, y);
    int cb = c - t, ca = c + t;
    static const int8_t ox[16] = { 0, 1, 2, 3, 3, 3, 2, 1, 0,-1,-2,-3,-3,-3,-2,-1 };
    static const int8_t oy[16] = {-3,-3,-2,-1, 0, 1, 2, 3, 3, 3, 2, 1, 0,-1,-2,-3 };

    int p1 = getp(img, w, x + ox[0],  y + oy[0]);
    int p2 = getp(img, w, x + ox[4],  y + oy[4]);
    int p3 = getp(img, w, x + ox[8],  y + oy[8]);
    int p4 = getp(img, w, x + ox[12], y + oy[12]);

    int bright = (p1 > ca) + (p2 > ca) + (p3 > ca) + (p4 > ca);
    int dark   = (p1 < cb) + (p2 < cb) + (p3 < cb) + (p4 < cb);
    if (bright < 3 && dark < 3) return 0;

    int cnt = 0;
    for (int start = 0; start < 16; start++) {
        cnt = 0;
        for (int k = 0; k < 16; k++) {
            int idx = (start + k) & 15;
            int p = getp(img, w, x + ox[idx], y + oy[idx]);
            if (p > ca) { cnt++; if (cnt >= 9) return 1; } else cnt = 0;
        }
    }
    for (int start = 0; start < 16; start++) {
        cnt = 0;
        for (int k = 0; k < 16; k++) {
            int idx = (start + k) & 15;
            int p = getp(img, w, x + ox[idx], y + oy[idx]);
            if (p < cb) { cnt++; if (cnt >= 9) return 1; } else cnt = 0;
        }
    }
    return 0;
}

static void fast_keypoints_mask(const uint8_t *in, uint8_t *mask, uint32_t w, uint32_t h, int thr, int max_pts, uint32_t *count)
{
    memset(mask, 0, w * h);
    int c = 0;
    for (uint32_t y = 3; y + 3 < h; y++)
    for (uint32_t x = 3; x + 3 < w; x++) {
        if (fast9_is_corner(in, w, h, x, y, thr)) {
            mask[y * w + x] = 255;
            c++;
            if (c >= max_pts) goto done;
        }
    }
done:
    if (count) *count = (uint32_t)c;
}

/* ---- SURF-like Hessian proxy ---- */
static void surf_hessian_points(const uint8_t *in, uint8_t *mask, uint32_t w, uint32_t h, int thr, uint32_t *count)
{
    gauss3(in, g_tmp1, w, h);
    memset(mask, 0, w * h);
    uint32_t c = 0;
    for (uint32_t y = 1; y + 1 < h; y++)
    for (uint32_t x = 1; x + 1 < w; x++) {
        uint32_t i = y * w + x;
        int cc = g_tmp1[i];
        int dxx = (int)g_tmp1[i - 1] - 2 * cc + (int)g_tmp1[i + 1];
        int dyy = (int)g_tmp1[i - w] - 2 * cc + (int)g_tmp1[i + w];
        int dxy = ((int)g_tmp1[i + w + 1] - (int)g_tmp1[i - w + 1] - (int)g_tmp1[i + w - 1] + (int)g_tmp1[i - w - 1]) / 4;
        int det = dxx * dyy - (dxy * dxy);
        if (det > thr) { mask[i] = 255; c++; }
    }
    if (count) *count = c;
}

/* ---- HOG visualization (simple) ---- */
static void hog_vis(const uint8_t *in, uint16_t *out565, uint32_t w, uint32_t h, uint32_t *energy_out)
{
    hist_equalize(in, g_tmp1, w * h);
    gray_to_rgb565(g_tmp1, out565, w * h);
    sobel_mag_dir(g_tmp1, g_mag, g_dir, w, h);

    const uint32_t cell = 8;
    uint32_t energy = 0;

    for (uint32_t cy = 0; cy + cell <= h; cy += cell) {
        for (uint32_t cx = 0; cx + cell <= w; cx += cell) {
            uint32_t acc[4] = {0, 0, 0, 0};
            for (uint32_t yy = cy; yy < cy + cell; yy++)
            for (uint32_t xx = cx; xx < cx + cell; xx++) {
                uint32_t i = yy * w + xx;
                uint8_t d = g_dir[i] & 3u;
                uint16_t m = g_mag[i];
                acc[d] += (uint32_t)m;
                energy += m;
            }
            uint8_t best = 0;
            if (acc[1] > acc[best]) best = 1;
            if (acc[2] > acc[best]) best = 2;
            if (acc[3] > acc[best]) best = 3;

            int x0 = (int)cx + (int)cell / 2;
            int y0 = (int)cy + (int)cell / 2;
            int dx = 0, dy = 0;
            switch (best) {
                case 0: dx = 3; dy = 0; break;
                case 2: dx = 0; dy = 3; break;
                case 1: dx = 3; dy = -3; break;
                default: dx = 3; dy = 3; break;
            }
            for (int t = -3; t <= 3; t++) {
                int x = x0 + (dx * t) / 3;
                int y = y0 + (dy * t) / 3;
                if (x >= 0 && y >= 0 && (uint32_t)x < w && (uint32_t)y < h)
                    out565[(uint32_t)y * w + (uint32_t)x] = rgb565(255, 0, 0);
            }
        }
    }
    if (energy_out) *energy_out = energy;
}

/* ---------- Main ---------- */
int main(void)
{
    if (cybsp_init() != CY_RSLT_SUCCESS) die();
    __enable_irq();

    uart_init_pdl();
    dwt_init();

    const char hello[] = "CM55 IMG2 tile-stream pipeline (PDL-only, no cyhal)\r\n";
    uart_write_exact((const uint8_t*)hello, (uint32_t)(sizeof(hello) - 1u));

    while (1) {
        req2_hdr_t req;
        uart_read_exact((uint8_t*)&req, (uint32_t)sizeof(req));

        if (memcmp(req.magic, "IMG2", 4) != 0) continue;
        if (req.in_fmt != IN_FMT_GRAY10_U16) continue;

        uint32_t w = (uint32_t)req.tile_w;
        uint32_t h = (uint32_t)req.tile_h;
        if (w == 0 || h == 0 || w > MAX_TILE_W || h > MAX_TILE_H) continue;

        uint32_t n = w * h;
        uint32_t expect = n * 2u;
        if (req.len_bytes != expect) continue;

        uart_read_exact((uint8_t*)g_in10, expect);

        uint32_t t0 = dwt_cycles();
        in10_to_in8(g_in10, g_in8, n);

        /* Default metrics */
        uint32_t m0 = 0, m1 = 0, m2 = 0;

        switch (req.algo_id)
        {
            case ALG_INVERT:
                invert_u8(g_in8, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                break;

            case ALG_CONTRAST_STRETCH:
                contrast_stretch(g_in8, g_tmp1, n, &m0); /* m0=range */
                gray_to_rgb565(g_tmp1, g_out565, n);
                break;

            case ALG_HIST_EQUALIZE:
                hist_equalize(g_in8, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                break;

            case ALG_GAUSS_BLUR:
                gauss3(g_in8, g_tmp1, w, h);
                gray_to_rgb565(g_tmp1, g_out565, n);
                break;

            case ALG_UNSHARP:
                unsharp(g_in8, g_tmp1, g_tmp2, w, h, &m0); /* m0=clip_count */
                gray_to_rgb565(g_tmp2, g_out565, n);
                break;

            case ALG_ROBERTS: {
                roberts_edges(g_in8, g_tmp1, w, h);
                gray_to_rgb565(g_in8, g_out565, n);
                uint8_t thr = (uint8_t)(req.p0 ? req.p0 : 60);
                for (uint32_t i = 0; i < n; i++) { g_tmp2[i] = (g_tmp1[i] > thr) ? 255u : 0u; if (g_tmp2[i]) m0++; }
                overlay_red_where(g_tmp2, g_out565, n); /* m0=edge_px */
                break;
            }

            case ALG_SOBEL: {
                sobel_edges(g_in8, g_tmp1, w, h);
                gray_to_rgb565(g_in8, g_out565, n);
                uint8_t thr = (uint8_t)(req.p0 ? req.p0 : 50);
                for (uint32_t i = 0; i < n; i++) { g_tmp2[i] = (g_tmp1[i] > thr) ? 255u : 0u; if (g_tmp2[i]) m0++; }
                overlay_red_where(g_tmp2, g_out565, n); /* m0=edge_px */
                break;
            }

            case ALG_LAPLACIAN: {
                laplacian_edges(g_in8, g_tmp1, w, h);
                gray_to_rgb565(g_in8, g_out565, n);
                uint8_t thr = (uint8_t)(req.p0 ? req.p0 : 50);
                for (uint32_t i = 0; i < n; i++) { g_tmp2[i] = (g_tmp1[i] > thr) ? 255u : 0u; if (g_tmp2[i]) m0++; }
                overlay_red_where(g_tmp2, g_out565, n); /* m0=edge_px */
                break;
            }

            case ALG_CANNY_LITE: {
                uint8_t low  = (uint8_t)(req.p0 ? req.p0 : 30);
                uint8_t high = (uint8_t)(req.p1 ? req.p1 : 80);
                canny_lite(g_in8, g_tmp2, w, h, low, high, &m0); /* m0=edge_px */
                gray_to_rgb565(g_in8, g_out565, n);
                overlay_red_where(g_tmp2, g_out565, n);
                break;
            }

            case ALG_OTSU_BINARY: {
                uint8_t thr = (uint8_t)(req.p0 ? req.p0 : otsu_threshold(g_in8, n));
m0 = thr;
                uint32_t fg = 0;
                binarize(g_in8, g_tmp2, n, thr, &fg);
                m1 = fg; /* fg pixels */
                gray_to_rgb565(g_tmp2, g_out565, n);
                break;
            }

            case ALG_ERODE: {
                uint8_t thr = (uint8_t)(req.p0 ? req.p0 : otsu_threshold(g_in8, n));
uint32_t fg = 0;
                binarize(g_in8, g_tmp1, n, thr, &fg);
                m0 = thr; m1 = fg;
                erode3(g_tmp1, g_tmp2, w, h);
                gray_to_rgb565(g_tmp2, g_out565, n);
                break;
            }

            case ALG_DILATE: {
                uint8_t thr = (uint8_t)(req.p0 ? req.p0 : otsu_threshold(g_in8, n));
uint32_t fg = 0;
                binarize(g_in8, g_tmp1, n, thr, &fg);
                m0 = thr; m1 = fg;
                dilate3(g_tmp1, g_tmp2, w, h);
                gray_to_rgb565(g_tmp2, g_out565, n);
                break;
            }

            case ALG_SILHOUETTE_OUTLINE: {
                uint8_t thr = (uint8_t)(req.p0 ? req.p0 : otsu_threshold(g_in8, n));
                uint32_t fg = 0;
                binarize(g_in8, g_tmp1, n, thr, &fg);
                uint32_t per = 0, area = 0;
                silhouette_outline(g_tmp1, g_tmp2, w, h, &per, &area);
                gray_to_rgb565(g_tmp1, g_out565, n);
                overlay_red_where(g_tmp2, g_out565, n);
                m0 = per; m1 = area; m2 = thr;
                break;
            }

            case ALG_DOG_BLOBS: {
                uint8_t thr = (uint8_t)(req.p0 ? req.p0 : 28);
                uint32_t cnt = 0;
                hist_equalize(g_in8, g_tmp1, n);
                dog_points_mask(g_tmp1, g_tmp2, w, h, thr, &cnt);
                gray_to_rgb565(g_tmp1, g_out565, n);
                overlay_red_where(g_tmp2, g_out565, n);
                m0 = cnt;
                break;
            }

            case ALG_HOG_VIS:
                hog_vis(g_in8, g_out565, w, h, &m0); /* m0=energy */
                break;

            case ALG_ORB_FAST_KP: {
                int thr = (int)(req.p0 ? req.p0 : 20);
                int maxp = (int)(req.p1 ? req.p1 : 250);
                hist_equalize(g_in8, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                uint32_t cnt = 0;
                fast_keypoints_mask(g_tmp1, g_tmp2, w, h, thr, maxp, &cnt);
                for (uint32_t yy = 0; yy < h; yy++)
                for (uint32_t xx = 0; xx < w; xx++)
                    if (g_tmp2[yy * w + xx]) draw_red_cross(g_out565, w, h, xx, yy);
                m0 = cnt;
                break;
            }

            case ALG_BRISK_FAST_KP: {
                int thr = (int)(req.p0 ? req.p0 : 12);
                int maxp = (int)(req.p1 ? req.p1 : 400);
                hist_equalize(g_in8, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                uint32_t cnt = 0;
                fast_keypoints_mask(g_tmp1, g_tmp2, w, h, thr, maxp, &cnt);
                for (uint32_t yy = 0; yy < h; yy++)
                for (uint32_t xx = 0; xx < w; xx++)
                    if (g_tmp2[yy * w + xx]) draw_red_cross(g_out565, w, h, xx, yy);
                m0 = cnt;
                break;
            }

            case ALG_SIFT_DOG_KP: {
                uint8_t thr = (uint8_t)(req.p0 ? req.p0 : 26);
                uint32_t cnt = 0;
                hist_equalize(g_in8, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                dog_points_mask(g_tmp1, g_tmp2, w, h, thr, &cnt);
                for (uint32_t yy = 0; yy < h; yy++)
                for (uint32_t xx = 0; xx < w; xx++)
                    if (g_tmp2[yy * w + xx]) draw_red_cross(g_out565, w, h, xx, yy);
                m0 = cnt;
                break;
            }

            case ALG_SURF_HESSIAN_KP: {
                int thr = (int)(req.p0 ? req.p0 : 900);
                hist_equalize(g_in8, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                uint32_t cnt = 0;
                surf_hessian_points(g_tmp1, g_tmp2, w, h, thr, &cnt);
                for (uint32_t yy = 0; yy < h; yy++)
                for (uint32_t xx = 0; xx < w; xx++)
                    if (g_tmp2[yy * w + xx]) draw_red_cross(g_out565, w, h, xx, yy);
                m0 = cnt;
                break;
            }

            default:
                gray_to_rgb565(g_in8, g_out565, n);
                break;
        }

        uint32_t proc_us = cycles_to_us(dwt_cycles() - t0);

        resp2_hdr_t resp;
        memcpy(resp.magic, "IM2O", 4);
        resp.algo_id = req.algo_id;
        resp.out_fmt = OUT_FMT_RGB565;
        resp.r0 = 0;
        resp.full_w = req.full_w;
        resp.full_h = req.full_h;
        resp.x = req.x;
        resp.y = req.y;
        resp.tile_w = req.tile_w;
        resp.tile_h = req.tile_h;
        resp.out_len_bytes = (uint32_t)(n * 2u);
        resp.proc_us = proc_us;

        resp.ram_used =
            (uint32_t)sizeof(g_in10) + (uint32_t)sizeof(g_in8) +
            (uint32_t)sizeof(g_tmp1) + (uint32_t)sizeof(g_tmp2) +
            (uint32_t)sizeof(g_out565) + (uint32_t)sizeof(g_mag) +
            (uint32_t)sizeof(g_dir);

        resp.m0 = m0; resp.m1 = m1; resp.m2 = m2;

        uart_write_exact((const uint8_t*)&resp, (uint32_t)sizeof(resp));
        uart_write_exact((const uint8_t*)g_out565, resp.out_len_bytes);
    }
}
