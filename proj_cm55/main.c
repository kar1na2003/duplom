#include "cybsp.h"
#include "cy_pdl.h"
#include "cy_scb_uart.h"
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

/* ===================== Settings ===================== */
#define IN_FMT_GRAY8     (1u)
#define OUT_FMT_RGB565   (2u)

#define MAX_W            (160u)
#define MAX_H            (120u)
#define MAX_PIXELS       (MAX_W * MAX_H)

/* Algo IDs */
#define ALG_INVERT             (1u)
#define ALG_ROBERTS            (2u)
#define ALG_SOBEL              (3u)

#define ALG_CONTRAST_STRETCH   (10u)
#define ALG_HIST_EQUALIZE      (11u)
#define ALG_GAUSS_BLUR         (12u)
#define ALG_UNSHARP            (13u)
#define ALG_LAPLACIAN          (14u)

#define ALG_CANNY_LITE         (20u)
#define ALG_OTSU_BINARY        (21u)
#define ALG_ERODE              (22u)
#define ALG_DILATE             (23u)
#define ALG_SILHOUETTE_OUTLINE (24u)

#define ALG_DOG_BLOBS          (30u)

/* ===================== UART (PDL) ===================== */
static cy_stc_scb_uart_context_t g_uart_ctx;

static void handle_app_error(void)
{
    __disable_irq();
    while(1) {}
}

static void uart_init_pdl(void)
{
    cy_en_scb_uart_status_t st =
        Cy_SCB_UART_Init(CYBSP_DEBUG_UART_HW, &CYBSP_DEBUG_UART_config, &g_uart_ctx);
    if(st != CY_SCB_UART_SUCCESS) handle_app_error();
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

/* ===================== DWT timing ===================== */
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
    uint32_t hz = SystemCoreClock;
    if(hz == 0) hz = 1;
    return (uint32_t)(((uint64_t)cycles * 1000000ull) / (uint64_t)hz);
}

/* ===================== Protocol ===================== */
/* Request: 4 + 1 + 2 + 2 + 1 + 4 = 14 */
typedef struct __attribute__((packed)) {
    uint8_t  magic[4];  /* "IMG1" */
    uint8_t  algo_id;
    uint16_t w;
    uint16_t h;
    uint8_t  fmt;       /* 1 = GRAY8 */
    uint32_t len;       /* w*h */
} req_hdr_t;

/* Response: 4 + 1 + 2 + 2 + 1 + 4 + 4 + 4 = 22? -> actually 22, but out_fmt+out_len still 1+4, total 4+1+2+2+1+4+4+4 = 22 */
typedef struct __attribute__((packed)) {
    uint8_t  magic[4];     /* "IMGO" */
    uint8_t  algo_id;
    uint16_t w;
    uint16_t h;
    uint8_t  out_fmt;      /* 2 = RGB565 */
    uint32_t out_len;      /* w*h*2 */
    uint32_t proc_us;
    uint32_t ram_used;
} resp_hdr_t;

/* ===================== Buffers ===================== */
static uint8_t  g_in[MAX_PIXELS];          /* GRAY8 input */
static uint8_t  g_tmp1[MAX_PIXELS];        /* scratch / processed gray */
static uint8_t  g_tmp2[MAX_PIXELS];        /* scratch / binary / edges */
static uint16_t g_out565[MAX_PIXELS];      /* RGB565 output */

/* For Canny-lite: magnitude + direction */
static uint16_t g_mag[MAX_PIXELS];         /* magnitude */
static uint8_t  g_dir[MAX_PIXELS];         /* 0,1,2,3 quantized */

/* ===================== Utils ===================== */
static inline uint8_t clamp_u8(int v)
{
    if(v < 0) return 0;
    if(v > 255) return 255;
    return (uint8_t)v;
}

static inline uint16_t rgb565(uint8_t r, uint8_t g, uint8_t b)
{
    return (uint16_t)(((uint16_t)(r >> 3) << 11) | ((uint16_t)(g >> 2) << 5) | ((uint16_t)(b >> 3)));
}

static void gray_to_rgb565(const uint8_t *gray, uint16_t *out, uint32_t n)
{
    for(uint32_t i=0;i<n;i++)
    {
        uint8_t v = gray[i];
        out[i] = rgb565(v, v, v);
    }
}

static void overlay_red_where(const uint8_t *mask255, uint16_t *img565, uint32_t n)
{
    uint16_t red = rgb565(255,0,0);
    for(uint32_t i=0;i<n;i++)
        if(mask255[i]) img565[i] = red;
}

/* ===================== Basic image ops ===================== */
static void alg_invert_gray(const uint8_t *in, uint8_t *out, uint32_t n)
{
    for(uint32_t i=0;i<n;i++) out[i] = (uint8_t)(255u - in[i]);
}

static void contrast_stretch(const uint8_t *in, uint8_t *out, uint32_t n)
{
    uint8_t mn = 255, mx = 0;
    for(uint32_t i=0;i<n;i++){ uint8_t v=in[i]; if(v<mn) mn=v; if(v>mx) mx=v; }
    if(mx <= mn) { memcpy(out, in, n); return; }
    uint32_t range = (uint32_t)(mx - mn);
    for(uint32_t i=0;i<n;i++)
    {
        uint32_t v = (uint32_t)(in[i] - mn) * 255u;
        out[i] = (uint8_t)(v / range);
    }
}

static void hist_equalize(const uint8_t *in, uint8_t *out, uint32_t n)
{
    uint32_t hist[256]; memset(hist, 0, sizeof(hist));
    for(uint32_t i=0;i<n;i++) hist[in[i]]++;

    uint32_t cdf[256];
    uint32_t cum = 0;
    for(int i=0;i<256;i++){ cum += hist[i]; cdf[i] = cum; }

    /* find first non-zero cdf */
    uint32_t cdf_min = 0;
    for(int i=0;i<256;i++){ if(cdf[i] != 0){ cdf_min = cdf[i]; break; } }
    if(cdf_min == 0) { memcpy(out, in, n); return; }

    uint32_t denom = n - cdf_min;
    if(denom == 0) { memcpy(out, in, n); return; }

    for(uint32_t i=0;i<n;i++)
    {
        uint32_t v = in[i];
        uint32_t eq = (cdf[v] - cdf_min) * 255u / denom;
        if(eq > 255) eq = 255;
        out[i] = (uint8_t)eq;
    }
}

/* 3x3 Gaussian blur (kernel 1 2 1; 2 4 2; 1 2 1) / 16 */
static void gauss3(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    /* borders copy */
    memcpy(out, in, w*h);

    for(uint32_t y=1;y+1<h;y++)
    {
        for(uint32_t x=1;x+1<w;x++)
        {
            uint32_t i = y*w + x;

            int p00=in[(y-1)*w+(x-1)], p01=in[(y-1)*w+x], p02=in[(y-1)*w+(x+1)];
            int p10=in[y*w+(x-1)],     p11=in[y*w+x],     p12=in[y*w+(x+1)];
            int p20=in[(y+1)*w+(x-1)], p21=in[(y+1)*w+x], p22=in[(y+1)*w+(x+1)];

            int sum = (p00 + 2*p01 + p02) +
                      (2*p10 + 4*p11 + 2*p12) +
                      (p20 + 2*p21 + p22);

            out[i] = (uint8_t)(sum >> 4);
        }
    }
}

/* Unsharp mask: out = in + k*(in - blur), k approx 1 */
static void unsharp(const uint8_t *in, uint8_t *tmp_blur, uint8_t *out, uint32_t w, uint32_t h)
{
    gauss3(in, tmp_blur, w, h);
    uint32_t n = w*h;
    for(uint32_t i=0;i<n;i++)
    {
        int sharp = (int)in[i] + ((int)in[i] - (int)tmp_blur[i]); /* k=1 */
        out[i] = clamp_u8(sharp);
    }
}

/* Laplacian (3x3, 0 -1 0; -1 4 -1; 0 -1 0), abs, scaled */
static void laplacian_edges(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w*h);
    for(uint32_t y=1;y+1<h;y++)
    {
        for(uint32_t x=1;x+1<w;x++)
        {
            uint32_t i=y*w+x;
            int c=in[i];
            int v = 4*c - in[i-1] - in[i+1] - in[i-w] - in[i+w];
            if(v<0) v=-v;
            if(v>255) v=255;
            out[i]=(uint8_t)v;
        }
    }
}

/* Roberts & Sobel return edge intensity 0..255 in out_gray */
static void roberts_edges(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w*h);
    for(uint32_t y=0;y+1<h;y++)
    for(uint32_t x=0;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        int gx=(int)in[i] - (int)in[i+w+1];
        int gy=(int)in[i+1] - (int)in[i+w];
        int mag = (gx<0?-gx:gx) + (gy<0?-gy:gy);
        if(mag>255) mag=255;
        out[i]=(uint8_t)mag;
    }
}

static void sobel_edges(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w*h);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        int p00=in[(y-1)*w+(x-1)], p01=in[(y-1)*w+x], p02=in[(y-1)*w+(x+1)];
        int p10=in[y*w+(x-1)],                   p12=in[y*w+(x+1)];
        int p20=in[(y+1)*w+(x-1)], p21=in[(y+1)*w+x], p22=in[(y+1)*w+(x+1)];

        int gx=(-p00+p02)+(-2*p10+2*p12)+(-p20+p22);
        int gy=( p00+2*p01+p02)+(-p20-2*p21-p22);

        int ax=gx<0?-gx:gx, ay=gy<0?-gy:gy;
        int mag=ax+ay;
        mag >>= 3;
        if(mag>255) mag=255;
        out[i]=(uint8_t)mag;
    }
}

/* ===================== Otsu threshold ===================== */
static uint8_t otsu_threshold(const uint8_t *in, uint32_t n)
{
    uint32_t hist[256]; memset(hist,0,sizeof(hist));
    for(uint32_t i=0;i<n;i++) hist[in[i]]++;

    uint64_t sum = 0;
    for(int t=0;t<256;t++) sum += (uint64_t)t * (uint64_t)hist[t];

    uint64_t sumB = 0;
    uint32_t wB = 0;
    uint32_t wF = 0;
    double varMax = -1.0;
    uint8_t thr = 128;

    for(int t=0;t<256;t++)
    {
        wB += hist[t];
        if(wB == 0) continue;
        wF = (uint32_t)n - wB;
        if(wF == 0) break;

        sumB += (uint64_t)t * (uint64_t)hist[t];

        double mB = (double)sumB / (double)wB;
        double mF = (double)(sum - sumB) / (double)wF;

        double varBetween = (double)wB * (double)wF * (mB - mF) * (mB - mF);
        if(varBetween > varMax) { varMax = varBetween; thr = (uint8_t)t; }
    }
    return thr;
}

static void binarize_otsu(const uint8_t *in, uint8_t *out, uint32_t n)
{
    uint8_t t = otsu_threshold(in, n);
    for(uint32_t i=0;i<n;i++) out[i] = (in[i] >= t) ? 255u : 0u;
}

/* ===================== Morphology (binary 0/255) ===================== */
static void erode3(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w*h);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        uint8_t v=255;
        v &= in[i]; v &= in[i-1]; v &= in[i+1];
        v &= in[i-w]; v &= in[i+w];
        v &= in[i-w-1]; v &= in[i-w+1];
        v &= in[i+w-1]; v &= in[i+w+1];
        out[i] = v;
    }
}

static void dilate3(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out, 0, w*h);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        uint8_t v=0;
        v |= in[i]; v |= in[i-1]; v |= in[i+1];
        v |= in[i-w]; v |= in[i+w];
        v |= in[i-w-1]; v |= in[i-w+1];
        v |= in[i+w-1]; v |= in[i+w+1];
        out[i] = v ? 255u : 0u;
    }
}

/* Outline: mask = binary AND NOT(erode(binary)) */
static void silhouette_outline(const uint8_t *binary, uint8_t *outline, uint32_t w, uint32_t h)
{
    erode3(binary, g_tmp2, w, h); /* reuse scratch */
    uint32_t n=w*h;
    for(uint32_t i=0;i<n;i++)
    {
        uint8_t a = binary[i];
        uint8_t b = g_tmp2[i];
        outline[i] = (a && !b) ? 255u : 0u;
    }
}

/* ===================== Canny-lite ===================== */
/* quantize direction to 4 bins */
static uint8_t quant_dir(int gx, int gy)
{
    int ax = gx<0?-gx:gx;
    int ay = gy<0?-gy:gy;

    /* avoid atan: compare slopes */
    /* bins: 0=0deg,1=45,2=90,3=135 */
    if(ay * 2 < ax) return 0;
    if(ax * 2 < ay) return 2;
    /* near diagonal */
    return ((gx ^ gy) >= 0) ? 1 : 3; /* same sign -> 45, else 135 */
}

static void sobel_mag_dir(const uint8_t *in, uint16_t *mag, uint8_t *dir, uint32_t w, uint32_t h)
{
    memset(mag, 0, sizeof(uint16_t)*w*h);
    memset(dir, 0, w*h);

    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;

        int p00=in[(y-1)*w+(x-1)], p01=in[(y-1)*w+x], p02=in[(y-1)*w+(x+1)];
        int p10=in[y*w+(x-1)],                   p12=in[y*w+(x+1)];
        int p20=in[(y+1)*w+(x-1)], p21=in[(y+1)*w+x], p22=in[(y+1)*w+(x+1)];

        int gx=(-p00+p02)+(-2*p10+2*p12)+(-p20+p22);
        int gy=( p00+2*p01+p02)+(-p20-2*p21-p22);

        int ax=gx<0?-gx:gx, ay=gy<0?-gy:gy;
        uint16_t m = (uint16_t)(ax + ay); /* 0..~2040 */
        mag[i]=m;
        dir[i]=quant_dir(gx,gy);
    }
}

static void nonmax_suppress(const uint16_t *mag, const uint8_t *dir, uint8_t *nms, uint32_t w, uint32_t h)
{
    memset(nms, 0, w*h);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        uint16_t m = mag[i];
        uint16_t m1=0,m2=0;

        switch(dir[i])
        {
            case 0:  m1=mag[i-1];   m2=mag[i+1];   break;
            case 1:  m1=mag[i-w-1]; m2=mag[i+w+1]; break;
            case 2:  m1=mag[i-w];   m2=mag[i+w];   break;
            default: m1=mag[i-w+1]; m2=mag[i+w-1]; break;
        }

        if(m >= m1 && m >= m2)
        {
            /* scale to 0..255 roughly */
            uint32_t v = (uint32_t)m >> 3; /* /8 */
            if(v>255) v=255;
            nms[i]=(uint8_t)v;
        }
    }
}

/* simplified hysteresis: promote weak if neighbor strong (2 passes) */
static void hysteresis_simple(uint8_t *edges, uint8_t low, uint8_t high, uint32_t w, uint32_t h)
{
    uint32_t n=w*h;
    /* classify */
    for(uint32_t i=0;i<n;i++)
    {
        uint8_t v=edges[i];
        if(v >= high) edges[i]=255;
        else if(v >= low) edges[i]=128; /* weak */
        else edges[i]=0;
    }

    for(int pass=0; pass<2; pass++)
    {
        for(uint32_t y=1;y+1<h;y++)
        for(uint32_t x=1;x+1<w;x++)
        {
            uint32_t i=y*w+x;
            if(edges[i] != 128) continue;

            /* if any neighbor strong -> strong */
            if(edges[i-1]==255 || edges[i+1]==255 || edges[i-w]==255 || edges[i+w]==255 ||
               edges[i-w-1]==255 || edges[i-w+1]==255 || edges[i+w-1]==255 || edges[i+w+1]==255)
            {
                edges[i]=255;
            }
        }
    }

    /* drop remaining weak */
    for(uint32_t i=0;i<n;i++)
        if(edges[i] != 255) edges[i]=0;
}

static void canny_lite(const uint8_t *in, uint8_t *edges255, uint32_t w, uint32_t h)
{
    /* 1) blur */
    gauss3(in, g_tmp1, w, h);

    /* 2) mag + dir */
    sobel_mag_dir(g_tmp1, g_mag, g_dir, w, h);

    /* 3) NMS -> g_tmp2 */
    nonmax_suppress(g_mag, g_dir, g_tmp2, w, h);

    /* 4) thresholds + hysteresis */
    hysteresis_simple(g_tmp2, 30, 80, w, h);

    memcpy(edges255, g_tmp2, w*h);
}

/* ===================== DoG blobs (very simplified) ===================== */
static void dog_blobs_mark(const uint8_t *in, uint8_t *bg, uint8_t *marks, uint32_t w, uint32_t h)
{
    /* bg = equalized for better visibility */
    hist_equalize(in, bg, w*h);

    /* blur sigma1 approx: gauss3 once; sigma2 approx: gauss3 twice */
    gauss3(in, g_tmp1, w, h);        /* g1 */
    gauss3(g_tmp1, g_tmp2, w, h);    /* g2 */

    /* DoG = g1 - g2 (take abs) -> reuse marks as intensity */
    uint32_t n=w*h;
    for(uint32_t i=0;i<n;i++)
    {
        int d = (int)g_tmp1[i] - (int)g_tmp2[i];
        if(d<0) d=-d;
        if(d>255) d=255;
        marks[i]=(uint8_t)d;
    }

    /* detect local maxima above threshold and mark */
    uint8_t thr = 35;
    memset(g_tmp2, 0, n); /* g_tmp2 becomes point-mask */
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        uint8_t v=marks[i];
        if(v < thr) continue;

        /* local max in 8-neighborhood */
        if(v >= marks[i-1] && v >= marks[i+1] &&
           v >= marks[i-w] && v >= marks[i+w] &&
           v >= marks[i-w-1] && v >= marks[i-w+1] &&
           v >= marks[i+w-1] && v >= marks[i+w+1])
        {
            g_tmp2[i]=255;
        }
    }

    /* output: background gray (bg) + red dots (g_tmp2) */
    /* marks param not used further */
}

/* ===================== Main ===================== */
int main(void)
{
    cy_rslt_t result = cybsp_init();
    if(result != CY_RSLT_SUCCESS) handle_app_error();
    __enable_irq();

    uart_init_pdl();
    dwt_init();

    const char hello[] = "CM55 IMG pipeline v2 (RGB565 out)\r\n";
    uart_write_exact((const uint8_t*)hello, (uint32_t)(sizeof(hello)-1u));

    while(1)
    {
        req_hdr_t req;
        uart_read_exact((uint8_t*)&req, (uint32_t)sizeof(req));

        if(memcmp(req.magic, "IMG1", 4) != 0) continue;
        if(req.fmt != IN_FMT_GRAY8) continue;

        uint32_t w = (uint32_t)req.w;
        uint32_t h = (uint32_t)req.h;
        uint32_t n = w*h;
        if(w==0 || h==0 || w>MAX_W || h>MAX_H) continue;
        if(req.len != n) continue;

        uart_read_exact(g_in, (uint32_t)n);

        uint32_t t0 = dwt_cycles();

        /* working outputs:
           - g_tmp1 : processed gray or bg gray
           - g_tmp2 : mask/edges/binary
           - g_out565 : final rgb565
        */
        memset(g_tmp2, 0, n);

        switch(req.algo_id)
        {
            case ALG_INVERT:
                alg_invert_gray(g_in, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                break;

            case ALG_ROBERTS:
                roberts_edges(g_in, g_tmp1, w, h);
                /* show as gray + red overlay on strong edges */
                gray_to_rgb565(g_in, g_out565, n);
                for(uint32_t i=0;i<n;i++) g_tmp2[i] = (g_tmp1[i] > 80) ? 255u : 0u;
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            case ALG_SOBEL:
                sobel_edges(g_in, g_tmp1, w, h);
                gray_to_rgb565(g_in, g_out565, n);
                for(uint32_t i=0;i<n;i++) g_tmp2[i] = (g_tmp1[i] > 60) ? 255u : 0u;
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            case ALG_CONTRAST_STRETCH:
                contrast_stretch(g_in, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                break;

            case ALG_HIST_EQUALIZE:
                hist_equalize(g_in, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                break;

            case ALG_GAUSS_BLUR:
                gauss3(g_in, g_tmp1, w, h);
                gray_to_rgb565(g_tmp1, g_out565, n);
                break;

            case ALG_UNSHARP:
                unsharp(g_in, g_tmp1, g_tmp2, w, h); /* tmp1=blur, tmp2=sharp */
                gray_to_rgb565(g_tmp2, g_out565, n);
                break;

            case ALG_LAPLACIAN:
                laplacian_edges(g_in, g_tmp1, w, h);
                /* overlay red where laplacian strong */
                gray_to_rgb565(g_in, g_out565, n);
                for(uint32_t i=0;i<n;i++) g_tmp2[i] = (g_tmp1[i] > 60) ? 255u : 0u;
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            case ALG_CANNY_LITE:
                canny_lite(g_in, g_tmp2, w, h); /* edges in g_tmp2 */
                gray_to_rgb565(g_in, g_out565, n);
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            case ALG_OTSU_BINARY:
                binarize_otsu(g_in, g_tmp2, n); /* binary in tmp2 */
                gray_to_rgb565(g_tmp2, g_out565, n);
                break;

            case ALG_ERODE:
                binarize_otsu(g_in, g_tmp1, n);
                erode3(g_tmp1, g_tmp2, w, h);
                gray_to_rgb565(g_tmp2, g_out565, n);
                break;

            case ALG_DILATE:
                binarize_otsu(g_in, g_tmp1, n);
                dilate3(g_tmp1, g_tmp2, w, h);
                gray_to_rgb565(g_tmp2, g_out565, n);
                break;

            case ALG_SILHOUETTE_OUTLINE:
                binarize_otsu(g_in, g_tmp1, n);               /* binary */
                silhouette_outline(g_tmp1, g_tmp2, w, h);     /* outline mask */
                /* show filled silhouette as gray + outline red */
                gray_to_rgb565(g_tmp1, g_out565, n);
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            case ALG_DOG_BLOBS:
                /* bg in tmp1, marks in tmp2 */
                dog_blobs_mark(g_in, g_tmp1, g_tmp2, w, h);
                gray_to_rgb565(g_tmp1, g_out565, n);
                overlay_red_where(g_tmp2, g_out565, n); /* red dots */
                break;

            default:
                /* default: just show input */
                gray_to_rgb565(g_in, g_out565, n);
                break;
        }

        uint32_t proc_us = cycles_to_us(dwt_cycles() - t0);

        resp_hdr_t resp;
        memcpy(resp.magic, "IMGO", 4);
        resp.algo_id  = req.algo_id;
        resp.w        = req.w;
        resp.h        = req.h;
        resp.out_fmt  = OUT_FMT_RGB565;
        resp.out_len  = (uint32_t)(n * 2u);
        resp.proc_us  = proc_us;

        /* rough RAM used by our static buffers */
        resp.ram_used = (uint32_t)sizeof(g_in) +
                        (uint32_t)sizeof(g_tmp1) +
                        (uint32_t)sizeof(g_tmp2) +
                        (uint32_t)sizeof(g_out565) +
                        (uint32_t)sizeof(g_mag) +
                        (uint32_t)sizeof(g_dir);

        uart_write_exact((const uint8_t*)&resp, (uint32_t)sizeof(resp));
        uart_write_exact((const uint8_t*)g_out565, resp.out_len);
    }
}
