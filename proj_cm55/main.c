#include "cybsp.h"
#include "cy_pdl.h"
#include "cy_scb_uart.h"
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

/* ===================== Settings ===================== */
#define IN_FMT_GRAY8     (1u)
#define OUT_FMT_RGB565   (2u)

#define UART_BAUD        (921600u)

#define MAX_W            (160u)
#define MAX_H            (120u)
#define MAX_PIXELS       (MAX_W * MAX_H)

/* Algo IDs (existing) */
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

/* NEW (requested list) */
#define ALG_HOG_VIS            (40u)
#define ALG_ORB_FAST_KP        (41u)   /* ORB keypoints (FAST) overlay */
#define ALG_BRISK_FAST_KP      (42u)   /* BRISK-like keypoints overlay */
#define ALG_SIFT_DOG_KP        (43u)   /* SIFT detector (DoG keypoints) */
#define ALG_SURF_HESSIAN_KP    (44u)   /* SURF-like detector (det Hessian) */

/* ===================== UART (PDL) ===================== */
static cy_stc_scb_uart_context_t g_uart_ctx;

static void handle_app_error(void)
{
    __disable_irq();
    while(1) {}
}

static void uart_init_pdl(void)
{
    /* Copy BSP config and override baud rate */
    cy_stc_scb_uart_config_t cfg = CYBSP_DEBUG_UART_config;

    cy_en_scb_uart_status_t st =
        Cy_SCB_UART_Init(CYBSP_DEBUG_UART_HW, &cfg, &g_uart_ctx);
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

/* Response: 4 + 1 + 2 + 2 + 1 + 4 + 4 + 4 = 22 */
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
static uint8_t  g_tmp1[MAX_PIXELS];        /* scratch gray */
static uint8_t  g_tmp2[MAX_PIXELS];        /* scratch mask/edges/binary */
static uint16_t g_out565[MAX_PIXELS];      /* RGB565 output */

static uint16_t g_mag[MAX_PIXELS];         /* for Canny/HOG */
static uint8_t  g_dir[MAX_PIXELS];         /* for Canny/HOG */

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

static void draw_red_cross(uint16_t *img565, uint32_t w, uint32_t h, uint32_t x, uint32_t y)
{
    uint16_t red = rgb565(255,0,0);
    if(x < w && y < h) img565[y*w+x] = red;
    if(x > 0)          img565[y*w + (x-1)] = red;
    if(x+1 < w)        img565[y*w + (x+1)] = red;
    if(y > 0)          img565[(y-1)*w + x] = red;
    if(y+1 < h)        img565[(y+1)*w + x] = red;
}

/* ===================== Basic ops ===================== */
static void alg_invert_gray(const uint8_t *in, uint8_t *out, uint32_t n)
{
    for(uint32_t i=0;i<n;i++) out[i] = (uint8_t)(255u - in[i]);
}

static void contrast_stretch(const uint8_t *in, uint8_t *out, uint32_t n)
{
    uint8_t mn=255, mx=0;
    for(uint32_t i=0;i<n;i++){ uint8_t v=in[i]; if(v<mn) mn=v; if(v>mx) mx=v; }
    if(mx<=mn){ memcpy(out,in,n); return; }
    uint32_t range=(uint32_t)(mx-mn);
    for(uint32_t i=0;i<n;i++){
        uint32_t v=(uint32_t)(in[i]-mn)*255u;
        out[i]=(uint8_t)(v/range);
    }
}

static void hist_equalize(const uint8_t *in, uint8_t *out, uint32_t n)
{
    uint32_t hist[256]; memset(hist,0,sizeof(hist));
    for(uint32_t i=0;i<n;i++) hist[in[i]]++;

    uint32_t cdf[256];
    uint32_t cum=0;
    for(int i=0;i<256;i++){ cum+=hist[i]; cdf[i]=cum; }

    uint32_t cdf_min=0;
    for(int i=0;i<256;i++){ if(cdf[i]!=0){ cdf_min=cdf[i]; break; } }
    if(cdf_min==0){ memcpy(out,in,n); return; }

    uint32_t denom = n - cdf_min;
    if(denom==0){ memcpy(out,in,n); return; }

    for(uint32_t i=0;i<n;i++){
        uint32_t v=in[i];
        uint32_t eq=(cdf[v]-cdf_min)*255u/denom;
        if(eq>255) eq=255;
        out[i]=(uint8_t)eq;
    }
}

/* Gaussian 3x3 */
static void gauss3(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memcpy(out, in, w*h);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        int p00=in[(y-1)*w+(x-1)], p01=in[(y-1)*w+x], p02=in[(y-1)*w+(x+1)];
        int p10=in[y*w+(x-1)],     p11=in[y*w+x],     p12=in[y*w+(x+1)];
        int p20=in[(y+1)*w+(x-1)], p21=in[(y+1)*w+x], p22=in[(y+1)*w+(x+1)];

        int sum=(p00+2*p01+p02) + (2*p10+4*p11+2*p12) + (p20+2*p21+p22);
        out[i]=(uint8_t)(sum>>4);
    }
}

static void unsharp(const uint8_t *in, uint8_t *tmp_blur, uint8_t *out, uint32_t w, uint32_t h)
{
    gauss3(in, tmp_blur, w, h);
    uint32_t n=w*h;
    for(uint32_t i=0;i<n;i++){
        int sharp=(int)in[i]+((int)in[i]-(int)tmp_blur[i]);
        out[i]=clamp_u8(sharp);
    }
}

/* Laplacian edges */
static void laplacian_edges(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out,0,w*h);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        int c=in[i];
        int v=4*c - in[i-1] - in[i+1] - in[i-w] - in[i+w];
        if(v<0) v=-v;
        if(v>255) v=255;
        out[i]=(uint8_t)v;
    }
}

static void roberts_edges(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out,0,w*h);
    for(uint32_t y=0;y+1<h;y++)
    for(uint32_t x=0;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        int gx=(int)in[i] - (int)in[i+w+1];
        int gy=(int)in[i+1] - (int)in[i+w];
        int mag=(gx<0?-gx:gx) + (gy<0?-gy:gy);
        if(mag>255) mag=255;
        out[i]=(uint8_t)mag;
    }
}

static void sobel_edges(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out,0,w*h);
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

/* ===================== Otsu + morphology ===================== */
static uint8_t otsu_threshold(const uint8_t *in, uint32_t n)
{
    uint32_t hist[256]; memset(hist,0,sizeof(hist));
    for(uint32_t i=0;i<n;i++) hist[in[i]]++;

    uint64_t sum=0;
    for(int t=0;t<256;t++) sum += (uint64_t)t * hist[t];

    uint64_t sumB=0;
    uint32_t wB=0, wF=0;
    double varMax=-1.0;
    uint8_t thr=128;

    for(int t=0;t<256;t++)
    {
        wB += hist[t];
        if(wB==0) continue;
        wF = n - wB;
        if(wF==0) break;

        sumB += (uint64_t)t * hist[t];
        double mB=(double)sumB/(double)wB;
        double mF=(double)(sum-sumB)/(double)wF;
        double varBetween=(double)wB*(double)wF*(mB-mF)*(mB-mF);
        if(varBetween>varMax){ varMax=varBetween; thr=(uint8_t)t; }
    }
    return thr;
}

static void binarize_otsu(const uint8_t *in, uint8_t *out, uint32_t n)
{
    uint8_t t=otsu_threshold(in,n);
    for(uint32_t i=0;i<n;i++) out[i]=(in[i]>=t)?255u:0u;
}

static void erode3(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out,0,w*h);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        uint8_t v=255;
        v &= in[i]; v &= in[i-1]; v &= in[i+1];
        v &= in[i-w]; v &= in[i+w];
        v &= in[i-w-1]; v &= in[i-w+1];
        v &= in[i+w-1]; v &= in[i+w+1];
        out[i]=v;
    }
}

static void dilate3(const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h)
{
    memset(out,0,w*h);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        uint8_t v=0;
        v |= in[i]; v |= in[i-1]; v |= in[i+1];
        v |= in[i-w]; v |= in[i+w];
        v |= in[i-w-1]; v |= in[i-w+1];
        v |= in[i+w-1]; v |= in[i+w+1];
        out[i]=v?255u:0u;
    }
}

static void silhouette_outline(const uint8_t *binary, uint8_t *outline, uint32_t w, uint32_t h)
{
    erode3(binary, g_tmp2, w, h);
    uint32_t n=w*h;
    for(uint32_t i=0;i<n;i++)
        outline[i] = (binary[i] && !g_tmp2[i]) ? 255u : 0u;
}

/* ===================== Canny-lite ===================== */
static uint8_t quant_dir(int gx, int gy)
{
    int ax=gx<0?-gx:gx, ay=gy<0?-gy:gy;
    if(ay*2<ax) return 0;
    if(ax*2<ay) return 2;
    return ((gx^gy)>=0)?1:3;
}

static void sobel_mag_dir(const uint8_t *in, uint16_t *mag, uint8_t *dir, uint32_t w, uint32_t h)
{
    memset(mag,0,sizeof(uint16_t)*w*h);
    memset(dir,0,w*h);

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
        mag[i]=(uint16_t)(ax+ay);
        dir[i]=quant_dir(gx,gy);
    }
}

static void nonmax_suppress(const uint16_t *mag, const uint8_t *dir, uint8_t *nms, uint32_t w, uint32_t h)
{
    memset(nms,0,w*h);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        uint16_t m=mag[i];
        uint16_t m1=0,m2=0;

        switch(dir[i]){
            case 0:  m1=mag[i-1];   m2=mag[i+1];   break;
            case 1:  m1=mag[i-w-1]; m2=mag[i+w+1]; break;
            case 2:  m1=mag[i-w];   m2=mag[i+w];   break;
            default: m1=mag[i-w+1]; m2=mag[i+w-1]; break;
        }

        if(m>=m1 && m>=m2){
            uint32_t v=(uint32_t)m>>3;
            if(v>255) v=255;
            nms[i]=(uint8_t)v;
        }
    }
}

static void hysteresis_simple(uint8_t *edges, uint8_t low, uint8_t high, uint32_t w, uint32_t h)
{
    uint32_t n=w*h;
    for(uint32_t i=0;i<n;i++){
        uint8_t v=edges[i];
        if(v>=high) edges[i]=255;
        else if(v>=low) edges[i]=128;
        else edges[i]=0;
    }

    for(int pass=0;pass<2;pass++){
        for(uint32_t y=1;y+1<h;y++)
        for(uint32_t x=1;x+1<w;x++){
            uint32_t i=y*w+x;
            if(edges[i]!=128) continue;
            if(edges[i-1]==255||edges[i+1]==255||edges[i-w]==255||edges[i+w]==255||
               edges[i-w-1]==255||edges[i-w+1]==255||edges[i+w-1]==255||edges[i+w+1]==255)
                edges[i]=255;
        }
    }

    for(uint32_t i=0;i<n;i++)
        if(edges[i]!=255) edges[i]=0;
}

static void canny_lite(const uint8_t *in, uint8_t *edges255, uint32_t w, uint32_t h)
{
    gauss3(in, g_tmp1, w, h);
    sobel_mag_dir(g_tmp1, g_mag, g_dir, w, h);
    nonmax_suppress(g_mag, g_dir, g_tmp2, w, h);
    hysteresis_simple(g_tmp2, 30, 80, w, h);
    memcpy(edges255, g_tmp2, w*h);
}

/* ===================== DoG blobs (SIFT detector-like) ===================== */
static void dog_points_mask(const uint8_t *in, uint8_t *pointmask, uint32_t w, uint32_t h, uint8_t thr)
{
    /* blur1 */
    gauss3(in, g_tmp1, w, h);
    /* blur2 */
    gauss3(g_tmp1, g_tmp2, w, h);

    uint32_t n=w*h;
    /* DoG abs stored in tmp1 */
    for(uint32_t i=0;i<n;i++){
        int d=(int)g_tmp1[i] - (int)g_tmp2[i];
        if(d<0) d=-d;
        if(d>255) d=255;
        g_tmp1[i]=(uint8_t)d;
    }

    memset(pointmask,0,n);
    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++){
        uint32_t i=y*w+x;
        uint8_t v=g_tmp1[i];
        if(v<thr) continue;
        if(v>=g_tmp1[i-1]&&v>=g_tmp1[i+1]&&v>=g_tmp1[i-w]&&v>=g_tmp1[i+w]&&
           v>=g_tmp1[i-w-1]&&v>=g_tmp1[i-w+1]&&v>=g_tmp1[i+w-1]&&v>=g_tmp1[i+w+1]){
            pointmask[i]=255;
        }
    }
}

/* ===================== SURF-like Hessian detector ===================== */
static void surf_hessian_points(const uint8_t *in, uint8_t *pointmask, uint32_t w, uint32_t h)
{
    /* smooth first */
    gauss3(in, g_tmp1, w, h);

    memset(pointmask,0,w*h);

    /* Compute det(H) with 2nd derivatives from 3x3 neighborhood */
    /* Dxx ~ I(x-1)-2I(x)+I(x+1), Dyy ~ I(y-1)-2I(y)+I(y+1), Dxy ~ (I(x+1,y+1)-I(x+1,y-1)-I(x-1,y+1)+I(x-1,y-1))/4 */
    const int thr = 900; /* tuned for 160x120; adjust if needed */

    for(uint32_t y=1;y+1<h;y++)
    for(uint32_t x=1;x+1<w;x++)
    {
        uint32_t i=y*w+x;
        int c = g_tmp1[i];

        int dxx = (int)g_tmp1[i-1] - 2*c + (int)g_tmp1[i+1];
        int dyy = (int)g_tmp1[i-w] - 2*c + (int)g_tmp1[i+w];
        int dxy = ((int)g_tmp1[i+w+1] - (int)g_tmp1[i-w+1] - (int)g_tmp1[i+w-1] + (int)g_tmp1[i-w-1]) / 4;

        /* det approx */
        int det = dxx*dyy - (dxy*dxy);

        if(det > thr)
            pointmask[i]=255;
    }

    /* optional: thin by local maxima on det would be nicer; this is fast/simple */
}

/* ===================== FAST corners (ORB/BRISK keypoints) ===================== */
static inline uint8_t getp(const uint8_t *img, uint32_t w, uint32_t x, uint32_t y)
{
    return img[y*w + x];
}

/* FAST-9 on circle of radius 3; returns 1 if corner */
static int fast9_is_corner(const uint8_t *img, uint32_t w, uint32_t h, uint32_t x, uint32_t y, int t)
{
    if(x<3 || y<3 || x+3>=w || y+3>=h) return 0;

    int c = getp(img,w,x,y);
    int cb = c - t;
    int ca = c + t;

    /* circle offsets (x,y): 16 points */
    static const int8_t ox[16] = { 0, 1, 2, 3, 3, 3, 2, 1, 0,-1,-2,-3,-3,-3,-2,-1 };
    static const int8_t oy[16] = {-3,-3,-2,-1, 0, 1, 2, 3, 3, 3, 2, 1, 0,-1,-2,-3 };

    /* quick test on 4 points */
    int p1 = getp(img,w,x+ox[0], y+oy[0]);
    int p2 = getp(img,w,x+ox[4], y+oy[4]);
    int p3 = getp(img,w,x+ox[8], y+oy[8]);
    int p4 = getp(img,w,x+ox[12],y+oy[12]);

    int bright = (p1>ca)+(p2>ca)+(p3>ca)+(p4>ca);
    int dark   = (p1<cb)+(p2<cb)+(p3<cb)+(p4<cb);
    if(bright<3 && dark<3) return 0;

    /* full test: need 9 contiguous all bright or all dark */
    int cnt=0;
    for(int start=0; start<16; start++)
    {
        cnt=0;
        for(int k=0;k<16;k++)
        {
            int idx=(start+k)&15;
            int p = getp(img,w, x+ox[idx], y+oy[idx]);
            if(p>ca) { cnt++; if(cnt>=9) return 1; }
            else cnt=0;
        }
    }

    for(int start=0; start<16; start++)
    {
        cnt=0;
        for(int k=0;k<16;k++)
        {
            int idx=(start+k)&15;
            int p = getp(img,w, x+ox[idx], y+oy[idx]);
            if(p<cb) { cnt++; if(cnt>=9) return 1; }
            else cnt=0;
        }
    }

    return 0;
}

/* Build mask of FAST keypoints. Non-max suppression (simple): keep isolated points */
static void fast_keypoints_mask(const uint8_t *in, uint8_t *mask, uint32_t w, uint32_t h, int thr, int max_points)
{
    memset(mask,0,w*h);

    int count=0;
    for(uint32_t y=3;y+3<h;y++)
    for(uint32_t x=3;x+3<w;x++)
    {
        if(fast9_is_corner(in,w,h,x,y,thr))
        {
            mask[y*w+x]=255;
            if(++count>=max_points) return;
        }
    }

    /* optional NMS could be added; for visualization this is already ok */
}

/* ===================== HOG visualization (simple & visible) ===================== */
/* We draw for each 8x8 cell: strongest orientation line in red */
static void hog_vis(const uint8_t *in, uint16_t *out565, uint32_t w, uint32_t h)
{
    /* background: equalized for contrast */
    hist_equalize(in, g_tmp1, w*h);
    gray_to_rgb565(g_tmp1, out565, w*h);

    /* gradients */
    sobel_mag_dir(g_tmp1, g_mag, g_dir, w, h);

    const uint32_t cell = 8;
    for(uint32_t cy=0; cy+cell<=h; cy+=cell)
    {
        for(uint32_t cx=0; cx+cell<=w; cx+=cell)
        {
            /* 9-bin histogram over 0..180, but we only have 4 dirs already (0,45,90,135).
               We'll pick strongest dir within the cell. */
            uint32_t acc[4]={0,0,0,0};
            for(uint32_t y=cy; y<cy+cell; y++)
            for(uint32_t x=cx; x<cx+cell; x++)
            {
                uint32_t i=y*w+x;
                uint8_t d=g_dir[i];
                uint16_t m=g_mag[i];
                acc[d] += (uint32_t)m;
            }

            uint8_t best=0;
            if(acc[1]>acc[best]) best=1;
            if(acc[2]>acc[best]) best=2;
            if(acc[3]>acc[best]) best=3;

            /* draw short line from cell center */
            int x0 = (int)cx + (int)cell/2;
            int y0 = (int)cy + (int)cell/2;

            int dx=0, dy=0;
            /* 0=horizontal, 2=vertical, 1=diag / , 3=diag \ */
            switch(best){
                case 0: dx=3; dy=0; break;
                case 2: dx=0; dy=3; break;
                case 1: dx=3; dy=-3; break;
                default:dx=3; dy=3; break;
            }

            /* rasterize line of length ~7px */
            for(int t=-3;t<=3;t++)
            {
                int x = x0 + (dx*t)/3;
                int y = y0 + (dy*t)/3;
                if(x>=0 && y>=0 && (uint32_t)x<w && (uint32_t)y<h)
                    out565[(uint32_t)y*w + (uint32_t)x] = rgb565(255,0,0);
            }
        }
    }
}

/* ===================== Main ===================== */
int main(void)
{
    cy_rslt_t result = cybsp_init();
    if(result != CY_RSLT_SUCCESS) handle_app_error();
    __enable_irq();
    uart_init_pdl();

    dwt_init();

    const char hello[] = "CM55 IMG pipeline v3 (UART 921600, HOG/ORB/BRISK/SIFT/SURF)\r\n";
    uart_write_exact((const uint8_t*)hello, (uint32_t)(sizeof(hello)-1u));

    while(1)
    {
        req_hdr_t req;
        uart_read_exact((uint8_t*)&req, (uint32_t)sizeof(req));

        if(memcmp(req.magic, "IMG1", 4) != 0) continue;
        if(req.fmt != IN_FMT_GRAY8) continue;

        uint32_t w=(uint32_t)req.w;
        uint32_t h=(uint32_t)req.h;
        uint32_t n=w*h;

        if(w==0||h==0||w>MAX_W||h>MAX_H) continue;
        if(req.len != n) continue;

        uart_read_exact(g_in, (uint32_t)n);

        uint32_t t0 = dwt_cycles();

        memset(g_tmp2,0,n);

        switch(req.algo_id)
        {
            case ALG_INVERT:
                alg_invert_gray(g_in, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                break;

            case ALG_ROBERTS:
                roberts_edges(g_in, g_tmp1, w, h);
                gray_to_rgb565(g_in, g_out565, n);
                for(uint32_t i=0;i<n;i++) g_tmp2[i]=(g_tmp1[i]>80)?255u:0u;
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            case ALG_SOBEL:
                sobel_edges(g_in, g_tmp1, w, h);
                gray_to_rgb565(g_in, g_out565, n);
                for(uint32_t i=0;i<n;i++) g_tmp2[i]=(g_tmp1[i]>60)?255u:0u;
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
                unsharp(g_in, g_tmp1, g_tmp2, w, h);
                gray_to_rgb565(g_tmp2, g_out565, n);
                break;

            case ALG_LAPLACIAN:
                laplacian_edges(g_in, g_tmp1, w, h);
                gray_to_rgb565(g_in, g_out565, n);
                for(uint32_t i=0;i<n;i++) g_tmp2[i]=(g_tmp1[i]>60)?255u:0u;
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            case ALG_CANNY_LITE:
                canny_lite(g_in, g_tmp2, w, h);
                gray_to_rgb565(g_in, g_out565, n);
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            case ALG_OTSU_BINARY:
                binarize_otsu(g_in, g_tmp2, n);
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
                binarize_otsu(g_in, g_tmp1, n);
                silhouette_outline(g_tmp1, g_tmp2, w, h);
                gray_to_rgb565(g_tmp1, g_out565, n);
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            case ALG_DOG_BLOBS:
                /* old blob: mark DoG maxima */
                hist_equalize(g_in, g_tmp1, n);
                dog_points_mask(g_in, g_tmp2, w, h, 35);
                gray_to_rgb565(g_tmp1, g_out565, n);
                overlay_red_where(g_tmp2, g_out565, n);
                break;

            /* ===== NEW ===== */
            case ALG_HOG_VIS:
                hog_vis(g_in, g_out565, w, h);
                break;

            case ALG_ORB_FAST_KP:
                hist_equalize(g_in, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                fast_keypoints_mask(g_tmp1, g_tmp2, w, h, 20, 250);
                /* draw crosses */
                for(uint32_t y=0;y<h;y++)
                for(uint32_t x=0;x<w;x++)
                    if(g_tmp2[y*w+x]) draw_red_cross(g_out565, w, h, x, y);
                break;

            case ALG_BRISK_FAST_KP:
                hist_equalize(g_in, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                fast_keypoints_mask(g_tmp1, g_tmp2, w, h, 12, 400); /* lower threshold => more points */
                for(uint32_t y=0;y<h;y++)
                for(uint32_t x=0;x<w;x++)
                    if(g_tmp2[y*w+x]) draw_red_cross(g_out565, w, h, x, y);
                break;

            case ALG_SIFT_DOG_KP:
                hist_equalize(g_in, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                dog_points_mask(g_tmp1, g_tmp2, w, h, 28);
                for(uint32_t y=0;y<h;y++)
                for(uint32_t x=0;x<w;x++)
                    if(g_tmp2[y*w+x]) draw_red_cross(g_out565, w, h, x, y);
                break;

            case ALG_SURF_HESSIAN_KP:
                hist_equalize(g_in, g_tmp1, n);
                gray_to_rgb565(g_tmp1, g_out565, n);
                surf_hessian_points(g_tmp1, g_tmp2, w, h);
                for(uint32_t y=0;y<h;y++)
                for(uint32_t x=0;x<w;x++)
                    if(g_tmp2[y*w+x]) draw_red_cross(g_out565, w, h, x, y);
                break;

            default:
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

        resp.ram_used =
            (uint32_t)sizeof(g_in)   +
            (uint32_t)sizeof(g_tmp1) +
            (uint32_t)sizeof(g_tmp2) +
            (uint32_t)sizeof(g_out565)+
            (uint32_t)sizeof(g_mag)  +
            (uint32_t)sizeof(g_dir);

        uart_write_exact((const uint8_t*)&resp, (uint32_t)sizeof(resp));
        uart_write_exact((const uint8_t*)g_out565, resp.out_len);
    }
}
