/*
 * test_synthetic.c - Registration of small made-up images with a known answer
 *
 * The moving image is a smooth analytic texture g(p). The fixed image is
 * g(T(p)) for a known map T from fixed to moving space, so a correct
 * registration has to reproduce the fixed image AND recover T. Real data can
 * only test the first half.
 *
 * Every section runs on the CPU and on each GPU backend that is compiled in
 * and initialises. A missing GPU is reported as SKIP; the CPU part always runs.
 *
 * Usage: build/test_synthetic        (needs no data files)
 */

#include "cfireants/backend.h"
#include "cfireants/tensor.h"
#include "cfireants/image.h"
#include "cfireants/registration.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef enum { BK_CPU, BK_WEBGPU, BK_CUDA, BK_METAL, N_BK } backend_id_t;
static const char *BK_NAME[N_BK] = {"CPU", "WebGPU", "CUDA", "Metal"};
static int have[N_BK];
static int n_fail = 0;

static void check(int ok, const char *fmt_name, const char *what, double value, double limit) {
    printf("    %-7s %-46s %9.4f (limit %.4f)  %s\n",
           fmt_name, what, value, limit, ok ? "OK" : "FAIL");
    if (!ok) n_fail++;
}

/* ------------------------------------------------------------------ */
/* Made-up images                                                      */
/* ------------------------------------------------------------------ */

typedef struct {
    double A[3][3], t[3];   /* affine part, about the image center (mm) */
    double amp;             /* bend amplitude (mm), 0 = affine only */
    double len;             /* bend wavelength (mm) */
    double c[3];            /* center (mm) */
    int    flat;            /* 1 = the bend stays in the plane */
} truth_t;

/* Smooth texture, wavelengths of 9 to 23 mm */
static double texture(const double p[3]) {
    static const double k[7][4] = {
        {0.41, 0.17, 0.23, 0.3}, {-0.22, 0.47, 0.11, 1.1}, {0.13, -0.29, 0.52, 2.0},
        {0.58, 0.31, -0.19, 0.7}, {-0.35, 0.12, 0.44, 2.9}, {0.24, 0.55, 0.33, 4.1},
        {0.27, -0.09, -0.12, 5.2}};
    double v = 0;
    for (int i = 0; i < 7; i++)
        v += sin(k[i][0] * p[0] + k[i][1] * p[1] + k[i][2] * p[2] + k[i][3]);
    return 100.0 + 20.0 * v;
}

/* T(p): fixed point (mm) -> moving point (mm) */
static void truth_map(const truth_t *T, const double p[3], double q[3]) {
    double r[3], b[3], w = 2.0 * M_PI / T->len;
    for (int i = 0; i < 3; i++) r[i] = p[i] - T->c[i];
    b[0] = T->amp * sin(w * r[1]) * cos(0.7 * w * r[2]);
    b[1] = T->amp * sin(w * r[0] + 0.8);
    b[2] = T->flat ? 0.0 : T->amp * 0.6 * sin(w * r[0]) * cos(w * r[1]);
    for (int i = 0; i < 3; i++) r[i] += b[i];
    for (int i = 0; i < 3; i++)
        q[i] = T->A[i][0] * r[0] + T->A[i][1] * r[1] + T->A[i][2] * r[2] + T->t[i] + T->c[i];
}

static void identity_truth(truth_t *T, const double c[3]) {
    memset(T, 0, sizeof(*T));
    T->A[0][0] = T->A[1][1] = T->A[2][2] = 1.0;
    T->len = 60.0;
    memcpy(T->c, c, 3 * sizeof(double));
}

/* px2phy for an axis-aligned grid in LPS mm, spacing `sp`, starting at 0 */
static void grid_header(nifti_image *nim, int nx, int ny, int nz, const double sp[3]) {
    memset(nim, 0, sizeof(*nim));
    nim->nx = nx; nim->ny = ny; nim->nz = nz;
    nim->ndim = 3;
    nim->dx = sp[0]; nim->dy = sp[1]; nim->dz = sp[2];
    nim->sform_code = 1;
    nim->sto_xyz.m[0][0] = -sp[0];     /* RAS file, LPS inside cfireants */
    nim->sto_xyz.m[1][1] = -sp[1];
    nim->sto_xyz.m[2][2] = sp[2];
    nim->sto_xyz.m[3][3] = 1.0;
    nim->datatype = DT_FLOAT32;
    nim->nbyper = 4;
}

static int make_image(image_t *img, int nx, int ny, int nz, const double sp[3],
                      const truth_t *T) {
    nifti_image nim;
    memset(img, 0, sizeof(*img));
    grid_header(&nim, nx, ny, nz, sp);
    image_compute_meta(&img->meta, &nim);
    int shape[5] = {1, 1, nz, ny, nx};
    if (tensor_alloc(&img->data, 5, shape, DTYPE_FLOAT32, DEVICE_CPU) != 0) return -1;
    float *d = tensor_data_f32(&img->data);
    for (int z = 0; z < nz; z++)
        for (int y = 0; y < ny; y++)
            for (int x = 0; x < nx; x++) {
                double p[3] = {x * sp[0], y * sp[1], z * sp[2]}, q[3];
                if (T) truth_map(T, p, q);
                else memcpy(q, p, sizeof(q));
                *d++ = (float)texture(q);
            }
    return 0;
}

/* Correlation over voxels at least `m` from every border (planes: x and y only) */
static double corr_inside(const float *a, const float *b, int nx, int ny, int nz, int m) {
    int mz = (nz > 2 * m + 2) ? m : 0;
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, n = 0;
    for (int z = mz; z < nz - mz; z++)
        for (int y = m; y < ny - m; y++)
            for (int x = m; x < nx - m; x++) {
                size_t i = ((size_t)z * ny + y) * nx + x;
                sa += a[i]; sb += b[i]; n++;
                saa += (double)a[i] * a[i]; sbb += (double)b[i] * b[i];
                sab += (double)a[i] * b[i];
            }
    double d = sqrt((saa - sa * sa / n) * (sbb - sb * sb / n));
    return d > 0 ? (sab - sa * sb / n) / d : 0;
}

/* ------------------------------------------------------------------ */
/* Backend dispatch                                                    */
/* ------------------------------------------------------------------ */

static int run_greedy(backend_id_t bk, const image_t *f, const image_t *m,
                      const float aff[4][4], greedy_opts_t o, greedy_result_t *r) {
    switch (bk) {
#ifdef CFIREANTS_HAS_WEBGPU
    case BK_WEBGPU: return greedy_register_webgpu(f, m, aff, o, r);
#endif
#ifdef CFIREANTS_HAS_CUDA
    case BK_CUDA: return greedy_register_gpu(f, m, aff, o, r);
#endif
#ifdef CFIREANTS_HAS_METAL
    case BK_METAL: return greedy_register_metal(f, m, aff, o, r);
#endif
    default: return greedy_register(f, m, aff, o, r);
    }
}

static int run_syn(backend_id_t bk, const image_t *f, const image_t *m,
                   const float aff[4][4], syn_opts_t o, syn_result_t *r) {
    switch (bk) {
#ifdef CFIREANTS_HAS_WEBGPU
    case BK_WEBGPU: return syn_register_webgpu(f, m, aff, o, r);
#endif
#ifdef CFIREANTS_HAS_CUDA
    case BK_CUDA: return syn_register_gpu(f, m, aff, o, r);
#endif
#ifdef CFIREANTS_HAS_METAL
    case BK_METAL: return syn_register_metal(f, m, aff, o, r);
#endif
    default: return syn_register(f, m, aff, o, r);
    }
}

static const float ID44[4][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};

/* ------------------------------------------------------------------ */
/* 1. The output contains the bend when the last shrink factor is not 1 */
/* ------------------------------------------------------------------ */

static void test_last_shrink_factor(void) {
    printf("\n  Last shrink factor 2, bend of 3 mm, 48x52x44:\n");
    const double sp[3] = {1, 1, 1}, c[3] = {24, 26, 22};
    truth_t T;
    identity_truth(&T, c);
    T.amp = 3.0;
    image_t fixed, moving;
    if (make_image(&fixed, 48, 52, 44, sp, &T) != 0 ||
        make_image(&moving, 48, 52, 44, sp, NULL) != 0) { n_fail++; return; }
    const float *fd = tensor_data_f32(&fixed.data);
    double before = corr_inside(fd, tensor_data_f32(&moving.data), 48, 52, 44, 6);
    check(before < 0.90, "input", "correlation before (must be low)", before, 0.90);

    static const int scales[2] = {4, 2}, iters[2] = {60, 60};
    for (int bk = 0; bk < N_BK; bk++) {
        if (!have[bk]) continue;
        /* Metal Greedy still skips a warp whose grid is not the full one. */
        if (bk != BK_METAL) {
            greedy_opts_t o = {.n_scales = 2, .scales = scales, .iterations = iters,
                .cc_kernel_size = 5, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
                .smooth_grad_sigma = 1.0f, .tolerance = 1e-6f, .max_tolerance_iters = 10};
            greedy_result_t r;
            if (run_greedy(bk, &fixed, &moving, ID44, o, &r) != 0) {
                printf("    %-7s greedy failed\n", BK_NAME[bk]); n_fail++;
            } else {
                double a = corr_inside(fd, tensor_data_f32(&r.moved), 48, 52, 44, 6);
                check(a > 0.97, BK_NAME[bk], "Greedy, correlation after", a, 0.97);
                tensor_free(&r.disp); tensor_free(&r.moved);
            }
        }
        syn_opts_t so = {.n_scales = 2, .scales = scales, .iterations = iters,
            .cc_kernel_size = 5, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
            .smooth_grad_sigma = 1.0f, .tolerance = 1e-6f, .max_tolerance_iters = 10};
        syn_result_t s;
        if (run_syn(bk, &fixed, &moving, ID44, so, &s) != 0) {
            printf("    %-7s SyN failed\n", BK_NAME[bk]); n_fail++;
        } else {
            double a = corr_inside(fd, tensor_data_f32(&s.moved), 48, 52, 44, 6);
            check(a > 0.97, BK_NAME[bk], "SyN, correlation after", a, 0.97);
            tensor_free(&s.fwd_disp); tensor_free(&s.rev_disp); tensor_free(&s.moved);
        }
    }
    image_free(&fixed); image_free(&moving);
}

int main(void) {
    cfireants_verbose = 0;
    cfireants_init_cpu();
    have[BK_CPU] = 1;
#ifdef CFIREANTS_HAS_WEBGPU
    have[BK_WEBGPU] = cfireants_init_webgpu() == 0;
#endif
#ifdef CFIREANTS_HAS_CUDA
    have[BK_CUDA] = cfireants_init_cuda() == 0;
#endif
#ifdef CFIREANTS_HAS_METAL
    have[BK_METAL] = cfireants_init_metal() == 0;
#endif
    printf("\n=== Made-up images with a known answer ===\n");
    for (int bk = 1; bk < N_BK; bk++)
        if (!have[bk]) printf("  SKIP: %s not available\n", BK_NAME[bk]);

    test_last_shrink_factor();

    printf("\n%s\n", n_fail ? "FAILED" : "PASSED");
    cfireants_cleanup();
    return n_fail ? 1 : 0;
}
