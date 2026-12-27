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
#include "cfireants/losses.h"
#include "cfireants/utils.h"
#include "cfireants/mask.h"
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

/* Where the grid sits in space: columns of `ax` are the voxel axes, LPS mm.
 * The picture is made in the grid's own mm, so every frame shows the same one. */
typedef struct { double ax[3][3], o[3]; } frame_t;
static const frame_t AXIAL = {{{1,0,0},{0,1,0},{0,0,1}}, {0,0,0}};

static void grid_header(nifti_image *nim, int nx, int ny, int nz, const double sp[3],
                        const frame_t *F) {
    memset(nim, 0, sizeof(*nim));
    nim->nx = nx; nim->ny = ny; nim->nz = nz;
    nim->ndim = 3;
    nim->dx = sp[0]; nim->dy = sp[1]; nim->dz = sp[2];
    nim->sform_code = 1;
    for (int i = 0; i < 3; i++) {
        double s = i < 2 ? -1.0 : 1.0;   /* RAS file, LPS inside cfireants */
        for (int j = 0; j < 3; j++) nim->sto_xyz.m[i][j] = s * F->ax[i][j] * sp[j];
        nim->sto_xyz.m[i][3] = s * F->o[i];
    }
    nim->sto_xyz.m[3][3] = 1.0;
    nim->datatype = DT_FLOAT32;
    nim->nbyper = 4;
}

static int make_image(image_t *img, int nx, int ny, int nz, const double sp[3],
                      const frame_t *F, const truth_t *T) {
    nifti_image nim;
    memset(img, 0, sizeof(*img));
    grid_header(&nim, nx, ny, nz, sp, F);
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

static int run_rigid(backend_id_t bk, const image_t *f, const image_t *m,
                     const moments_result_t *mom, rigid_opts_t o, rigid_result_t *r) {
    switch (bk) {
#ifdef CFIREANTS_HAS_WEBGPU
    case BK_WEBGPU: return rigid_register_webgpu(f, m, mom, o, r);
#endif
#ifdef CFIREANTS_HAS_CUDA
    case BK_CUDA: return rigid_register_gpu(f, m, mom, o, r);
#endif
#ifdef CFIREANTS_HAS_METAL
    case BK_METAL: return rigid_register_metal(f, m, mom, o, r);
#endif
    default: return rigid_register(f, m, mom, o, r);
    }
}

static int run_affine(backend_id_t bk, const image_t *f, const image_t *m,
                      const float init[3][4], affine_opts_t o, affine_result_t *r) {
    switch (bk) {
#ifdef CFIREANTS_HAS_WEBGPU
    case BK_WEBGPU: return affine_register_webgpu(f, m, init, o, r);
#endif
#ifdef CFIREANTS_HAS_CUDA
    case BK_CUDA: return affine_register_gpu(f, m, init, o, r);
#endif
#ifdef CFIREANTS_HAS_METAL
    case BK_METAL: return affine_register_metal(f, m, init, o, r);
#endif
    default: return affine_register(f, m, init, o, r);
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
    if (make_image(&fixed, 48, 52, 44, sp, &AXIAL, &T) != 0 ||
        make_image(&moving, 48, 52, 44, sp, &AXIAL, NULL) != 0) { n_fail++; return; }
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

/* ------------------------------------------------------------------ */
/* 2. Single planes (nz = 1)                                           */
/* ------------------------------------------------------------------ */

/* In-plane rotation (degrees) and scale about the center, plus a shift */
static void plane_affine(truth_t *T, double deg, double scale, double tx, double ty) {
    double r = deg * M_PI / 180.0;
    T->A[0][0] = scale * cos(r); T->A[0][1] = -scale * sin(r);
    T->A[1][0] = scale * sin(r); T->A[1][1] = scale * cos(r);
    T->t[0] = tx; T->t[1] = ty;
    T->flat = 1;
}

/* Largest distance (mm) between the found and the true affine over the plane's
 * corners, in the frame's own mm. The found affine works in physical space. */
static double affine_error(const float A[3][4], const truth_t *T, const frame_t *F,
                           const double size[2]) {
    double worst = 0;
    for (int k = 0; k < 4; k++) {
        double p[3] = {(k & 1) * size[0], (k >> 1) * size[1], 0}, q[3], P[3], Q[3], d = 0;
        truth_map(T, p, q);
        for (int i = 0; i < 3; i++)
            P[i] = F->o[i] + F->ax[i][0] * p[0] + F->ax[i][1] * p[1];
        for (int i = 0; i < 3; i++)
            Q[i] = A[i][0] * P[0] + A[i][1] * P[1] + A[i][2] * P[2] + A[i][3] - F->o[i];
        for (int j = 0; j < 3; j++) {   /* also catches a point that left the plane */
            double lj = F->ax[0][j] * Q[0] + F->ax[1][j] * Q[1] + F->ax[2][j] * Q[2];
            d += (lj - q[j]) * (lj - q[j]);
        }
        if (sqrt(d) > worst) worst = sqrt(d);
    }
    return worst;
}

static void test_planes(void) {
    enum { NX = 128, NY = 112 };
    const double sp[3] = {1, 1, 1}, c[3] = {NX / 2.0, NY / 2.0, 0}, size[2] = {NX - 1, NY - 1};
    /* Axial, coronal, and tilted by 30 degrees about two axes */
    const double a = sqrt(3) / 2, b = 0.5;
    const frame_t frames[3] = {
        AXIAL,
        {{{1,0,0},{0,0,-1},{0,1,0}}, {-60, 25, -40}},
        {{{a, b*b, b*a},{0, a, -b},{-b, a*b, a*a}}, {10, -20, 30}}};
    const char *fname[3] = {"axial", "coronal", "oblique"};
    static const int s3[3] = {4, 2, 1}, it3[3] = {200, 150, 100}, git[3] = {80, 60, 30};
    const affine_opts_t ao = {.n_scales = 3, .scales = s3, .iterations = it3,
        .loss_type = LOSS_CC, .cc_kernel_size = 7, .mi_num_bins = 32, .lr = 5e-3f,
        .tolerance = 1e-6f, .max_tolerance_iters = 10};   /* lr: mm per step in the shift */
    const greedy_opts_t go = {.n_scales = 3, .scales = s3, .iterations = git,
        .cc_kernel_size = 7, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
        .smooth_grad_sigma = 1.0f, .tolerance = 1e-6f, .max_tolerance_iters = 10};
    const syn_opts_t so = {.n_scales = 3, .scales = s3, .iterations = git,
        .cc_kernel_size = 7, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
        .smooth_grad_sigma = 1.0f, .tolerance = 1e-6f, .max_tolerance_iters = 10};

    printf("\n  Single planes, %d x %d:\n", NX, NY);
    truth_t Ta, Tb;
    /* Scale 0.92: every fixed pixel lands inside the moving plane. Outside it the
     * tool samples zeros, which would pull on the fit. */
    identity_truth(&Ta, c); plane_affine(&Ta, 3, 0.92, 0.8, -0.5);
    Tb = Ta; Tb.amp = 2.5;
    char what[96];

    for (int k = 0; k < 3; k++) {
        image_t moving, fa, fb;
        if (make_image(&moving, NX, NY, 1, sp, &frames[k], NULL) != 0 ||
            make_image(&fa, NX, NY, 1, sp, &frames[k], &Ta) != 0 ||
            make_image(&fb, NX, NY, 1, sp, &frames[k], &Tb) != 0) { n_fail++; return; }
        const float *fd = tensor_data_f32(&fb.data);
        for (int bk = 0; bk < N_BK; bk++) {
            if (!have[bk]) continue;
            affine_result_t ar;
            greedy_result_t gr;
            syn_result_t sr;
            if (bk == BK_CUDA || bk == BK_METAL) {   /* must refuse, not run */
                rigid_opts_t ro; memset(&ro, 0, sizeof(ro));
                rigid_result_t rr;
                int all = run_rigid(bk, &fa, &moving, NULL, ro, &rr) != 0 &&
                          run_affine(bk, &fa, &moving, NULL, ao, &ar) != 0 &&
                          run_greedy(bk, &fb, &moving, ID44, go, &gr) != 0 &&
                          run_syn(bk, &fb, &moving, ID44, so, &sr) != 0;
                check(all, BK_NAME[bk], "refuses single planes", all, 1);
                continue;
            }
            if (run_affine(bk, &fa, &moving, NULL, ao, &ar) != 0) { n_fail++; continue; }
            double e = affine_error(ar.affine_mat, &Ta, &frames[k], size);
            snprintf(what, sizeof(what), "%s, affine error at the corners (mm)", fname[k]);
            check(e < 0.05, BK_NAME[bk], what, e, 0.05);

            if (run_affine(bk, &fb, &moving, NULL, ao, &ar) != 0) { n_fail++; continue; }
            float A[4][4] = {{0}};
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 4; j++) A[i][j] = ar.affine_mat[i][j];
            A[3][3] = 1;
            if (run_greedy(bk, &fb, &moving, A, go, &gr) != 0) { n_fail++; continue; }
            double g = corr_inside(fd, tensor_data_f32(&gr.moved), NX, NY, 1, 8);
            snprintf(what, sizeof(what), "%s, Greedy, correlation", fname[k]);
            check(g > 0.99, BK_NAME[bk], what, g, 0.99);
            tensor_free(&gr.disp); tensor_free(&gr.moved);
            if (run_syn(bk, &fb, &moving, A, so, &sr) != 0) { n_fail++; continue; }
            double s = corr_inside(fd, tensor_data_f32(&sr.moved), NX, NY, 1, 8);
            snprintf(what, sizeof(what), "%s, SyN, correlation", fname[k]);
            check(s > 0.99, BK_NAME[bk], what, s, 0.99);
            tensor_free(&sr.fwd_disp); tensor_free(&sr.rev_disp); tensor_free(&sr.moved);
        }
        image_free(&moving); image_free(&fa); image_free(&fb);
    }

    /* A rigid fit must not tilt the plane to imitate a shrink */
    truth_t Ts;
    identity_truth(&Ts, c); plane_affine(&Ts, 5, 0.93, 0, 0);
    image_t moving, shrunk;
    if (make_image(&moving, NX, NY, 1, sp, &frames[2], NULL) != 0 ||
        make_image(&shrunk, NX, NY, 1, sp, &frames[2], &Ts) != 0) { n_fail++; return; }
    const int losses[2] = {LOSS_CC, LOSS_MI};
    for (int bk = 0; bk <= BK_WEBGPU; bk++)
        for (int l = 0; l < 2 && have[bk]; l++) {
            rigid_opts_t ro = {.n_scales = 3, .scales = s3, .iterations = it3,
                .loss_type = losses[l], .cc_kernel_size = 7, .mi_num_bins = 32, .lr = 3e-3f,
                .tolerance = 1e-6f, .max_tolerance_iters = 10};
            rigid_result_t rr;
            if (run_rigid(bk, &shrunk, &moving, NULL, ro, &rr) != 0) { n_fail++; continue; }
            double tilt = 0;
            for (int i = 0; i < 3; i++) {
                double v = -frames[2].ax[i][2];
                for (int j = 0; j < 3; j++) v += rr.rigid_mat[i][j] * frames[2].ax[j][2];
                tilt += v * v;
            }
            snprintf(what, sizeof(what), "rigid (%s), tilt of the normal", l ? "MI" : "CC");
            check(sqrt(tilt) < 1e-5, BK_NAME[bk], what, sqrt(tilt), 1e-5);
            double Rx = 0, turn[2] = {0, 0};   /* the mapped x axis: length 1, turned by 5 */
            for (int i = 0; i < 3; i++) {
                double v = 0;
                for (int j = 0; j < 3; j++) v += rr.rigid_mat[i][j] * frames[2].ax[j][0];
                Rx += v * v;
                turn[0] += v * frames[2].ax[i][0];
                turn[1] += v * frames[2].ax[i][1];
            }
            double deg = atan2(turn[1], turn[0]) * 180 / M_PI;
            snprintf(what, sizeof(what), "rigid (%s), rotation (true value 5)", l ? "MI" : "CC");
            check(fabs(deg - 5) < 0.3, BK_NAME[bk], what, deg, 5);
            snprintf(what, sizeof(what), "rigid (%s), length of the x axis", l ? "MI" : "CC");
            check(fabs(sqrt(Rx) - 1) < 1e-5, BK_NAME[bk], what, sqrt(Rx), 1.0);
        }

    /* One plane against a volume */
    image_t vol;
    if (make_image(&vol, 32, 32, 16, sp, &AXIAL, NULL) != 0) { n_fail++; return; }
    greedy_result_t gr;
    moments_result_t mom;
    int refused = greedy_register(&vol, &moving, ID44, go, &gr) != 0 &&
                  greedy_register(&moving, &vol, ID44, go, &gr) != 0 &&
                  moments_register(&vol, &moving, moments_opts_default(), &mom) != 0;
    check(refused, "CPU", "refuses a plane against a volume", refused, 1);
    image_free(&vol); image_free(&moving); image_free(&shrunk);
}

/* A blob with a tail, so that the principal axes are clear and the picture has
 * a handedness: moments must find the rotation and must not mirror it. */
static void test_plane_moments(void) {
    enum { N = 96 };
    const double sp[3] = {1, 1, 1}, r = 35 * M_PI / 180;
    image_t f, m;
    if (make_image(&f, N, N, 1, sp, &AXIAL, NULL) != 0 ||
        make_image(&m, N, N, 1, sp, &AXIAL, NULL) != 0) { n_fail++; return; }
    for (int which = 0; which < 2; which++) {
        float *d = tensor_data_f32(which ? &m.data : &f.data);
        double C = which ? cos(r) : 1, S = which ? sin(r) : 0;
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++) {
                double u = x - N / 2.0, v = y - N / 2.0;      /* moving = fixed rotated by r */
                double p = C * u + S * v, q = -S * u + C * v;
                double body = exp(-(p * p / 400 + q * q / 100));
                double tail = exp(-((p - 22) * (p - 22) + (q - 9) * (q - 9)) / 30);
                d[y * N + x] = (float)(100 * body + 80 * tail);
            }
    }
    moments_result_t mom;
    if (moments_register(&f, &m, moments_opts_default(), &mom) != 0) { n_fail++; return; }
    double found = atan2(mom.Rf[1][0], mom.Rf[0][0]) * 180 / M_PI;
    double det = mom.Rf[0][0] * mom.Rf[1][1] - mom.Rf[0][1] * mom.Rf[1][0];
    check(fabs(found - 35) < 1, "CPU", "moments, rotation (true value 35)", found, 35);
    check(fabs(det - 1) < 1e-4, "CPU", "moments, in-plane determinant (not mirrored)", det, 1);
    image_free(&f); image_free(&m);
}

/* ------------------------------------------------------------------ */
/* 3. The saved affine and displacement field                          */
/* ------------------------------------------------------------------ */

/* Everything below reads only the files, with its own arithmetic: header (RAS) to
 * LPS mm, moving = A * (x + u(x)), then trilinear in moving voxels. */
static void lps_matrix(const nifti_image *nim, mat44d *M) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) M->m[i][j] = (i < 2 ? -1.0 : 1.0) * nim->sto_xyz.m[i][j];
}

static double sample(const float *v, int nx, int ny, int nz, const double q[3]) {
    double sum = 0;
    int b[3]; double f[3];
    for (int i = 0; i < 3; i++) { b[i] = (int)floor(q[i]); f[i] = q[i] - b[i]; }
    for (int k = 0; k < 8; k++) {
        int x = b[0] + (k & 1), y = b[1] + ((k >> 1) & 1), z = b[2] + (k >> 2);
        if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue;
        sum += v[((size_t)z * ny + y) * nx + x] * ((k & 1) ? f[0] : 1 - f[0]) *
               (((k >> 1) & 1) ? f[1] : 1 - f[1]) * ((k >> 2) ? f[2] : 1 - f[2]);
    }
    return sum;
}

typedef struct { frame_t F; double sp[3]; int n[3]; } grid_t;

/* The fixed image as a file: only its header matters here */
static void write_grid(const char *path, const grid_t *g, const image_t *img) {
    nifti_image nim;
    grid_header(&nim, g->n[0], g->n[1], g->n[2], g->sp, &g->F);
    nim.dim[0] = 3;
    nim.dim[1] = nim.nx; nim.dim[2] = nim.ny; nim.dim[3] = nim.nz;
    nim.dim[4] = nim.dim[5] = nim.dim[6] = nim.dim[7] = 1;
    nim.nt = nim.nu = nim.nv = nim.nw = 1;
    nim.pixdim[1] = nim.dx; nim.pixdim[2] = nim.dy; nim.pixdim[3] = nim.dz;
    nim.nvox = img->data.numel;
    nim.nifti_type = 1;
    nim.iname_offset = 352;
    nim.fname = nim.iname = (char *)path;
    nim.data = img->data.data;
    nifti_image_write(&nim);
}

/* Returns 0 and: the largest difference between `moved` and the moving image
 * resampled through the files, and the mean distance (mm) from the true map. */
static int check_files(const char *warp, const char *aff, const grid_t *gf, const grid_t *gm,
                       const image_t *moving, const float *moved, const truth_t *T,
                       double *worst, double *mm) {
    nifti_image *w = nifti_image_read(warp, 1);
    FILE *f = fopen(aff, "r");
    double A[4][4];
    if (!w || !f) return -1;
    for (int i = 0; i < 16; i++) if (fscanf(f, "%lf", &A[i / 4][i % 4]) != 1) return -1;
    fclose(f);
    int nx = gf->n[0], ny = gf->n[1], nz = gf->n[2];
    if (w->ndim != 5 || w->nx != nx || w->ny != ny || w->nz != nz || w->nt != 1 || w->nu != 3 ||
        w->intent_code != NIFTI_INTENT_VECTOR || w->datatype != DT_FLOAT32) return -1;
    mat44d X, V, Vi;
    lps_matrix(w, &X);
    mat44d_identity(&V);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) V.m[i][j] = gm->F.ax[i][j] * gm->sp[j];
        V.m[i][3] = gm->F.o[i];
    }
    mat44d_inverse(&Vi, &V);
    const float *u = (const float *)w->data;
    size_t n = (size_t)nx * ny * nz;
    int border = nz == 1 ? 8 : 6, count = 0;
    *worst = *mm = 0;
    for (size_t s = 0; s < n; s++) {
        int v[3] = {(int)(s % nx), (int)(s / nx % ny), (int)(s / nx / ny)}, inside = 1;
        double p[3], P[3], q[3], local[3], want[3], d2 = 0;
        for (int i = 0; i < 3; i++) {
            P[i] = X.m[i][0] * v[0] + X.m[i][1] * v[1] + X.m[i][2] * v[2] + X.m[i][3] + u[i * n + s];
            local[i] = v[i] * gf->sp[i];
            if (gf->n[i] > 1 && (v[i] < border || v[i] >= gf->n[i] - border)) inside = 0;
        }
        for (int i = 0; i < 3; i++)
            p[i] = A[i][0] * P[0] + A[i][1] * P[1] + A[i][2] * P[2] + A[i][3];
        for (int i = 0; i < 3; i++)
            q[i] = Vi.m[i][0] * p[0] + Vi.m[i][1] * p[1] + Vi.m[i][2] * p[2] + Vi.m[i][3];
        if (!inside) continue;
        double d = fabs(sample(tensor_data_f32(&moving->data), gm->n[0], gm->n[1], gm->n[2], q) - moved[s]);
        if (d > *worst) *worst = d;
        truth_map(T, local, want);
        for (int i = 0; i < 3; i++) d2 += (q[i] * gm->sp[i] - want[i]) * (q[i] * gm->sp[i] - want[i]);
        *mm += sqrt(d2); count++;
    }
    *mm /= count;
    nifti_image_free(w);
    return 0;
}

static void test_transform_files(void) {
    printf("\n  Saved affine and displacement field, applied from the files:\n");
    const double a = sqrt(3) / 2, b = 0.5;
    /* Fixed and moving grids differ in size, spacing, origin and orientation */
    const grid_t grids[2][2] = {
        {{{{{a, b*b, b*a},{0, a, -b},{-b, a*b, a*a}}, {10, -20, 30}}, {1, 1.2, 1.1}, {44, 40, 36}},
         {{{{0, 0, 1},{1, 0, 0},{0, 1, 0}}, {-35, 12, 7}}, {1.1, 1, 0.9}, {48, 56, 52}}},
        {{{{{1,0,0},{0,0,-1},{0,1,0}}, {-60, 25, -40}}, {1, 1.1, 1}, {96, 80, 1}},
         {{{{0,1,0},{0,0,1},{1,0,0}}, {5, 40, -3}}, {1.1, 0.9, 1}, {96, 112, 1}}}};
    static const int scales[3] = {4, 2, 1}, iters[3] = {80, 60, 30};
    const char *shape[2] = {"volume", "plane"};
    const char *ff = "test_synthetic_fixed.nii", *wf = "test_synthetic_warp.nii",
               *af = "test_synthetic_affine.txt";
    char what[96];
    for (int g = 0; g < 2; g++) {
        const grid_t *gf = &grids[g][0], *gm = &grids[g][1];
        truth_t T;
        double c[3];
        for (int i = 0; i < 3; i++) c[i] = gf->n[i] > 1 ? gf->n[i] * gf->sp[i] / 2 : 0;
        identity_truth(&T, c);
        plane_affine(&T, 4, 0.97, 2.5, 3);
        T.t[2] = g ? 0 : 4;
        T.amp = 2.0; T.flat = g;
        image_t fixed, moving;
        if (make_image(&fixed, gf->n[0], gf->n[1], gf->n[2], gf->sp, &gf->F, &T) != 0 ||
            make_image(&moving, gm->n[0], gm->n[1], gm->n[2], gm->sp, &gm->F, NULL) != 0) { n_fail++; return; }
        write_grid(ff, gf, &fixed);
        /* Start from the true affine: moving frame * T without the bend * fixed frame^-1 */
        float A[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 1}};
        double o[3];
        for (int i = 0; i < 3; i++) {
            o[i] = T.t[i] + c[i];
            for (int j = 0; j < 3; j++) o[i] -= T.A[i][j] * c[j];
        }
        for (int i = 0; i < 3; i++) {
            double t = gm->F.o[i];
            for (int j = 0; j < 3; j++) t += gm->F.ax[i][j] * o[j];
            for (int j = 0; j < 3; j++) {
                double v = 0;
                for (int k = 0; k < 3; k++)
                    for (int l = 0; l < 3; l++) v += gm->F.ax[i][k] * T.A[k][l] * gf->F.ax[j][l];
                A[i][j] = (float)v;
                t -= v * gf->F.o[j];
            }
            A[i][3] = (float)t;
        }
        for (int bk = 0; bk < N_BK; bk++)
            for (int method = 0; method < 2; method++)
                for (int levels = 3; levels >= 2; levels--) {   /* last factor 1, then 2 */
                    if (!have[bk] || bk == BK_METAL || (g && bk == BK_CUDA) || (g && levels == 2)) continue;
                    greedy_result_t gr = {0};
                    syn_result_t sr = {0};
                    tensor_t disp = {0}, mm = {0};
                    int rc;
                    if (method == 0) {
                        greedy_opts_t go = {.n_scales = levels, .scales = scales, .iterations = iters,
                            .cc_kernel_size = 5, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
                            .smooth_grad_sigma = 1.0f, .tolerance = 1e-6f, .max_tolerance_iters = 10};
                        rc = run_greedy(bk, &fixed, &moving, A, go, &gr);
                        disp = gr.disp;
                    } else {
                        syn_opts_t so = {.n_scales = levels, .scales = scales, .iterations = iters,
                            .cc_kernel_size = 5, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
                            .smooth_grad_sigma = 1.0f, .tolerance = 1e-6f, .max_tolerance_iters = 10};
                        rc = run_syn(bk, &fixed, &moving, A, so, &sr);
                        if (rc == 0) rc = syn_total_disp(&sr, gf->n[2], gf->n[1], gf->n[0], &disp);
                    }
                    double worst = 0, dist = 0;
                    if (rc == 0) rc = transform_disp_to_mm(&fixed, &moving, A, &disp, &mm);
                    if (rc == 0) rc = transform_save_warp(wf, ff, &mm);
                    if (rc == 0) rc = transform_save_affine(af, A);
                    if (rc == 0) rc = check_files(wf, af, gf, gm, &moving, tensor_data_f32(
                                          method ? &sr.moved : &gr.moved), &T, &worst, &dist);
                    snprintf(what, sizeof(what), "%s, %s, last factor %d: files vs output",
                             shape[g], method ? "SyN" : "Greedy", scales[levels - 1]);
                    check(rc == 0 && worst < 0.05, BK_NAME[bk], what, worst, 0.05);
                    snprintf(what, sizeof(what), "%s, %s, last factor %d: mm from truth",
                             shape[g], method ? "SyN" : "Greedy", scales[levels - 1]);
                    check(rc == 0 && dist < 0.35, BK_NAME[bk], what, dist, 0.35);
                    tensor_free(&disp); tensor_free(&mm); tensor_free(&gr.moved);
                    tensor_free(&sr.fwd_disp); tensor_free(&sr.rev_disp); tensor_free(&sr.moved);
                }
        image_free(&fixed); image_free(&moving);
    }

    /* A file that cannot be written is an error */
    image_t img;
    tensor_t u;
    int us[5] = {1, 36, 40, 44, 3};
    if (make_image(&img, 44, 40, 36, grids[0][0].sp, &AXIAL, NULL) != 0 ||
        tensor_alloc(&u, 5, us, DTYPE_FLOAT32, DEVICE_CPU) != 0) { n_fail++; return; }
    write_grid(ff, &grids[0][0], &img);
    int refused = transform_save_warp("no_such_folder/w.nii", ff, &u) != 0 &&
                  transform_save_affine("no_such_folder/a.txt", ID44) != 0;
    check(refused, "CPU", "reports files it cannot write", refused, 1);
    const float odd[4] = {1, -INFINITY, NAN, 0};
    int found = cpu_all_finite(odd, 1) && !cpu_all_finite(odd, 2) && !cpu_all_finite(odd + 2, 2);
    check(found, "CPU", "finds NaN and infinity", found, 1);
    tensor_free(&u); image_free(&img);
    remove(ff); remove(wf); remove(af);
}

/* ------------------------------------------------------------------ */
/* 4. Thin stacks                                                      */
/* ------------------------------------------------------------------ */

/* Mean distance (mm) between the found and the true map, all planes, away from
 * the in-plane borders. Both grids are axial with 1 mm voxels. */
static double warp_error(const tensor_t *mm, const truth_t *T, int nx, int ny, int nz) {
    const float *u = tensor_data_f32(mm);
    double sum = 0; int n = 0;
    for (int z = 0; z < nz; z++)
        for (int y = 10; y < ny - 10; y++)
            for (int x = 10; x < nx - 10; x++) {
                const float *v = u + (((size_t)z * ny + y) * nx + x) * 3;
                double p[3] = {x, y, z}, q[3], d2 = 0;
                truth_map(T, p, q);
                for (int i = 0; i < 3; i++) d2 += (p[i] + v[i] - q[i]) * (p[i] + v[i] - q[i]);
                sum += sqrt(d2); n++;
            }
    return sum / n;
}

static void test_thin_stacks(void) {
    enum { NX = 96, NY = 88 };
    printf("\n  Thin stacks, in-plane bend of 2.5 mm, %d x %d x planes (mean error, mm):\n", NX, NY);
    const double sp[3] = {1, 1, 1}, c[3] = {NX / 2.0, NY / 2.0, 0};
    static const int scales[3] = {4, 2, 1}, iters[3] = {80, 60, 40}, depth[7] = {2, 3, 4, 5, 6, 7, 8};
    truth_t T;
    identity_truth(&T, c);
    T.amp = 2.5; T.flat = 1;
    char what[96];
    for (int k = 0; k < 7; k++) {
        int nz = depth[k];
        image_t fixed, moving;
        if (make_image(&fixed, NX, NY, nz, sp, &AXIAL, &T) != 0 ||
            make_image(&moving, NX, NY, nz, sp, &AXIAL, NULL) != 0) { n_fail++; return; }
        for (int bk = 0; bk < N_BK; bk++) {
            if (!have[bk]) continue;
            if (bk == BK_CUDA || bk == BK_METAL) {   /* must refuse, not ignore it */
                greedy_opts_t go = {.normalize_borders = 1};
                syn_opts_t so = {.normalize_borders = 1};
                greedy_result_t gr;
                syn_result_t sr;
                int all = run_greedy(bk, &fixed, &moving, ID44, go, &gr) != 0 &&
                          run_syn(bk, &fixed, &moving, ID44, so, &sr) != 0;
                if (k == 0) check(all, BK_NAME[bk], "refuses normalize_borders", all, 1);
                continue;
            }
            for (int method = 0; method < 2; method++) {
                double err[2] = {1e9, 1e9};
                int rc = 0;
                for (int norm = 0; norm < 2; norm++) {
                    tensor_t disp = {0}, mm = {0};
                    if (method == 0) {
                        greedy_result_t r = {0};
                        greedy_opts_t o = {.n_scales = 3, .scales = scales, .iterations = iters,
                            .cc_kernel_size = 5, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
                            .smooth_grad_sigma = 1.0f, .tolerance = 1e-6f, .max_tolerance_iters = 10,
                            .normalize_borders = norm};
                        rc = run_greedy(bk, &fixed, &moving, ID44, o, &r);
                        disp = r.disp;
                        tensor_free(&r.moved);
                    } else {
                        syn_result_t r = {0};
                        syn_opts_t o = {.n_scales = 3, .scales = scales, .iterations = iters,
                            .cc_kernel_size = 5, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
                            .smooth_grad_sigma = 1.0f, .tolerance = 1e-6f, .max_tolerance_iters = 10,
                            .normalize_borders = norm};
                        rc = run_syn(bk, &fixed, &moving, ID44, o, &r);
                        if (rc == 0) syn_total_disp(&r, nz, NY, NX, &disp);
                        tensor_free(&r.fwd_disp); tensor_free(&r.rev_disp); tensor_free(&r.moved);
                    }
                    if (rc == 0 && transform_disp_to_mm(&fixed, &moving, ID44, &disp, &mm) == 0)
                        err[norm] = warp_error(&mm, &T, NX, NY, nz);
                    tensor_free(&disp); tensor_free(&mm);
                }
                snprintf(what, sizeof(what), "%d planes, %s: %.3f without, with", nz,
                         method ? "SyN" : "Greedy", err[0]);
                check(err[1] < 0.3 && err[1] < err[0], BK_NAME[bk], what, err[1], 0.3);
            }
        }
        image_free(&fixed); image_free(&moving);
    }
}

/* ------------------------------------------------------------------ */
/* 5. Masks for missing tissue                                         */
/* ------------------------------------------------------------------ */

/* Set the voxels of a box to 0 in the image and, if given, in the mask */
static void cut_box(image_t *img, image_t *mask, const int lo[3], const int hi[3]) {
    int nx = img->data.shape[4], ny = img->data.shape[3], nz = img->data.shape[2];
    for (int z = lo[2]; z < hi[2] && z < nz; z++)
        for (int y = lo[1]; y < hi[1]; y++)
            for (int x = lo[0]; x < hi[0]; x++) {
                size_t i = ((size_t)z * ny + y) * nx + x;
                tensor_data_f32(&img->data)[i] = 0;
                if (mask) tensor_data_f32(&mask->data)[i] = 0;
            }
}

static void test_masked_gradient(void) {
    /* The loss against its gradient, by central differences in a few voxels */
    const double sp[3] = {1, 1, 1}, c[3] = {8, 8, 5};
    truth_t T;
    identity_truth(&T, c);
    T.amp = 1.5;
    image_t a, b, w;
    if (make_image(&a, 18, 16, 10, sp, &AXIAL, &T) != 0 ||
        make_image(&b, 18, 16, 10, sp, &AXIAL, NULL) != 0 ||
        make_image(&w, 18, 16, 10, sp, &AXIAL, NULL) != 0) { n_fail++; return; }
    float *A = tensor_data_f32(&a.data), *W = tensor_data_f32(&w.data);
    for (size_t i = 0; i < a.data.numel; i++) {
        A[i] /= 50; tensor_data_f32(&b.data)[i] /= 50;
        W[i] = (i % 18 > 5 && i % 18 < 10) ? 0.0f : (i % 7 == 0 ? 0.4f : 1.0f);
    }
    tensor_t g;
    float loss;
    if (cpu_cc_loss_masked_3d(&a.data, &b.data, W, 5, &loss, &g) != 0) { n_fail++; return; }
    double err = 0, size = 0;
    for (size_t i = 3; i < a.data.numel; i += 97) {
        float keep = A[i], lp, lm;
        A[i] = keep + 0.02f; cpu_cc_loss_masked_3d(&a.data, &b.data, W, 5, &lp, NULL);
        A[i] = keep - 0.02f; cpu_cc_loss_masked_3d(&a.data, &b.data, W, 5, &lm, NULL);
        A[i] = keep;
        double d = (lp - lm) / 0.04 - tensor_data_f32(&g)[i];
        err += d * d; size += tensor_data_f32(&g)[i] * tensor_data_f32(&g)[i];
    }
    check(sqrt(err / size) < 0.02, "CPU", "gradient of the masked CC, relative error", sqrt(err / size), 0.02);

    /* Whatever a masked voxel holds must not matter */
    for (size_t i = 0; i < w.data.numel; i++) W[i] = i % 18 > 5 && i % 18 < 10 ? 0.0f : 1.0f;
    float l0, l1;
    cpu_cc_loss_masked_3d(&a.data, &b.data, W, 5, &l0, NULL);
    for (size_t i = 0; i < w.data.numel; i++) if (W[i] == 0) A[i] = 1e4f;
    cpu_cc_loss_masked_3d(&a.data, &b.data, W, 5, &l1, NULL);
    check(l0 == l1, "CPU", "masked voxels have no influence on the loss", l1 - l0, 0);
    tensor_free(&g); image_free(&a); image_free(&b); image_free(&w);
}

static void test_masks(void) {
    printf("\n  Missing tissue: boxes of zeros in both images (error in the valid part, mm):\n");
    test_masked_gradient();
    /* A plane and a volume; two boxes missing in the fixed image, one in the moving */
    const int dims[2][3] = {{128, 112, 1}, {56, 52, 40}};
    const int box[2][3][2][3] = {
        {{{20, 15, 0}, {52, 45, 1}}, {{80, 60, 0}, {108, 100, 1}}, {{58, 18, 0}, {90, 44, 1}}},
        {{{8, 8, 6}, {22, 24, 30}}, {{34, 28, 10}, {46, 46, 34}}, {{26, 6, 8}, {42, 22, 26}}}};
    const char *shape[2] = {"plane", "volume"}, *mname[3] = {"Affine", "Greedy", "SyN"};
    const double sp[3] = {1, 1, 1};
    static const int scales[3] = {4, 2, 1}, iters[3] = {80, 60, 40}, aiters[3] = {200, 150, 100};
    char what[96];
    for (int g = 0; g < 2; g++) {
        int nx = dims[g][0], ny = dims[g][1], nz = dims[g][2];
        double c[3] = {nx / 2.0, ny / 2.0, g ? nz / 2.0 : 0};
        for (int method = 0; method < 3; method++) {
            truth_t T;
            identity_truth(&T, c);
            if (method == 0) plane_affine(&T, 3, 0.94, 0.8, -0.5);
            else { T.amp = 2.0; T.flat = !g; }
            image_t f, m, fm, mm;
            if (make_image(&f, nx, ny, nz, sp, &AXIAL, &T) != 0 ||
                make_image(&m, nx, ny, nz, sp, &AXIAL, NULL) != 0 ||
                make_image(&fm, nx, ny, nz, sp, &AXIAL, NULL) != 0 ||
                make_image(&mm, nx, ny, nz, sp, &AXIAL, NULL) != 0) { n_fail++; return; }
            tensor_fill_f32(&fm.data, 1); tensor_fill_f32(&mm.data, 1);
            cut_box(&f, &fm, box[g][0][0], box[g][0][1]);
            cut_box(&f, &fm, box[g][1][0], box[g][1][1]);
            cut_box(&m, &mm, box[g][2][0], box[g][2][1]);
            double err[2] = {1e9, 1e9};
            for (int use = 0; use < 2; use++) {
                const image_t *pf = use ? &fm : NULL, *pm = use ? &mm : NULL;
                tensor_t disp = {0}, u = {0};
                float A[4][4];
                memcpy(A, ID44, sizeof(A));
                int rc;
                if (method == 0) {
                    affine_result_t r;
                    affine_opts_t o = {.n_scales = 3, .scales = scales, .iterations = aiters,
                        .loss_type = LOSS_CC, .cc_kernel_size = 7, .lr = 5e-3f, .tolerance = 1e-6f,
                        .max_tolerance_iters = 10, .fixed_mask = pf, .moving_mask = pm};
                    rc = affine_register(&f, &m, NULL, o, &r);
                    double size[2] = {nx - 1, ny - 1};
                    if (rc == 0) err[use] = affine_error(r.affine_mat, &T, &AXIAL, size);
                } else if (method == 1) {
                    greedy_result_t r = {0};
                    greedy_opts_t o = {.n_scales = 3, .scales = scales, .iterations = iters,
                        .cc_kernel_size = 7, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
                        .smooth_grad_sigma = 1.5f, .tolerance = 1e-6f, .max_tolerance_iters = 10,
                        .fixed_mask = pf, .moving_mask = pm};
                    rc = greedy_register(&f, &m, A, o, &r);
                    disp = r.disp;
                    tensor_free(&r.moved);
                } else {
                    syn_result_t r = {0};
                    syn_opts_t o = {.n_scales = 3, .scales = scales, .iterations = iters,
                        .cc_kernel_size = 7, .lr = 0.25f, .smooth_warp_sigma = 0.5f,
                        .smooth_grad_sigma = 1.5f, .tolerance = 1e-6f, .max_tolerance_iters = 10,
                        .fixed_mask = pf, .moving_mask = pm};
                    rc = syn_register(&f, &m, A, o, &r);
                    if (rc == 0) rc = syn_total_disp(&r, nz, ny, nx, &disp);
                    tensor_free(&r.fwd_disp); tensor_free(&r.rev_disp); tensor_free(&r.moved);
                }
                if (method > 0 && rc == 0 && transform_disp_to_mm(&f, &m, A, &disp, &u) == 0) {
                    /* Valid voxels away from the border, close to a gap or not */
                    double sum = 0; int n = 0;
                    const float *d = tensor_data_f32(&u), *v = tensor_data_f32(&fm.data);
                    for (int z = g ? 6 : 0; z < (g ? nz - 6 : 1); z++)
                        for (int y = 8; y < ny - 8; y++)
                            for (int x = 8; x < nx - 8; x++) {
                                size_t i = ((size_t)z * ny + y) * nx + x;
                                double p[3] = {x, y, z}, q[3], d2 = 0;
                                if (v[i] == 0) continue;
                                truth_map(&T, p, q);
                                for (int k = 0; k < 3; k++)
                                    d2 += (p[k] + d[i*3+k] - q[k]) * (p[k] + d[i*3+k] - q[k]);
                                sum += sqrt(d2); n++;
                            }
                    err[use] = sum / n;
                }
                tensor_free(&disp); tensor_free(&u);
            }
            snprintf(what, sizeof(what), "%s, %s: %.3f without masks, with", shape[g], mname[method], err[0]);
            check(err[1] < 0.35 && err[1] < 0.8 * err[0], "CPU", what, err[1], 0.35);
            image_free(&f); image_free(&m); image_free(&fm); image_free(&mm);
        }
    }

    /* What a masked voxel holds must not matter, not even NaN */
    for (int g = 0; g < 2; g++) {
        int nx = dims[g][0], ny = dims[g][1], nz = dims[g][2];
        double c[3] = {nx / 2.0, ny / 2.0, g ? nz / 2.0 : 0};
        truth_t T;
        identity_truth(&T, c);
        T.amp = 2.0; T.flat = !g;
        const float fill[3] = {0, NAN, -5000};
        tensor_t out[3][5] = {{{0}}};
        float lin[3][28];
        for (int k = 0; k < 3; k++) {
            image_t f, m, fm, mm;
            if (make_image(&f, nx, ny, nz, sp, &AXIAL, &T) != 0 ||
                make_image(&m, nx, ny, nz, sp, &AXIAL, NULL) != 0 ||
                make_image(&fm, nx, ny, nz, sp, &AXIAL, NULL) != 0 ||
                make_image(&mm, nx, ny, nz, sp, &AXIAL, NULL) != 0) { n_fail++; return; }
            tensor_fill_f32(&fm.data, 1); tensor_fill_f32(&mm.data, 1);
            cut_box(&f, &fm, box[g][0][0], box[g][0][1]);
            cut_box(&m, &mm, box[g][2][0], box[g][2][1]);
            for (size_t i = 0; i < f.data.numel; i++) {
                if (tensor_data_f32(&fm.data)[i] == 0) tensor_data_f32(&f.data)[i] = fill[k];
                if (tensor_data_f32(&mm.data)[i] == 0) tensor_data_f32(&m.data)[i] = fill[k];
            }
            static const int s2[2] = {2, 1}, i2[2] = {30, 10};
            rigid_opts_t ro = {.n_scales = 2, .scales = s2, .iterations = i2, .loss_type = LOSS_CC,
                .cc_kernel_size = 5, .lr = 5e-3f, .tolerance = 1e-6f, .max_tolerance_iters = 10,
                .fixed_mask = &fm, .moving_mask = &mm};
            affine_opts_t ao = {.n_scales = 2, .scales = s2, .iterations = i2, .loss_type = LOSS_CC,
                .cc_kernel_size = 5, .lr = 5e-3f, .tolerance = 1e-6f, .max_tolerance_iters = 10,
                .fixed_mask = &fm, .moving_mask = &mm};
            greedy_opts_t go = {.n_scales = 2, .scales = s2, .iterations = i2, .cc_kernel_size = 5,
                .lr = 0.25f, .smooth_warp_sigma = 0.5f, .smooth_grad_sigma = 1.5f, .tolerance = 1e-6f,
                .max_tolerance_iters = 10, .fixed_mask = &fm, .moving_mask = &mm};
            syn_opts_t so = {.n_scales = 2, .scales = s2, .iterations = i2, .cc_kernel_size = 5,
                .lr = 0.25f, .smooth_warp_sigma = 0.5f, .smooth_grad_sigma = 1.5f, .tolerance = 1e-6f,
                .max_tolerance_iters = 10, .fixed_mask = &fm, .moving_mask = &mm};
            rigid_result_t rr; affine_result_t ar; greedy_result_t gr = {0}; syn_result_t sr = {0};
            if (rigid_register(&f, &m, NULL, ro, &rr) != 0 || affine_register(&f, &m, NULL, ao, &ar) != 0 ||
                greedy_register(&f, &m, ID44, go, &gr) != 0 || syn_register(&f, &m, ID44, so, &sr) != 0) {
                n_fail++; return;
            }
            memcpy(lin[k], ar.affine_mat, 12 * sizeof(float));
            memcpy(lin[k] + 12, rr.rigid_mat, 12 * sizeof(float));
            lin[k][24] = rr.ncc_loss; lin[k][25] = ar.ncc_loss;
            lin[k][26] = gr.ncc_loss; lin[k][27] = sr.ncc_loss;
            out[k][0] = gr.disp; out[k][1] = sr.fwd_disp; out[k][2] = sr.rev_disp;
            out[k][3] = gr.moved; out[k][4] = sr.moved;
            image_free(&f); image_free(&m); image_free(&fm); image_free(&mm);
        }
        int same = cpu_all_finite(lin[0], 28);
        for (int k = 1; k < 3; k++) {
            same &= memcmp(lin[k], lin[0], sizeof(lin[0])) == 0;
            for (int j = 0; j < 3; j++)
                same &= cpu_all_finite(tensor_data_f32(&out[0][j]), out[0][j].numel) &&
                        memcmp(out[k][j].data, out[0][j].data, out[0][j].numel * sizeof(float)) == 0;
        }
        snprintf(what, sizeof(what), "%s: 0, NaN or -5000 under a mask, same result", shape[g]);
        check(same, "CPU", what, same, 1);
        for (int k = 0; k < 3; k++) for (int j = 0; j < 5; j++) tensor_free(&out[k][j]);
    }

    /* A mask file with two volumes stops, as any image file does */
    {
        const char *path = "test_synthetic_4d.nii";
        const grid_t two = {AXIAL, {1, 1, 1}, {32, 32, 32}};
        image_t img, mask;
        if (make_image(&img, 32, 32, 16, sp, &AXIAL, NULL) != 0 ||
            make_image(&mask, 32, 32, 32, sp, &AXIAL, NULL) != 0) { n_fail++; return; }
        write_grid(path, &two, &mask);
        FILE *fp = fopen(path, "r+b");          /* 32 planes become 2 x 16 */
        const short dim[5] = {4, 32, 32, 16, 2};
        int ok = fp && fseek(fp, 40, SEEK_SET) == 0 && fwrite(dim, 2, 5, fp) == 5;
        if (fp) fclose(fp);
        image_free(&mask);
        ok = ok && mask_load(&mask, path, &img, "--fixed-mask") != 0;
        check(ok, "CPU", "refuses a mask with two volumes", ok, 1);
        image_free(&mask); image_free(&img);
        remove(path);
    }

    /* What masks cannot do has to stop */
    image_t f, m, wrong;
    if (make_image(&f, 32, 32, 16, sp, &AXIAL, NULL) != 0 ||
        make_image(&m, 32, 32, 16, sp, &AXIAL, NULL) != 0 ||
        make_image(&wrong, 32, 16, 32, sp, &AXIAL, NULL) != 0) { n_fail++; return; }
    for (int bk = 0; bk < N_BK; bk++) {
        if (!have[bk]) continue;
        rigid_opts_t ro = {.loss_type = LOSS_CC, .cc_kernel_size = 5, .fixed_mask = bk ? &f : &wrong};
        affine_opts_t ao = {.loss_type = LOSS_CC, .cc_kernel_size = 5, .fixed_mask = bk ? &f : &wrong};
        greedy_opts_t go = {.cc_kernel_size = 5, .moving_mask = bk ? &m : &wrong};
        syn_opts_t so = {.cc_kernel_size = 5, .moving_mask = bk ? &m : &wrong};
        rigid_result_t rr; affine_result_t ar; greedy_result_t gr; syn_result_t sr;
        int all = run_rigid(bk, &f, &m, NULL, ro, &rr) != 0 && run_affine(bk, &f, &m, NULL, ao, &ar) != 0 &&
                  run_greedy(bk, &f, &m, ID44, go, &gr) != 0 && run_syn(bk, &f, &m, ID44, so, &sr) != 0;
        check(all, BK_NAME[bk], bk ? "refuses masks" : "refuses a mask of another size", all, 1);
        if (bk == BK_CPU) {
            ro.loss_type = ao.loss_type = LOSS_MI;
            ro.fixed_mask = ao.fixed_mask = &f;
            all = run_rigid(bk, &f, &m, NULL, ro, &rr) != 0 && run_affine(bk, &f, &m, NULL, ao, &ar) != 0;
            check(all, "CPU", "refuses a mask with the MI metric", all, 1);
        }
    }
    image_free(&f); image_free(&m); image_free(&wrong);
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
    test_planes();
    test_plane_moments();
    test_transform_files();
    test_thin_stacks();
    test_masks();

    printf("\n%s\n", n_fail ? "FAILED" : "PASSED");
    cfireants_cleanup();
    return n_fail ? 1 : 0;
}
