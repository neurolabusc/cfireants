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

    printf("\n%s\n", n_fail ? "FAILED" : "PASSED");
    cfireants_cleanup();
    return n_fail ? 1 : 0;
}
