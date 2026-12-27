/*
 * registration.h - Registration algorithms for cfireants
 *
 * Modified from upstream cfireants, 2026-12:
 *   - single planes (nz = 1)
 *   - option to write the affine and the displacement field
 *   - option to smooth a warp without loss at the borders
 *   - masks for missing tissue
 */

#ifndef CFIREANTS_REGISTRATION_H
#define CFIREANTS_REGISTRATION_H

#include "cfireants/tensor.h"
#include "cfireants/image.h"
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Global verbosity: 0=silent, 1=summary, 2=per-iteration */
extern int cfireants_verbose;

/* A stage or backend that lacks an option must stop, not ignore it. */
static inline int option_unsupported(int requested, const char *option, const char *who) {
    if (requested)
        fprintf(stderr, "%s: %s is not supported by this method on this backend\n", who, option);
    return requested ? -1 : 0;
}

/* Result from moments registration */
typedef struct {
    float Rf[3][3];     /* Rotation matrix (physical space) */
    float tf[3];        /* Translation vector (physical space) */
    float affine[3][4]; /* Combined [Rf | tf] */
    float ncc_loss;     /* CC loss after applying the transform */
} moments_result_t;

/* Options for moments registration */
typedef struct {
    int moments;          /* 1 (translation only) or 2 (rotation+translation) */
    int orientation;      /* 0=rot, 1=antirot, 2=both */
    int blur;             /* 1=Gaussian blur before downsampling */
    float scale;          /* Downsampling factor (1.0 = no downsampling) */
    int cc_kernel_size;   /* CC kernel size for orientation selection */
    int try_identity;     /* 1=also evaluate identity+COM and pure identity candidates
                           * (not in Python FireANTs; useful when sforms already align) */
} moments_opts_t;

/* Default moments options */
static inline moments_opts_t moments_opts_default(void) {
    moments_opts_t o;
    o.moments = 2;
    o.orientation = 0; /* rot: proper rotations only, as ANTs/FireANTs; "both" admits mirror images */
    o.blur = 1;
    o.scale = 1.0f;
    o.cc_kernel_size = 5;
    o.try_identity = 0; /* off by default to match Python */
    return o;
}

/* Run moments registration.
 *   fixed:  stationary image
 *   moving: image to be registered
 *   opts:   registration options
 *   result: output rotation/translation
 * Returns 0 on success. */
int moments_register(const image_t *fixed, const image_t *moving,
                     moments_opts_t opts, moments_result_t *result);

/* Apply an affine transform and evaluate an image.
 * Warps moving image into fixed image space using the affine [3, 4].
 *   fixed:  defines the output space
 *   moving: source image
 *   affine: [3, 4] physical-space affine (Rf | tf)
 *   output: warped image tensor [1, 1, D, H, W]
 * Returns 0 on success. */
int apply_affine_transform(const image_t *fixed, const image_t *moving,
                           const float affine[3][4], tensor_t *output);

/* ------------------------------------------------------------------ */
/* Rigid registration                                                  */
/* ------------------------------------------------------------------ */

/* Result from rigid registration */
typedef struct {
    float rigid_mat[3][4]; /* [R | t] physical-space affine */
    float ncc_loss;        /* CC loss after registration */
} rigid_result_t;

/* Loss type codes */
#define LOSS_CC  0
#define LOSS_MI  1

/* Downsample mode codes. Trilinear is 0 so a zero-initialised options struct
 * gets the same pyramid as the CLI default and the CPU backend. */
#define DOWNSAMPLE_TRILINEAR 0   /* Gaussian blur + trilinear resize (every backend) */
#define DOWNSAMPLE_FFT       1   /* FFT-based (matches Python; GPU backends only) */

/* Options for rigid registration. Zero every options struct before you fill it
 * (`= {0}` or a designated initializer): a field that is not set has to be off. */
typedef struct {
    int n_scales;              /* Number of scales */
    const int *scales;         /* Downsampling factors (descending) */
    const int *iterations;     /* Iterations per scale */
    int loss_type;             /* LOSS_CC or LOSS_MI */
    int cc_kernel_size;        /* CC kernel size (if LOSS_CC) */
    int mi_num_bins;           /* MI histogram bins (if LOSS_MI, default 32) */
    float lr;                  /* Adam learning rate */
    float tolerance;           /* Convergence tolerance */
    int max_tolerance_iters;   /* Max iters at tolerance before stopping */
    int downsample_mode;       /* DOWNSAMPLE_FFT or DOWNSAMPLE_TRILINEAR */
    /* Voxels with data in the two images (above 0.5), each on the grid of its image;
     * NULL = all. CPU backend and CC loss only, everything else refuses them. */
    const image_t *fixed_mask, *moving_mask;
} rigid_opts_t;

/* Run rigid registration.
 *   fixed:        stationary image
 *   moving:       image to be registered
 *   moments_init: optional moments initialization (NULL for identity)
 *   opts:         registration options
 *   result:       output rigid matrix
 * Returns 0 on success. */
int rigid_register(const image_t *fixed, const image_t *moving,
                   const moments_result_t *moments_init,
                   rigid_opts_t opts, rigid_result_t *result);

#ifdef CFIREANTS_HAS_CUDA
int rigid_register_gpu(const image_t *fixed, const image_t *moving,
                       const moments_result_t *moments_init,
                       rigid_opts_t opts, rigid_result_t *result);
#endif

#ifdef CFIREANTS_HAS_WEBGPU
int rigid_register_webgpu(const image_t *fixed, const image_t *moving,
                           const moments_result_t *moments_init,
                           rigid_opts_t opts, rigid_result_t *result);
#endif

#ifdef CFIREANTS_HAS_METAL
int rigid_register_metal(const image_t *fixed, const image_t *moving,
                          const moments_result_t *moments_init,
                          rigid_opts_t opts, rigid_result_t *result);
#endif

/* Rigid registration of two single planes, for any backend's optimizer.
 * Tilting a plane out of itself shows up in its image as a shrink, which a
 * rigid fit must not use. So the optimizer runs in the frame of the planes,
 * where the gradient of a tilt is exactly 0, and the result is mapped back. */
typedef int (*rigid_register_fn)(const image_t *, const image_t *,
                                 const moments_result_t *, rigid_opts_t,
                                 rigid_result_t *);
int plane_rigid_register(rigid_register_fn optimize,
                         const image_t *fixed, const image_t *moving,
                         const moments_result_t *moments_init,
                         rigid_opts_t opts, rigid_result_t *result);

/* ------------------------------------------------------------------ */
/* Affine registration                                                 */
/* ------------------------------------------------------------------ */

typedef struct {
    float affine_mat[3][4]; /* [A | t] physical-space affine */
    float ncc_loss;
} affine_result_t;

typedef struct {
    int n_scales;
    const int *scales;
    const int *iterations;
    int loss_type;           /* LOSS_CC or LOSS_MI */
    int cc_kernel_size;
    int mi_num_bins;
    float lr;
    float tolerance;
    int max_tolerance_iters;
    int downsample_mode;       /* DOWNSAMPLE_FFT or DOWNSAMPLE_TRILINEAR */
    /* Voxels with data in the two images (above 0.5), each on the grid of its image;
     * NULL = all. CPU backend and CC loss only, everything else refuses them. */
    const image_t *fixed_mask, *moving_mask;
} affine_opts_t;

int affine_register(const image_t *fixed, const image_t *moving,
                    const float init_rigid_34[3][4],
                    affine_opts_t opts, affine_result_t *result);

#ifdef CFIREANTS_HAS_CUDA
int affine_register_gpu(const image_t *fixed, const image_t *moving,
                        const float init_rigid_34[3][4],
                        affine_opts_t opts, affine_result_t *result);
#endif

#ifdef CFIREANTS_HAS_WEBGPU
int affine_register_webgpu(const image_t *fixed, const image_t *moving,
                            const float init_rigid_34[3][4],
                            affine_opts_t opts, affine_result_t *result);
#endif

#ifdef CFIREANTS_HAS_METAL
int affine_register_metal(const image_t *fixed, const image_t *moving,
                           const float init_rigid_34[3][4],
                           affine_opts_t opts, affine_result_t *result);
#endif

/* ------------------------------------------------------------------ */
/* Greedy deformable registration                                      */
/* ------------------------------------------------------------------ */

typedef struct {
    tensor_t disp;          /* optional displacement [1,D,H,W,3] (owned);
                             * canonical empty tensor when not exported */
    tensor_t moved;         /* warped image [1, 1, D, H, W] on CPU (owned) */
    float affine_44[4][4];  /* initial affine (physical space) */
    float ncc_loss;         /* local NCC loss (CC k=9) */
} greedy_result_t;

/* Registration entry points call this before doing any work, so every output
 * is safe to inspect and free even when a backend does not provide it. */
static inline int greedy_result_init(greedy_result_t *result) {
    if (result == NULL) return -1;
    memset(result, 0, sizeof(*result));
    return 0;
}

/* Successful registrations export the displacement on every backend. Keep the
 * predicate for callers that inspect a failed/partially populated result. */
static inline int greedy_result_has_displacement(const greedy_result_t *result) {
    return result != NULL && result->disp.data != NULL;
}

typedef struct {
    int n_scales;
    const int *scales;
    const int *iterations;
    int cc_kernel_size;
    float lr;
    float smooth_warp_sigma;
    float smooth_grad_sigma;
    float tolerance;
    int max_tolerance_iters;
    int downsample_mode;       /* DOWNSAMPLE_FFT or DOWNSAMPLE_TRILINEAR */
    int normalize_borders;     /* 1 = smooth the warp and its gradient without loss at
                                * the borders, for thin stacks (CPU, WebGPU); 0 = zero pad */
    /* Voxels with data in the two images (above 0.5), each on the grid of its image;
     * NULL = all. CPU backend and CC loss only, everything else refuses them. */
    const image_t *fixed_mask, *moving_mask;
} greedy_opts_t;

int greedy_register(const image_t *fixed, const image_t *moving,
                    const float init_affine_44[4][4],
                    greedy_opts_t opts, greedy_result_t *result);

#ifdef CFIREANTS_HAS_CUDA
/* GPU-accelerated greedy (all computation on device) */
int greedy_register_gpu(const image_t *fixed, const image_t *moving,
                        const float init_affine_44[4][4],
                        greedy_opts_t opts, greedy_result_t *result);
#endif

#ifdef CFIREANTS_HAS_WEBGPU
int greedy_register_webgpu(const image_t *fixed, const image_t *moving,
                            const float init_affine_44[4][4],
                            greedy_opts_t opts, greedy_result_t *result);
#endif

#ifdef CFIREANTS_HAS_METAL
int greedy_register_metal(const image_t *fixed, const image_t *moving,
                           const float init_affine_44[4][4],
                           greedy_opts_t opts, greedy_result_t *result);
#endif

/* ------------------------------------------------------------------ */
/* SyN (symmetric) deformable registration                             */
/* ------------------------------------------------------------------ */

typedef struct {
    tensor_t fwd_disp;      /* forward displacement [1, D, H, W, 3] */
    tensor_t rev_disp;      /* reverse displacement [1, D, H, W, 3] */
    tensor_t moved;         /* warped image [1, 1, D, H, W] on CPU */
    float affine_44[4][4];  /* initial affine */
    float ncc_loss;
} syn_result_t;

typedef struct {
    int n_scales;
    const int *scales;
    const int *iterations;
    int cc_kernel_size;
    float lr;
    float smooth_warp_sigma;
    float smooth_grad_sigma;
    float tolerance;
    int max_tolerance_iters;
    int downsample_mode;       /* DOWNSAMPLE_FFT or DOWNSAMPLE_TRILINEAR */
    int normalize_borders;     /* 1 = smooth the warp and its gradient without loss at
                                * the borders, for thin stacks (CPU, WebGPU); 0 = zero pad */
    /* Voxels with data in the two images (above 0.5), each on the grid of its image;
     * NULL = all. CPU backend and CC loss only, everything else refuses them. */
    const image_t *fixed_mask, *moving_mask;
} syn_opts_t;

int syn_register(const image_t *fixed, const image_t *moving,
                 const float init_affine_44[4][4],
                 syn_opts_t opts, syn_result_t *result);

#ifdef CFIREANTS_HAS_CUDA
int syn_register_gpu(const image_t *fixed, const image_t *moving,
                     const float init_affine_44[4][4],
                     syn_opts_t opts, syn_result_t *result);
#endif

#ifdef CFIREANTS_HAS_WEBGPU
int syn_register_webgpu(const image_t *fixed, const image_t *moving,
                         const float init_affine_44[4][4],
                         syn_opts_t opts, syn_result_t *result);
#endif

#ifdef CFIREANTS_HAS_METAL
int syn_register_metal(const image_t *fixed, const image_t *moving,
                        const float init_affine_44[4][4],
                        syn_opts_t opts, syn_result_t *result);
#endif

/* Evaluate SyN result: warp moving into fixed space */
int syn_evaluate(const image_t *fixed, const image_t *moving,
                 const syn_result_t *result, tensor_t *output);

/* ------------------------------------------------------------------ */
/* Transform output                                                    */
/* ------------------------------------------------------------------ */

/* The warp a SyN result applies after the affine: fwd composed with inverse(rev),
 * on a [D,H,W] grid, in the normalized coordinates of the moving image. For
 * Greedy this is result.disp. Allocates total [1,D,H,W,3]. */
int syn_total_disp(const syn_result_t *result, int D, int H, int W, tensor_t *total);

/* Convert such a warp to the ITK/ANTs convention on the fixed grid (LPS, mm):
 * moving point = A * (x + u(x)) for a fixed point x. Allocates mm [1,D,H,W,3]. */
int transform_disp_to_mm(const image_t *fixed, const image_t *moving,
                         const float affine_44[4][4], const tensor_t *disp,
                         tensor_t *mm);

/* Write A as 4x4 text (fixed point -> moving point, LPS mm), the format that
 * --init-affine reads. */
int transform_save_affine(const char *path, const float affine_44[4][4]);

/* Write u as a 5-D NIfTI vector image (nx, ny, nz, 1, 3) with the grid of
 * ref_path, the fixed image. The vectors stay in LPS mm. */
int transform_save_warp(const char *path, const char *ref_path, const tensor_t *mm);

#ifdef __cplusplus
}
#endif

#endif /* CFIREANTS_REGISTRATION_H */
