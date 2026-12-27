/*
 * utils.h - Image processing utilities
 *
 * Modified from upstream cfireants, 2026-12:
 *   - option to write the affine and the displacement field
 *   - option to smooth a warp without loss at the borders
 */

#ifndef CFIREANTS_UTILS_H
#define CFIREANTS_UTILS_H

#include "cfireants/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Build 1D Gaussian kernel using erf integration.
 * Caller must free(*kernel_out). */
int make_gaussian_kernel(float sigma, float truncated,
                          float **kernel_out, int *len_out);

/* Separable 3D Gaussian blur (CPU, in-place on a copy).
 *   input:  [B, C, D, H, W]
 *   output: [B, C, D, H, W] (allocated by this function)
 *   sigma:  standard deviation (same for all dims)
 *   truncated: kernel extent in units of sigma (e.g. 4.0)
 * Returns 0 on success. */
int cpu_gaussian_blur_3d(const tensor_t *input, tensor_t *output,
                         float sigma, float truncated);

/* Adam optimizer step (CPU).
 * Updates param in-place: param -= lr * corrected_update
 *   param, grad, exp_avg, exp_avg_sq: same shape, float32
 *   lr, beta1, beta2, eps: Adam hyperparameters
 *   step: 1-based step count (for bias correction)
 * Returns 0 on success. */
int cpu_adam_step(tensor_t *param, const tensor_t *grad,
                 tensor_t *exp_avg, tensor_t *exp_avg_sq,
                 float lr, float beta1, float beta2, float eps, int step);

/* Per-axis Gaussian blur (CPU).
 *   data: [D, H, W] single-channel volume (modified in-place)
 *   sigma_d/h/w: per-axis standard deviations
 *   truncated: kernel extent in units of sigma */
void cpu_blur_volume(float *data, int D, int H, int W,
                      float sigma_d, float sigma_h, float sigma_w,
                      float truncated);

/* Gaussian blur + trilinear resize (CPU, matching GPU blur_downsample).
 *   input:  [B, C, iD, iH, iW] (B*C must be 1)
 *   output: [1, 1, oD, oH, oW] (pre-allocated)
 *   Anti-aliasing: sigma = 0.5 * in_dim / out_dim per axis */
void cpu_blur_downsample(const float *input, float *output,
                          int iD, int iH, int iW,
                          int oD, int oH, int oW);

/* Trilinear interpolation for resizing (CPU).
 *   input:  [B, C, D, H, W]
 *   output: [B, C, D', H', W'] (pre-allocated with target shape)
 *   align_corners: if true, corner pixels are aligned
 * Returns 0 on success. */
int cpu_trilinear_resize(const tensor_t *input, tensor_t *output,
                         int align_corners);

/* Fixed-point warp inverse: inv = -interp(u, id + inv), iterated n_iters times.
 * u: [D,H,W,3] forward displacement field
 * inv: [D,H,W,3] output inverse (pre-allocated, zeroed on entry)
 * Uses trilinear interpolation with zeros padding. */
void cpu_warp_inverse(const float *u, float *inv, int D, int H, int W, int n_iters);

/* Compose in place: inv = inv + interp(fwd, id + inv), both [D,H,W,3]. */
void cpu_compose_disp(const float *fwd, float *inv, int D, int H, int W);

/* Trilinear resize of a [1,D,H,W,3] displacement field. Allocates out. */
int cpu_resize_disp(const tensor_t *in, tensor_t *out, int nD, int nH, int nW);

/* 1 when no value is NaN or infinite. Looks at the bits: with -ffast-math the
 * compiler may drop isfinite(). */
int cpu_all_finite(const float *v, size_t n);

/* Moving-image pyramid dimensions for a given fixed-image shrink factor.
 * The shrink factor is defined on the fixed image. Applying the same integer
 * factor to the moving image drives the moving coarser than the fixed whenever
 * its voxels are larger: a 2mm moving against a 1mm fixed at scale 4 becomes
 * 8mm against 4mm, and the optimiser fits blur instead of anatomy. This caps
 * the moving factor so its physical resolution is never coarser than the
 * fixed's at that level. Spacing is indexed [W,H,D] as in image_meta_t. */
void moving_pyramid_size(int scale, const double fixed_spacing[3],
                         const double moving_spacing[3], int mD, int mH, int mW,
                         int *odD, int *odH, int *odW);

/* Separable Gaussian blur of a [D,H,W,3] displacement field in place. */
void cpu_blur_disp_dhw3(float *data, int D, int H, int W, float sigma);

/* The same blur, divided by the part of the kernel that lies inside the grid:
 * a constant field stays constant up to the border. */
void cpu_blur_disp_dhw3_norm(float *data, int D, int H, int W, float sigma);

/* WarpAdam step on a [D,H,W,3] displacement field (matches GPU warp_adam):
 * Adam moments -> direction, max-L2 normalize, compositive update, smooth.
 * adam_dir is caller scratch of the same size; warp is updated in place. */
void cpu_warp_adam_step(float *warp, const float *grad, float *exp_avg, float *exp_avg_sq,
                        float *adam_dir, int D, int H, int W, int *step_t,
                        float lr, float beta1, float beta2, float eps, float smooth_warp_sigma);

#ifdef __cplusplus
}
#endif

#endif /* CFIREANTS_UTILS_H */
