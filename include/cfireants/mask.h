/*
 * mask.h - Registration with missing tissue
 *
 * Added to cfireants, 2026-12.
 *
 * A mask marks the voxels of an image that hold data. Masked voxels take no part
 * in the pyramids, the local means of the CC loss, or the mean over the image.
 * CPU backend, CC loss.
 */

#ifndef CFIREANTS_MASK_H
#define CFIREANTS_MASK_H

#include "cfireants/image.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Weights (0..1) of one pyramid level. on = 0: no mask, use the plain loss. */
typedef struct {
    int on;
    tensor_t fixed, moving;   /* [1,1,D,H,W], on the grids of the two images */
} mask_level_t;

/* Load a mask and make it 0/1 (a voxel is valid above 0.5). Stops when its size
 * is not that of the image `of`, or when no voxel is valid. Returns 0 on success. */
int mask_load(image_t *mask, const char *path, const image_t *of, const char *option);

/* out = img, and 0 where it is masked, with its own data and the coordinates of img. */
int mask_apply(const image_t *img, const image_t *mask, image_t *out);

/* Size check for the entry points. Either mask may be NULL. Returns 0 when fine. */
int mask_check(const image_t *fixed, const image_t *moving,
               const image_t *fixed_mask, const image_t *moving_mask, const char *who);

/* Build the weights of a level and replace both images of that level by averages
 * of valid voxels only. A NULL mask means that all voxels of that image are valid.
 *   f, m:         sizes D,H,W of the level
 *   blur_moving:  1 = also smooth the moving image by half a shrink factor, as the
 *                 rigid and SyN pyramids do */
int mask_level_build(const image_t *fixed, const image_t *moving,
                     const image_t *fixed_mask, const image_t *moving_mask,
                     const int f[3], const int m[3], int blur_moving,
                     tensor_t *fixed_down, tensor_t *moving_down, mask_level_t *level);
void mask_level_free(mask_level_t *level);

/* Weight of each voxel of the sampling grid: valid in the fixed image and, where
 * it lands, in the moving image. Outside the moving image it is 0.
 * fixed_grid: where the fixed image is sampled (SyN), or NULL for its own grid. */
int mask_weights(const mask_level_t *level, const tensor_t *grid,
                 const tensor_t *fixed_grid, tensor_t *weights);

/* The CC loss of cpu_cc_loss_3d over valid voxels only: every local mean and the mean over the
 * image are weighted by w (0..1, [D,H,W]), and voxels with too little valid
 * neighborhood are left out. The gradient treats w as fixed. B = C = 1. */
int cpu_cc_loss_masked_3d(const tensor_t *pred, const tensor_t *target, const float *w,
                          int kernel_size, float *loss_out, tensor_t *grad_pred);

/* CC loss with the weights of a level, for moved = moving(grid). */
int mask_cc_loss(const mask_level_t *level, const tensor_t *moved, const tensor_t *fixed_down,
                 const tensor_t *grid, int kernel_size, float *loss, tensor_t *grad_moved);

/* CC (k=9) of a finished registration over valid voxels, at full resolution.
 * grid: where the moving image is sampled. What a masked voxel holds is not read. */
int mask_final_ncc(const image_t *fixed, const image_t *moving,
                   const image_t *fixed_mask, const image_t *moving_mask,
                   const tensor_t *grid, float *ncc_loss);

/* The same for a fixed->moving affine. */
int mask_affine_ncc(const image_t *fixed, const image_t *moving,
                    const image_t *fixed_mask, const image_t *moving_mask,
                    const float affine[3][4], float *ncc_loss);

#ifdef __cplusplus
}
#endif

#endif /* CFIREANTS_MASK_H */
