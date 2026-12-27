/*
 * syn.c - Symmetric Normalization (SyN) deformable registration
 *
 * SyN optimizes two displacement fields (matching GPU pipeline):
 *   fwd_warp: maps fixed → midpoint (applied to moving image via affine)
 *   rev_warp: maps fixed → midpoint (applied to fixed image directly)
 *
 * Per iteration (WarpAdam with compositive update):
 *   1. sampling_grids = base + warp (no pre-smoothing)
 *   2. moved = grid_sample(moving_blur, fwd_sg)
 *   3. fixed_warped = grid_sample(fixed_down, rev_sg)
 *   4. fused CC loss → gradients for both pred and target
 *   5. grid_sample_backward for both warps
 *   6. Smooth gradients
 *   7. WarpAdam: moments, direction, normalize, scale
 *   8. Compositive update + smooth → new warp
 *
 * Modified from upstream cfireants, 2026-12:
 *   - single planes (nz = 1)
 *   - option to write the affine and the displacement field
 *   - option to smooth a warp without loss at the borders
 *   - masks for missing tissue
 */

#include "cfireants/registration.h"
#include "cfireants/interpolator.h"
#include "cfireants/losses.h"
#include "cfireants/mask.h"
#include "cfireants/utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* CC over valid voxels, with the gradient for each of the two warped images. The
 * loss is symmetric, so the second gradient is the first one with swapped roles. */
static void masked_cc_both(const mask_level_t *mask, const tensor_t *moved,
                           const tensor_t *fixed_warped, const tensor_t *fwd_grid,
                           const tensor_t *rev_grid, int ks, float *loss,
                           tensor_t *grad_moved, tensor_t *grad_fixed_warped) {
    tensor_t w;
    mask_weights(mask, fwd_grid, rev_grid, &w);
    cpu_cc_loss_masked_3d(moved, fixed_warped, tensor_data_f32(&w), ks, loss, grad_moved);
    cpu_cc_loss_masked_3d(fixed_warped, moved, tensor_data_f32(&w), ks, NULL, grad_fixed_warped);
    tensor_free(&w);
}

/* Separable Gaussian blur on [D,H,W,3] interleaved displacement field (in-place) */
int syn_register(const image_t *fixed, const image_t *moving,
                 const float init_affine_44[4][4],
                 syn_opts_t opts, syn_result_t *result) {
    memset(result, 0, sizeof(syn_result_t));
    if (image_check_planes(fixed, moving, 1, "syn_register") != 0) return -1;
    if (mask_check(fixed, moving, opts.fixed_mask, opts.moving_mask, "syn_register") != 0) return -1;
    memcpy(result->affine_44, init_affine_44, 16 * sizeof(float));

    int fD = fixed->data.shape[2], fH = fixed->data.shape[3], fW = fixed->data.shape[4];
    int mD = moving->data.shape[2], mH = moving->data.shape[3], mW = moving->data.shape[4];

    /* Combined torch-space affine for forward warp */
    mat44d phys_d, tmp, combined;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            phys_d.m[i][j] = init_affine_44[i][j];
    mat44d_mul(&tmp, &phys_d, &fixed->meta.torch2phy);
    mat44d_mul(&combined, &moving->meta.phy2torch, &tmp);

    tensor_t combined_aff;
    {
        int s[3] = {1, 3, 4};
        tensor_alloc(&combined_aff, 3, s, DTYPE_FLOAT32, DEVICE_CPU);
        float *d = tensor_data_f32(&combined_aff);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++)
                d[i*4+j] = (float)combined.m[i][j];
    }

    tensor_t identity_aff;
    {
        int s[3] = {1, 3, 4};
        tensor_alloc(&identity_aff, 3, s, DTYPE_FLOAT32, DEVICE_CPU);
        float *d = tensor_data_f32(&identity_aff);
        memset(d, 0, 12 * sizeof(float));
        d[0] = d[5] = d[10] = 1.0f;
    }

    /* Displacement fields */
    tensor_t fwd_disp, rev_disp;
    tensor_init(&fwd_disp); tensor_init(&rev_disp);

    /* WarpAdam states */
    tensor_t fwd_m, fwd_v, rev_m, rev_v;
    tensor_init(&fwd_m); tensor_init(&fwd_v);
    tensor_init(&rev_m); tensor_init(&rev_v);
    int fwd_step = 0, rev_step = 0;
    float beta1 = 0.9f, beta2 = 0.99f, eps = 1e-8f;

    /* With normalized borders the step leaves the warp unsmoothed, and the
     * normalized blur follows it. */
    void (*blur_disp)(float *, int, int, int, float) =
        opts.normalize_borders ? cpu_blur_disp_dhw3_norm : cpu_blur_disp_dhw3;
    float step_sigma = opts.normalize_borders ? 0 : opts.smooth_warp_sigma;

    for (int si = 0; si < opts.n_scales; si++) {
        int scale = opts.scales[si];
        int iters = opts.iterations[si];

        int dD = (scale > 1) ? fD/scale : fD;
        int dH = (scale > 1) ? fH/scale : fH;
        int dW = (scale > 1) ? fW/scale : fW;
        if (dD < 8) dD = (fD == 1) ? 1 : 8; if (dH < 8) dH = 8; if (dW < 8) dW = 8;
        if (scale == 1) { dD = fD; dH = fH; dW = fW; }

        /* SyN: moving is NOT downsampled — it stays at full resolution.
         * Instead, moving is blurred at full res (matching Python _smooth_image_not_mask) */
        tensor_t fixed_down, moving_blur;
        int mbD = mD, mbH = mH, mbW = mW;  /* moving_blur dimensions = full moving */

        if (scale > 1) {
            int fds[5] = {1, 1, dD, dH, dW};
            tensor_alloc(&fixed_down, 5, fds, DTYPE_FLOAT32, DEVICE_CPU);
            cpu_blur_downsample(tensor_data_f32(&fixed->data),
                                 tensor_data_f32(&fixed_down),
                                 fD, fH, fW, dD, dH, dW);

            /* Blur moving at full resolution (matching Python/CUDA/Metal SyN) */
            int mbs[5] = {1, 1, mD, mH, mW};
            tensor_alloc(&moving_blur, 5, mbs, DTYPE_FLOAT32, DEVICE_CPU);
            memcpy(tensor_data_f32(&moving_blur), tensor_data_f32(&moving->data),
                   (size_t)mD*mH*mW*sizeof(float));
            cpu_blur_volume(tensor_data_f32(&moving_blur), mD, mH, mW,
                             0.5f * (float)fD / (float)dD,
                             0.5f * (float)fH / (float)dH,
                             0.5f * (float)fW / (float)dW,
                             2.0f);
        } else {
            tensor_view(&fixed_down, &fixed->data);
            tensor_view(&moving_blur, &moving->data);
        }

        mask_level_t mask;
        int f_size[3] = {dD, dH, dW}, m_size[3] = {mD, mH, mW};
        if (mask_level_build(fixed, moving, opts.fixed_mask, opts.moving_mask, f_size, m_size,
                             scale > 1, &fixed_down, &moving_blur, &mask) != 0) return -1;

        long spatial = (long)dD * dH * dW;
        size_t n3 = (size_t)spatial * 3;

        /* Resize or allocate displacement fields */
        if (fwd_disp.data == NULL) {
            int ds[5] = {1, dD, dH, dW, 3};
            tensor_alloc(&fwd_disp, 5, ds, DTYPE_FLOAT32, DEVICE_CPU);
            tensor_alloc(&rev_disp, 5, ds, DTYPE_FLOAT32, DEVICE_CPU);
        } else if (fwd_disp.shape[1] != dD || fwd_disp.shape[2] != dH || fwd_disp.shape[3] != dW) {
            tensor_t new_fwd, new_rev;
            cpu_resize_disp(&fwd_disp, &new_fwd, dD, dH, dW);
            cpu_resize_disp(&rev_disp, &new_rev, dD, dH, dW);
            tensor_free(&fwd_disp); tensor_free(&rev_disp);
            fwd_disp = new_fwd; rev_disp = new_rev;
        }

        /* Reset WarpAdam state */
        tensor_free(&fwd_m); tensor_free(&fwd_v);
        tensor_free(&rev_m); tensor_free(&rev_v);
        {
            int as[5] = {1, dD, dH, dW, 3};
            tensor_alloc(&fwd_m, 5, as, DTYPE_FLOAT32, DEVICE_CPU);
            tensor_alloc(&fwd_v, 5, as, DTYPE_FLOAT32, DEVICE_CPU);
            tensor_alloc(&rev_m, 5, as, DTYPE_FLOAT32, DEVICE_CPU);
            tensor_alloc(&rev_v, 5, as, DTYPE_FLOAT32, DEVICE_CPU);
        }
        fwd_step = 0; rev_step = 0;

        if (cfireants_verbose >= 2) fprintf(stderr, "  SyN scale %d: fixed[%d,%d,%d] moving_blur[%d,%d,%d] x %d iters\n",
                scale, dD, dH, dW, mbD, mbH, mbW, iters);

        /* Generate base grids */
        int gs[3] = {dD, dH, dW};
        tensor_t fwd_base, rev_base;
        affine_grid_3d(&combined_aff, gs, &fwd_base);
        affine_grid_3d(&identity_aff, gs, &rev_base);

        float *adam_dir_fwd = (float *)calloc(n3, sizeof(float));
        float *adam_dir_rev = (float *)calloc(n3, sizeof(float));

        float prev_loss = 1e30f;
        int converge_count = 0;

        for (int it = 0; it < iters; it++) {
            /* 1. sampling_grids = base + warp (no pre-smoothing) */
            tensor_t fwd_sg, rev_sg;
            {
                int sgs[5] = {1, dD, dH, dW, 3};
                tensor_alloc(&fwd_sg, 5, sgs, DTYPE_FLOAT32, DEVICE_CPU);
                tensor_alloc(&rev_sg, 5, sgs, DTYPE_FLOAT32, DEVICE_CPU);
                float *f = tensor_data_f32(&fwd_sg), *r = tensor_data_f32(&rev_sg);
                const float *fb = tensor_data_f32(&fwd_base), *rb = tensor_data_f32(&rev_base);
                const float *fd = tensor_data_f32(&fwd_disp), *rd = tensor_data_f32(&rev_disp);
                for (size_t i = 0; i < n3; i++) {
                    f[i] = fb[i] + fd[i];
                    r[i] = rb[i] + rd[i];
                }
            }

            /* 2-3. Sample images */
            tensor_t moved, fixed_warped;
            cpu_grid_sample_3d_forward(&moving_blur, &fwd_sg, &moved, 1);
            cpu_grid_sample_3d_forward(&fixed_down, &rev_sg, &fixed_warped, 1);

            /* 4. Fused CC loss — matching Metal fused_cc.cu exactly */
            float loss;
            tensor_t grad_moved, grad_fixed_warped;
            if (mask.on)
                masked_cc_both(&mask, &moved, &fixed_warped, &fwd_sg, &rev_sg,
                               opts.cc_kernel_size, &loss, &grad_moved, &grad_fixed_warped);
            else
                cpu_fused_cc_loss(&moved, &fixed_warped, opts.cc_kernel_size, &loss,
                                   &grad_moved, &grad_fixed_warped);

            /* 5. Backward through grid_sample */
            tensor_t grad_fwd_grid, grad_rev_grid;
            cpu_grid_sample_3d_backward(&grad_moved, &moving_blur, &fwd_sg, &grad_fwd_grid, 1);
            cpu_grid_sample_3d_backward(&grad_fixed_warped, &fixed_down, &rev_sg, &grad_rev_grid, 1);

            /* 6. Smooth gradients */
            float *gfwd = tensor_data_f32(&grad_fwd_grid);
            float *grev = tensor_data_f32(&grad_rev_grid);
            blur_disp(gfwd, dD, dH, dW, opts.smooth_grad_sigma);
            blur_disp(grev, dD, dH, dW, opts.smooth_grad_sigma);

            /* 7-8. WarpAdam step for both warps */
            cpu_warp_adam_step(tensor_data_f32(&fwd_disp), gfwd,
                               tensor_data_f32(&fwd_m), tensor_data_f32(&fwd_v),
                               adam_dir_fwd, dD, dH, dW, &fwd_step,
                               opts.lr, beta1, beta2, eps, step_sigma);
            cpu_warp_adam_step(tensor_data_f32(&rev_disp), grev,
                               tensor_data_f32(&rev_m), tensor_data_f32(&rev_v),
                               adam_dir_rev, dD, dH, dW, &rev_step,
                               opts.lr, beta1, beta2, eps, step_sigma);
            if (opts.normalize_borders) {
                blur_disp(tensor_data_f32(&fwd_disp), dD, dH, dW, opts.smooth_warp_sigma);
                blur_disp(tensor_data_f32(&rev_disp), dD, dH, dW, opts.smooth_warp_sigma);
            }

            /* Cleanup iteration tensors (before potential break) */
            tensor_free(&fwd_sg); tensor_free(&rev_sg);
            tensor_free(&moved); tensor_free(&fixed_warped);
            tensor_free(&grad_moved); tensor_free(&grad_fixed_warped);
            tensor_free(&grad_fwd_grid); tensor_free(&grad_rev_grid);

            if (it % 50 == 0 || it == iters - 1)
                if (cfireants_verbose >= 2) fprintf(stderr, "    iter %d/%d loss=%.6f\n", it, iters, loss);

            if (fabsf(loss - prev_loss) < opts.tolerance) {
                converge_count++;
                if (converge_count >= opts.max_tolerance_iters) {
                    if (cfireants_verbose >= 2) fprintf(stderr, "    Converged at iter %d\n", it);
                    break;
                }
            } else { converge_count = 0; }
            prev_loss = loss;
        }

        free(adam_dir_fwd); free(adam_dir_rev);
        tensor_free(&fwd_base); tensor_free(&rev_base);
        if (scale > 1 || mask.on) { tensor_free(&fixed_down); tensor_free(&moving_blur); }
        mask_level_free(&mask);
    }

    /* Free WarpAdam state */
    tensor_free(&fwd_m); tensor_free(&fwd_v);
    tensor_free(&rev_m); tensor_free(&rev_v);

    /* Store results */
    result->fwd_disp = fwd_disp;
    result->rev_disp = rev_disp;

    /* Evaluate NCC at full resolution */
    {
        tensor_t moved_eval;
        syn_evaluate(fixed, moving, result, &moved_eval);
        result->moved = moved_eval;
        cpu_cc_loss_3d(&moved_eval, &fixed->data, 9, &result->ncc_loss, NULL);
        if (opts.fixed_mask || opts.moving_mask) {
            tensor_t grid, total;
            affine_grid_3d(&combined_aff, fixed->data.shape + 2, &grid);
            if (syn_total_disp(result, fD, fH, fW, &total) == 0) {
                for (size_t i = 0; i < grid.numel; i++)
                    tensor_data_f32(&grid)[i] += tensor_data_f32(&total)[i];
                mask_final_ncc(fixed, moving, opts.fixed_mask, opts.moving_mask,
                               &grid, &result->ncc_loss);
            }
            tensor_free(&grid); tensor_free(&total);
        }
    }

    tensor_free(&combined_aff);
    tensor_free(&identity_aff);

    return 0;
}

/* cpu_warp_inverse is now in utils.c */

int syn_evaluate(const image_t *fixed, const image_t *moving,
                 const syn_result_t *result, tensor_t *output) {
    int fD = fixed->data.shape[2], fH = fixed->data.shape[3], fW = fixed->data.shape[4];
    long fSp = (long)fD * fH * fW;
    size_t n3 = (size_t)fSp * 3;

    /* Build combined affine */
    mat44d phys_d, tmp2, comb;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            phys_d.m[i][j] = result->affine_44[i][j];
    mat44d_mul(&tmp2, &phys_d, &fixed->meta.torch2phy);
    mat44d_mul(&comb, &moving->meta.phy2torch, &tmp2);
    tensor_t combined_aff;
    {
        int s[3] = {1, 3, 4};
        tensor_alloc(&combined_aff, 3, s, DTYPE_FLOAT32, DEVICE_CPU);
        float *d = tensor_data_f32(&combined_aff);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++)
                d[i*4+j] = (float)comb.m[i][j];
    }

    int gs[3] = {fD, fH, fW};
    tensor_t base_grid;
    affine_grid_3d(&combined_aff, gs, &base_grid);

    /* Resize warps to full resolution if needed */
    tensor_t full_fwd, full_rev;
    if (result->fwd_disp.shape[1] != fD || result->fwd_disp.shape[2] != fH || result->fwd_disp.shape[3] != fW) {
        cpu_resize_disp(&result->fwd_disp, &full_fwd, fD, fH, fW);
        cpu_resize_disp(&result->rev_disp, &full_rev, fD, fH, fW);
    } else {
        tensor_view(&full_fwd, &result->fwd_disp);
        tensor_view(&full_rev, &result->rev_disp);
    }

    /* Invert reverse warp (550 iterations of fixed-point, matching GPU) */
    if (cfireants_verbose >= 2) fprintf(stderr, "  Warp inverse: 550 iters at [%d,%d,%d]\n", fD, fH, fW);
    float *inv_rev = (float *)malloc(n3 * sizeof(float));
    cpu_warp_inverse(tensor_data_f32(&full_rev), inv_rev, fD, fH, fW, 550);

    /* Compose: composed = inv_rev + interp(fwd, identity + inv_rev) */
    float *composed = (float *)malloc(n3 * sizeof(float));
    const float *h_fwd = tensor_data_f32(&full_fwd);
    for (long s = 0; s < fSp; s++) {
        int w = s % fW, h = (int)((s / fW) % fH), d = (int)(s / ((long)fH * fW));
        float nx = (fW>1) ? 2.0f*w/(fW-1)-1.0f : 0;
        float ny = (fH>1) ? 2.0f*h/(fH-1)-1.0f : 0;
        float nz = (fD>1) ? 2.0f*d/(fD-1)-1.0f : 0;
        float ux=inv_rev[s*3], uy=inv_rev[s*3+1], uz=inv_rev[s*3+2];
        float sx=nx+ux, sy=ny+uy, sz=nz+uz;
        float ix=(sx+1)*0.5f*(fW-1), iy=(sy+1)*0.5f*(fH-1), iz=(sz+1)*0.5f*(fD-1);
        int x0=(int)floorf(ix), y0=(int)floorf(iy), z0=(int)floorf(iz);
        float fx=ix-x0, fy=iy-y0, fz=iz-z0;
        #define FW(dd,hh,ww,c) ((dd)>=0&&(dd)<fD&&(hh)>=0&&(hh)<fH&&(ww)>=0&&(ww)<fW?\
            h_fwd[((long)(dd)*fH+(hh))*fW*3+(ww)*3+(c)]:0.0f)
        float wt[8]={(1-fx)*(1-fy)*(1-fz),fx*(1-fy)*(1-fz),(1-fx)*fy*(1-fz),fx*fy*(1-fz),
                     (1-fx)*(1-fy)*fz,fx*(1-fy)*fz,(1-fx)*fy*fz,fx*fy*fz};
        int dz[8]={z0,z0,z0,z0,z0+1,z0+1,z0+1,z0+1};
        int dy[8]={y0,y0,y0+1,y0+1,y0,y0,y0+1,y0+1};
        int dx[8]={x0,x0+1,x0,x0+1,x0,x0+1,x0,x0+1};
        float u[3] = {ux, uy, uz};
        for (int c=0;c<3;c++) {
            float v=0; for(int k=0;k<8;k++) v+=wt[k]*FW(dz[k],dy[k],dx[k],c);
            composed[s*3+c] = u[c] + v;
        }
        #undef FW
    }
    free(inv_rev);

    /* sampling_grid = base + composed */
    tensor_t sg;
    {
        int sgs[5] = {1, fD, fH, fW, 3};
        tensor_alloc(&sg, 5, sgs, DTYPE_FLOAT32, DEVICE_CPU);
        float *sd = tensor_data_f32(&sg);
        const float *b = tensor_data_f32(&base_grid);
        for (size_t i = 0; i < n3; i++) sd[i] = b[i] + composed[i];
    }
    free(composed);

    cpu_grid_sample_3d_forward(&moving->data, &sg, output, 1);

    tensor_free(&sg);
    if (full_fwd.owns_data) tensor_free(&full_fwd);
    if (full_rev.owns_data) tensor_free(&full_rev);
    tensor_free(&base_grid);
    tensor_free(&combined_aff);
    return 0;
}
