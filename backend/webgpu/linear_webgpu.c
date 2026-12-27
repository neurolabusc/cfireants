/*
 * linear_webgpu.c - WebGPU rigid and affine registration
 *
 * Faithful clone of linear_gpu.cu. Images stay on WebGPU device.
 * Only scalar loss and small parameter gradients (7 or 12) come back
 * to CPU for the Adam update.
 *
 * FFT downsample uses the kissfft CPU fallback.
 *
 * Modified from upstream cfireants, 2026-12:
 *   - single planes (nz = 1)
 *   - masks for missing tissue
 */

#include "webgpu_context.h"
#include "webgpu_kernels.h"
#include "cfireants/tensor.h"
#include "cfireants/image.h"
#include "cfireants/registration.h"
#include "cfireants/utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ------------------------------------------------------------------ */
/* Quaternion utilities (same as linear_gpu.cu, on CPU)                */
/* ------------------------------------------------------------------ */

static void quat_to_rotmat(const float q[4], float R[3][3]) {
    float norm = sqrtf(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
    if (norm < 1e-8f) norm = 1e-8f;
    float w=q[0]/norm, x=q[1]/norm, y=q[2]/norm, z=q[3]/norm;
    R[0][0]=1-2*(y*y+z*z); R[0][1]=2*(x*y-w*z);   R[0][2]=2*(x*z+w*y);
    R[1][0]=2*(x*y+w*z);   R[1][1]=1-2*(x*x+z*z); R[1][2]=2*(y*z-w*x);
    R[2][0]=2*(x*z-w*y);   R[2][1]=2*(y*z+w*x);   R[2][2]=1-2*(x*x+y*y);
}

static void quat_rotmat_jacobian(const float q[4], float dR_dq[4][3][3]) {
    float norm = sqrtf(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
    if (norm < 1e-8f) norm = 1e-8f;
    float inv_n = 1.0f / norm;
    float w=q[0]*inv_n, x=q[1]*inv_n, y=q[2]*inv_n, z=q[3]*inv_n;
    dR_dq[0][0][0]=0;          dR_dq[0][0][1]=-2*z*inv_n; dR_dq[0][0][2]=2*y*inv_n;
    dR_dq[0][1][0]=2*z*inv_n;  dR_dq[0][1][1]=0;          dR_dq[0][1][2]=-2*x*inv_n;
    dR_dq[0][2][0]=-2*y*inv_n; dR_dq[0][2][1]=2*x*inv_n;  dR_dq[0][2][2]=0;
    dR_dq[1][0][0]=0;          dR_dq[1][0][1]=2*y*inv_n;   dR_dq[1][0][2]=2*z*inv_n;
    dR_dq[1][1][0]=2*y*inv_n;  dR_dq[1][1][1]=-4*x*inv_n; dR_dq[1][1][2]=-2*w*inv_n;
    dR_dq[1][2][0]=2*z*inv_n;  dR_dq[1][2][1]=2*w*inv_n;  dR_dq[1][2][2]=-4*x*inv_n;
    dR_dq[2][0][0]=-4*y*inv_n; dR_dq[2][0][1]=2*x*inv_n;  dR_dq[2][0][2]=2*w*inv_n;
    dR_dq[2][1][0]=2*x*inv_n;  dR_dq[2][1][1]=0;          dR_dq[2][1][2]=2*z*inv_n;
    dR_dq[2][2][0]=-2*w*inv_n; dR_dq[2][2][1]=2*z*inv_n;  dR_dq[2][2][2]=-4*y*inv_n;
    dR_dq[3][0][0]=-4*z*inv_n; dR_dq[3][0][1]=-2*w*inv_n; dR_dq[3][0][2]=2*x*inv_n;
    dR_dq[3][1][0]=2*w*inv_n;  dR_dq[3][1][1]=-4*z*inv_n; dR_dq[3][1][2]=2*y*inv_n;
    dR_dq[3][2][0]=2*x*inv_n;  dR_dq[3][2][1]=2*y*inv_n;  dR_dq[3][2][2]=0;
}

/* ------------------------------------------------------------------ */
/* Helper: downsample image (delegates to shared wgpu_downsample_image) */
/* ------------------------------------------------------------------ */

/* Helper: apply per-axis Gaussian blur on GPU */
static void blur_moving_gpu(WGPUBuffer buf, int D, int H, int W,
                              int fD, int fH, int fW, int dD, int dH, int dW) {
    float sig_d = 0.5f * (float)fD / (float)dD;
    float sig_h = 0.5f * (float)fH / (float)dH;
    float sig_w = 0.5f * (float)fW / (float)dW;
    wgpu_blur_volume(buf, D, H, W, sig_d, sig_h, sig_w);
}

static int linear_webgpu_abort(const char *stage, const char *message) {
    fprintf(stderr, "%s: %s\n", stage, message);
    wgpu_context_cleanup();
    return -1;
}

/* ------------------------------------------------------------------ */
/* GPU rigid registration (WebGPU)                                     */
/* ------------------------------------------------------------------ */

static int rigid_optimize_webgpu(const image_t *fixed, const image_t *moving,
                                 const moments_result_t *moments_init,
                                 rigid_opts_t opts, rigid_result_t *result)
{
    wgpu_clear_fatal_error();
    memset(result, 0, sizeof(rigid_result_t));

    int fD=fixed->data.shape[2], fH=fixed->data.shape[3], fW=fixed->data.shape[4];
    int mD=moving->data.shape[2], mH=moving->data.shape[3], mW=moving->data.shape[4];

    /* Upload images to WebGPU */
    fprintf(stderr, "  rigid_register_webgpu: uploading images [%d,%d,%d] + [%d,%d,%d]\n",
            fD, fH, fW, mD, mH, mW);
    WGPUBufferUsage usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
    WGPUBuffer d_fixed = wgpu_create_buffer((size_t)fD*fH*fW*4, usage, "fixed");
    WGPUBuffer d_moving = wgpu_create_buffer((size_t)mD*mH*mW*4, usage, "moving");
    fprintf(stderr, "  rigid: buffers created, writing data...\n");
    wgpu_write_buffer(d_fixed, 0, fixed->data.data, (size_t)fD*fH*fW*4);
    wgpu_write_buffer(d_moving, 0, moving->data.data, (size_t)mD*mH*mW*4);
    if (wgpu_had_fatal_error())
        return linear_webgpu_abort("rigid_register_webgpu",
                                   "image allocation failed");
    fprintf(stderr, "  rigid: data uploaded\n");

    /* Initialize parameters on CPU (identical to CUDA) */
    float quat[4] = {1, 0, 0, 0};
    float transl[3] = {0, 0, 0};
    float moment[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    float center[3];
    for (int i = 0; i < 3; i++)
        center[i] = (float)fixed->meta.torch2phy.m[i][3];

    if (moments_init) {
        memcpy(moment, moments_init->Rf, sizeof(moment));
        for (int i = 0; i < 3; i++) {
            transl[i] = moments_init->tf[i] - center[i];
            for (int j = 0; j < 3; j++)
                transl[i] += moment[i][j] * center[j];
        }
    }

    float adam_m[7]={0}, adam_v[7]={0};
    int adam_step = 0;
    float lr = opts.lr, beta1=0.9f, beta2=0.999f, eps=1e-8f;

    const mat44d *fixed_t2p = &fixed->meta.torch2phy;
    const mat44d *moving_p2t = &moving->meta.phy2torch;

    fprintf(stderr, "  rigid: parameter init done, entering scale loop (n_scales=%d)\n", opts.n_scales);
    for (int si = 0; si < opts.n_scales; si++) {
        int scale = opts.scales[si];
        int iters = opts.iterations[si];

        int dD = (scale > 1) ? fD/scale : fD;
        int dH = (scale > 1) ? fH/scale : fH;
        int dW = (scale > 1) ? fW/scale : fW;
        if (dD < 8) dD = (fD == 1) ? 1 : 8; if (dH < 8) dH = 8; if (dW < 8) dW = 8;
        if (scale == 1) { dD = fD; dH = fH; dW = fW; }

        int mdD, mdH, mdW;
        moving_pyramid_size(scale, fixed->meta.spacing, moving->meta.spacing,
                            mD, mH, mW, &mdD, &mdH, &mdW);
        if (scale == 1) { mdD = mD; mdH = mH; mdW = mW; }

        long spatial = (long)dD * dH * dW;
        long n3 = spatial * 3;

        /* Downsample */
        fprintf(stderr, "  rigid: scale %d, downsampling...\n", scale);
        WGPUBuffer d_fdown, d_mdown;
        if (scale > 1) {
            d_fdown = wgpu_downsample_image(d_fixed, fD, fH, fW, dD, dH, dW, opts.downsample_mode);
            d_mdown = wgpu_downsample_image(d_moving, mD, mH, mW, mdD, mdH, mdW, opts.downsample_mode);
            /* Extra blur on moving for rigid (matching Python) */
            blur_moving_gpu(d_mdown, mdD, mdH, mdW, fD, fH, fW, dD, dH, dW);
        } else {
            d_fdown = d_fixed; d_mdown = d_moving;
            mdD = mD; mdH = mH; mdW = mW;
        }
        if (!d_fdown || !d_mdown || wgpu_had_fatal_error())
            return linear_webgpu_abort("rigid_register_webgpu",
                                       "pyramid allocation failed");

        /* Allocate iteration buffers */
        WGPUBuffer d_aff = wgpu_create_buffer(12*4, usage, "aff");
        WGPUBuffer d_grid = wgpu_create_buffer(n3*4, usage, "grid");
        WGPUBuffer d_moved = wgpu_create_buffer(spatial*4, usage, "moved");
        WGPUBuffer d_grad_moved = wgpu_create_buffer(spatial*4, usage, "gmoved");
        WGPUBuffer d_grad_grid = wgpu_create_buffer(n3*4, usage, "ggrad");
        wgpu_cc_workspace_t cc_workspace = {0};
        if (opts.loss_type == LOSS_CC &&
            wgpu_cc_workspace_init(&cc_workspace, (int)spatial, 1) != 0)
            return linear_webgpu_abort("rigid_register_webgpu",
                                       "CC workspace allocation failed");
        if (wgpu_had_fatal_error())
            return linear_webgpu_abort("rigid_register_webgpu",
                                       "per-scale workspace allocation failed");

        adam_step = 0;
        memset(adam_m, 0, sizeof(adam_m));
        memset(adam_v, 0, sizeof(adam_v));

        fprintf(stderr, "  Rigid GPU scale %d: [%d,%d,%d] x %d iters\n",
                scale, dD, dH, dW, iters);

        float prev_loss = 1e30f;
        int converge_count = 0;

        for (int it = 0; it < iters; it++) {
            /* Build rigid matrix on CPU */
            float R[3][3];
            quat_to_rotmat(quat, R);
            float RM[3][3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    RM[i][j] = 0;
                    for (int k = 0; k < 3; k++)
                        RM[i][j] += R[i][k] * moment[k][j];
                }

            float rigid44[4][4] = {{0}};
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) rigid44[i][j] = RM[i][j];
                rigid44[i][3] = transl[i] + center[i];
                for (int j = 0; j < 3; j++) rigid44[i][3] -= RM[i][j] * center[j];
            }
            rigid44[3][3] = 1.0f;

            mat44d phys_d, tmp_m, comb;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) phys_d.m[i][j] = rigid44[i][j];
            mat44d_mul(&tmp_m, &phys_d, fixed_t2p);
            mat44d_mul(&comb, moving_p2t, &tmp_m);

            float h_aff[12];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 4; j++)
                    h_aff[i*4+j] = (float)comb.m[i][j];

            /* Upload affine, run forward pass on GPU (batched) */
            if (it == 0) fprintf(stderr, "  rigid: first iteration, dispatching shaders...\n");
            wgpu_write_buffer(d_aff, 0, h_aff, 12*4);
            wgpu_begin_batch();
            wgpu_affine_grid_3d(d_aff, d_grid, 1, dD, dH, dW);
            wgpu_grid_sample_3d_fwd(d_mdown, d_grid, d_moved,
                                     1, 1, mdD, mdH, mdW, dD, dH, dW);

            float loss;
            if (opts.loss_type == LOSS_MI) {
                int nbins = opts.mi_num_bins > 0 ? opts.mi_num_bins : 32;
                wgpu_mi_loss_3d_raw(d_moved, d_fdown, d_grad_moved,
                                     dD, dH, dW, nbins, &loss);
            } else {
                wgpu_cc_loss_3d_raw(d_moved, d_fdown, d_grad_moved,
                                     dD, dH, dW, opts.cc_kernel_size, &loss,
                                     &cc_workspace);
            }
            if (wgpu_had_fatal_error()) break;

            /* The loss helper resumes the batch after its small readbacks. */
            wgpu_grid_sample_3d_bwd(d_grad_moved, d_mdown, d_grid,
                                     d_grad_grid, 1, 1, mdD, mdH, mdW, dD, dH, dW);
            /* affine_grid_backward does wgpu_read_buffer which auto-flushes */
            float dL_dA_comb[12];
            wgpu_affine_grid_backward(d_grad_grid, dD, dH, dW, dL_dA_comb);
            if (wgpu_had_fatal_error()) break;

            /* Chain rule: dL/d(phys) */
            mat44d dL_comb_44 = {{{0}}};
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 4; j++)
                    dL_comb_44.m[i][j] = dL_dA_comb[i*4+j];

            mat44d p2t_T, t2p_T, tmp1, dL_dphys;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) {
                    p2t_T.m[i][j] = moving_p2t->m[j][i];
                    t2p_T.m[i][j] = fixed_t2p->m[j][i];
                }
            mat44d_mul(&tmp1, &p2t_T, &dL_comb_44);
            mat44d_mul(&dL_dphys, &tmp1, &t2p_T);

            float dL_dRM[3][3], dL_dt[3];
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++)
                    dL_dRM[i][j] = (float)dL_dphys.m[i][j] - (float)dL_dphys.m[i][3] * center[j];
                dL_dt[i] = (float)dL_dphys.m[i][3];
            }

            float dL_dR[3][3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    dL_dR[i][j] = 0;
                    for (int k = 0; k < 3; k++)
                        dL_dR[i][j] += dL_dRM[i][k] * moment[j][k];
                }

            float dR_dq[4][3][3];
            quat_rotmat_jacobian(quat, dR_dq);
            float dL_dq[4] = {0};
            for (int k = 0; k < 4; k++)
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        dL_dq[k] += dL_dR[i][j] * dR_dq[k][i][j];

            float grad7[7];
            for (int k = 0; k < 4; k++) grad7[k] = dL_dq[k];
            for (int k = 0; k < 3; k++) grad7[4+k] = dL_dt[k];

            /* Adam on CPU */
            adam_step++;
            float bc1 = 1.0f - powf(beta1, (float)adam_step);
            float bc2 = 1.0f - powf(beta2, (float)adam_step);
            float step_size = lr / bc1;

            float params7[7];
            for (int k = 0; k < 4; k++) params7[k] = quat[k];
            for (int k = 0; k < 3; k++) params7[4+k] = transl[k];

            for (int k = 0; k < 7; k++) {
                adam_m[k] = beta1*adam_m[k] + (1-beta1)*grad7[k];
                adam_v[k] = beta2*adam_v[k] + (1-beta2)*grad7[k]*grad7[k];
                float denom = sqrtf(adam_v[k]/bc2) + eps;
                params7[k] -= step_size * adam_m[k] / denom;
            }

            for (int k = 0; k < 4; k++) quat[k] = params7[k];
            for (int k = 0; k < 3; k++) transl[k] = params7[4+k];
            float qnorm = sqrtf(quat[0]*quat[0] + quat[1]*quat[1] +
                                quat[2]*quat[2] + quat[3]*quat[3]);
            if (qnorm > 1e-8f)
                for (int k = 0; k < 4; k++) quat[k] /= qnorm;

            if (it % 50 == 0 || it == iters - 1)
                fprintf(stderr, "    iter %d/%d loss=%.6f\n", it, iters, loss);

            if (fabsf(loss - prev_loss) < opts.tolerance) {
                converge_count++;
                if (converge_count >= opts.max_tolerance_iters) break;
            } else { converge_count = 0; }
            prev_loss = loss;
        }

        wgpu_release_buffer(d_aff); wgpu_release_buffer(d_grid);
        wgpu_release_buffer(d_moved); wgpu_release_buffer(d_grad_moved);
        wgpu_release_buffer(d_grad_grid);
        wgpu_cc_workspace_cleanup(&cc_workspace);
        if (scale > 1) { wgpu_release_buffer(d_fdown); wgpu_release_buffer(d_mdown); }
        if (wgpu_had_fatal_error())
            return linear_webgpu_abort("rigid_register_webgpu",
                                       "GPU iteration failed");
    }

    /* Extract final rigid matrix */
    float R[3][3], RM[3][3];
    quat_to_rotmat(quat, R);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            RM[i][j] = 0;
            for (int k = 0; k < 3; k++) RM[i][j] += R[i][k] * moment[k][j];
        }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) result->rigid_mat[i][j] = RM[i][j];
        result->rigid_mat[i][3] = transl[i] + center[i];
        for (int j = 0; j < 3; j++) result->rigid_mat[i][3] -= RM[i][j] * center[j];
    }

    /* Evaluate NCC at full resolution */
    {
        WGPUBuffer d_aff2 = wgpu_create_buffer(12*4, usage, "a2");
        WGPUBuffer d_grid2 = wgpu_create_buffer((size_t)fD*fH*fW*3*4, usage, "g2");
        WGPUBuffer d_moved2 = wgpu_create_buffer((size_t)fD*fH*fW*4, usage, "m2");
        if (wgpu_had_fatal_error())
            return linear_webgpu_abort("rigid_register_webgpu",
                                       "evaluation allocation failed");

        float phys44[4][4] = {{0}};
        for (int i = 0; i < 3; i++) for (int j = 0; j < 4; j++) phys44[i][j] = result->rigid_mat[i][j];
        phys44[3][3] = 1.0f;
        mat44d pd, tm, cb;
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) pd.m[i][j] = phys44[i][j];
        mat44d_mul(&tm, &pd, fixed_t2p);
        mat44d_mul(&cb, moving_p2t, &tm);
        float ha[12]; for (int i=0;i<3;i++) for (int j=0;j<4;j++) ha[i*4+j]=(float)cb.m[i][j];
        wgpu_write_buffer(d_aff2, 0, ha, 12*4);
        wgpu_affine_grid_3d(d_aff2, d_grid2, 1, fD, fH, fW);
        wgpu_grid_sample_3d_fwd(d_moving, d_grid2, d_moved2, 1,1, mD,mH,mW, fD,fH,fW);
        wgpu_cc_loss_3d_raw(d_moved2, d_fixed, NULL, fD, fH, fW, 9,
                            &result->ncc_loss, NULL);
        wgpu_release_buffer(d_aff2); wgpu_release_buffer(d_grid2); wgpu_release_buffer(d_moved2);
    }

    wgpu_release_buffer(d_fixed); wgpu_release_buffer(d_moving);
    if (wgpu_had_fatal_error())
        return linear_webgpu_abort("rigid_register_webgpu",
                                   "GPU operation failed; result is not trustworthy");
    return 0;
}

int rigid_register_webgpu(const image_t *fixed, const image_t *moving,
                           const moments_result_t *moments_init,
                           rigid_opts_t opts, rigid_result_t *result)
{
    if (image_check_planes(fixed, moving, 1, "rigid_register_webgpu") != 0) {
        memset(result, 0, sizeof(rigid_result_t));
        return -1;
    }
    if (option_unsupported(opts.fixed_mask || opts.moving_mask, "a mask", "rigid_register_webgpu") != 0) return -1;
    if (image_is_plane(fixed))
        return plane_rigid_register(rigid_optimize_webgpu, fixed, moving, moments_init, opts, result);
    return rigid_optimize_webgpu(fixed, moving, moments_init, opts, result);
}

/* ------------------------------------------------------------------ */
/* GPU affine registration (WebGPU)                                    */
/* ------------------------------------------------------------------ */

int affine_register_webgpu(const image_t *fixed, const image_t *moving,
                            const float init_rigid_34[3][4],
                            affine_opts_t opts, affine_result_t *result)
{
    wgpu_clear_fatal_error();
    memset(result, 0, sizeof(affine_result_t));
    if (image_check_planes(fixed, moving, 1, "affine_register_webgpu") != 0) return -1;
    if (option_unsupported(opts.fixed_mask || opts.moving_mask, "a mask", "affine_register_webgpu") != 0) return -1;

    int fD=fixed->data.shape[2], fH=fixed->data.shape[3], fW=fixed->data.shape[4];
    int mD=moving->data.shape[2], mH=moving->data.shape[3], mW=moving->data.shape[4];

    WGPUBufferUsage usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
    WGPUBuffer d_fixed = wgpu_create_buffer((size_t)fD*fH*fW*4, usage, "fixed");
    WGPUBuffer d_moving = wgpu_create_buffer((size_t)mD*mH*mW*4, usage, "moving");
    wgpu_write_buffer(d_fixed, 0, fixed->data.data, (size_t)fD*fH*fW*4);
    wgpu_write_buffer(d_moving, 0, moving->data.data, (size_t)mD*mH*mW*4);
    if (wgpu_had_fatal_error())
        return linear_webgpu_abort("affine_register_webgpu",
                                   "image allocation failed");

    float A[3][4];
    float center[3];
    for (int i = 0; i < 3; i++)
        center[i] = (float)fixed->meta.torch2phy.m[i][3];

    if (init_rigid_34) memcpy(A, init_rigid_34, 12*sizeof(float));
    else { memset(A, 0, sizeof(A)); A[0][0]=A[1][1]=A[2][2]=1; }

    for (int i = 0; i < 3; i++) {
        A[i][3] = A[i][3] - center[i];
        for (int j = 0; j < 3; j++) A[i][3] += A[i][j] * center[j];
    }

    float adam_m[12]={0}, adam_v[12]={0};
    int adam_step = 0;
    float lr=opts.lr, beta1=0.9f, beta2=0.999f, eps=1e-8f;

    const mat44d *fixed_t2p = &fixed->meta.torch2phy;
    const mat44d *moving_p2t = &moving->meta.phy2torch;

    for (int si = 0; si < opts.n_scales; si++) {
        int scale = opts.scales[si], iters = opts.iterations[si];
        int dD=(scale>1)?fD/scale:fD, dH=(scale>1)?fH/scale:fH, dW=(scale>1)?fW/scale:fW;
        if(dD<8)dD=(fD==1)?1:8;if(dH<8)dH=8;if(dW<8)dW=8;if(scale==1){dD=fD;dH=fH;dW=fW;}
        int mdD, mdH, mdW;
        moving_pyramid_size(scale, fixed->meta.spacing, moving->meta.spacing,
                            mD, mH, mW, &mdD, &mdH, &mdW);
        if(scale==1){mdD=mD;mdH=mH;mdW=mW;}

        long spatial=(long)dD*dH*dW, n3=spatial*3;

        WGPUBuffer d_fdown, d_mdown;
        if (scale > 1) {
            d_fdown = wgpu_downsample_image(d_fixed, fD, fH, fW, dD, dH, dW, opts.downsample_mode);
            d_mdown = wgpu_downsample_image(d_moving, mD, mH, mW, mdD, mdH, mdW, opts.downsample_mode);
            /* Affine: NO extra blur on moving (unlike rigid) */
        } else { d_fdown=d_fixed; d_mdown=d_moving; mdD=mD;mdH=mH;mdW=mW; }
        if (!d_fdown || !d_mdown || wgpu_had_fatal_error())
            return linear_webgpu_abort("affine_register_webgpu",
                                       "pyramid allocation failed");

        WGPUBuffer d_aff = wgpu_create_buffer(12*4, usage, "aff");
        WGPUBuffer d_grid = wgpu_create_buffer(n3*4, usage, "grid");
        WGPUBuffer d_moved = wgpu_create_buffer(spatial*4, usage, "moved");
        WGPUBuffer d_grad_moved = wgpu_create_buffer(spatial*4, usage, "gmov");
        WGPUBuffer d_grad_grid = wgpu_create_buffer(n3*4, usage, "ggrid");
        wgpu_cc_workspace_t cc_workspace = {0};
        if (opts.loss_type == LOSS_CC &&
            wgpu_cc_workspace_init(&cc_workspace, (int)spatial, 1) != 0)
            return linear_webgpu_abort("affine_register_webgpu",
                                       "CC workspace allocation failed");
        if (wgpu_had_fatal_error())
            return linear_webgpu_abort("affine_register_webgpu",
                                       "per-scale workspace allocation failed");

        adam_step=0; memset(adam_m,0,sizeof(adam_m)); memset(adam_v,0,sizeof(adam_v));

        fprintf(stderr, "  Affine GPU scale %d: [%d,%d,%d] x %d iters\n", scale,dD,dH,dW,iters);
        float prev_loss=1e30f; int converge_count=0;

        for (int it = 0; it < iters; it++) {
            float phys44[4][4] = {{0}};
            for (int i=0;i<3;i++) {
                for (int j=0;j<3;j++) phys44[i][j] = A[i][j];
                phys44[i][3] = A[i][3] + center[i];
                for (int j=0;j<3;j++) phys44[i][3] -= A[i][j]*center[j];
            }
            phys44[3][3] = 1;

            mat44d pd,tm,cb;
            for(int i=0;i<4;i++) for(int j=0;j<4;j++) pd.m[i][j]=phys44[i][j];
            mat44d_mul(&tm, &pd, fixed_t2p);
            mat44d_mul(&cb, moving_p2t, &tm);
            float ha[12]; for(int i=0;i<3;i++) for(int j=0;j<4;j++) ha[i*4+j]=(float)cb.m[i][j];

            wgpu_write_buffer(d_aff, 0, ha, 12*4);
            wgpu_begin_batch();
            wgpu_affine_grid_3d(d_aff, d_grid, 1, dD, dH, dW);
            wgpu_grid_sample_3d_fwd(d_mdown, d_grid, d_moved, 1,1,mdD,mdH,mdW,dD,dH,dW);

            float loss;
            if (opts.loss_type == LOSS_MI) {
                int nbins = opts.mi_num_bins > 0 ? opts.mi_num_bins : 32;
                wgpu_mi_loss_3d_raw(d_moved, d_fdown, d_grad_moved,
                                    dD,dH,dW,nbins,&loss);
            } else {
                wgpu_cc_loss_3d_raw(d_moved, d_fdown, d_grad_moved,
                                    dD,dH,dW,opts.cc_kernel_size,&loss,
                                    &cc_workspace);
            }
            if (wgpu_had_fatal_error()) break;

            wgpu_grid_sample_3d_bwd(d_grad_moved, d_mdown, d_grid,
                                     d_grad_grid, 1,1,mdD,mdH,mdW,dD,dH,dW);

            float dL_dA_comb[12];
            wgpu_affine_grid_backward(d_grad_grid, dD, dH, dW,
                                      dL_dA_comb);
            if (wgpu_had_fatal_error()) break;

            mat44d dL44={{{0}}};
            for(int i=0;i<3;i++) for(int j=0;j<4;j++) dL44.m[i][j]=dL_dA_comb[i*4+j];
            mat44d p2tT,t2pT,t1,dLp;
            for(int i=0;i<4;i++) for(int j=0;j<4;j++){p2tT.m[i][j]=moving_p2t->m[j][i]; t2pT.m[i][j]=fixed_t2p->m[j][i];}
            mat44d_mul(&t1,&p2tT,&dL44); mat44d_mul(&dLp,&t1,&t2pT);

            float dL_dA_param[12];
            for(int i=0;i<3;i++){
                for(int j=0;j<3;j++)
                    dL_dA_param[i*4+j] = (float)dLp.m[i][j] - (float)dLp.m[i][3]*center[j];
                dL_dA_param[i*4+3] = (float)dLp.m[i][3];
            }

            adam_step++;
            float bc1=1-powf(beta1,(float)adam_step), bc2=1-powf(beta2,(float)adam_step);
            float ss=lr/bc1;
            float *params = &A[0][0];
            for(int k=0;k<12;k++){
                adam_m[k]=beta1*adam_m[k]+(1-beta1)*dL_dA_param[k];
                adam_v[k]=beta2*adam_v[k]+(1-beta2)*dL_dA_param[k]*dL_dA_param[k];
                params[k] -= ss * adam_m[k] / (sqrtf(adam_v[k]/bc2)+eps);
            }

            if(it%50==0||it==iters-1) fprintf(stderr,"    iter %d/%d loss=%.6f\n",it,iters,loss);
            if(fabsf(loss-prev_loss)<opts.tolerance){converge_count++;if(converge_count>=opts.max_tolerance_iters)break;}
            else converge_count=0;
            prev_loss=loss;
        }

        wgpu_release_buffer(d_aff);wgpu_release_buffer(d_grid);
        wgpu_release_buffer(d_moved);wgpu_release_buffer(d_grad_moved);wgpu_release_buffer(d_grad_grid);
        wgpu_cc_workspace_cleanup(&cc_workspace);
        if(scale>1){wgpu_release_buffer(d_fdown);wgpu_release_buffer(d_mdown);}
        if (wgpu_had_fatal_error())
            return linear_webgpu_abort("affine_register_webgpu",
                                       "GPU iteration failed");
    }

    /* Extract physical affine */
    for(int i=0;i<3;i++){
        for(int j=0;j<3;j++) result->affine_mat[i][j]=A[i][j];
        result->affine_mat[i][3]=A[i][3]+center[i];
        for(int j=0;j<3;j++) result->affine_mat[i][3]-=A[i][j]*center[j];
    }
    image_plane_align_affine(fixed, moving, result->affine_mat);

    /* Evaluate NCC at full res */
    {
        WGPUBuffer d_a = wgpu_create_buffer(12*4, usage, "a2");
        WGPUBuffer d_g = wgpu_create_buffer((size_t)fD*fH*fW*3*4, usage, "g2");
        WGPUBuffer d_m2 = wgpu_create_buffer((size_t)fD*fH*fW*4, usage, "m2");
        if (wgpu_had_fatal_error())
            return linear_webgpu_abort("affine_register_webgpu",
                                       "evaluation allocation failed");
        float p44[4][4]={{0}};
        for(int i=0;i<3;i++) for(int j=0;j<4;j++) p44[i][j]=result->affine_mat[i][j];
        p44[3][3]=1;
        mat44d pd,tm,cb;
        for(int i=0;i<4;i++) for(int j=0;j<4;j++) pd.m[i][j]=p44[i][j];
        mat44d_mul(&tm,&pd,fixed_t2p); mat44d_mul(&cb,moving_p2t,&tm);
        float ha[12]; for(int i=0;i<3;i++) for(int j=0;j<4;j++) ha[i*4+j]=(float)cb.m[i][j];
        wgpu_write_buffer(d_a, 0, ha, 12*4);
        wgpu_affine_grid_3d(d_a,d_g,1,fD,fH,fW);
        wgpu_grid_sample_3d_fwd(d_moving,d_g,d_m2,1,1,mD,mH,mW,fD,fH,fW);
        wgpu_cc_loss_3d_raw(d_m2,d_fixed,NULL,fD,fH,fW,9,
                            &result->ncc_loss,NULL);
        wgpu_release_buffer(d_a);wgpu_release_buffer(d_g);wgpu_release_buffer(d_m2);
    }

    wgpu_release_buffer(d_fixed); wgpu_release_buffer(d_moving);
    if (wgpu_had_fatal_error())
        return linear_webgpu_abort("affine_register_webgpu",
                                   "GPU operation failed; result is not trustworthy");
    return 0;
}
