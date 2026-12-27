/*
 * transform.c - Write the transform behind a registered image
 *
 * Added to cfireants, 2026-12.
 *
 * The optimizers work in normalized coordinates and add the warp after the
 * affine. The files use the ITK/ANTs convention instead, in physical space
 * (LPS, mm), so that other tools can apply them:
 *
 *   moving point = A * (x + u(x)),   x = fixed point
 *
 * Both files map fixed points to moving points, which is the direction needed
 * to resample the moving image onto the fixed grid.
 */

#include "cfireants/registration.h"
#include "cfireants/utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int syn_total_disp(const syn_result_t *r, int D, int H, int W, tensor_t *total) {
    tensor_init(total);
    if (!r->fwd_disp.data || !r->rev_disp.data) return -1;
    tensor_t fwd, rev;
    int shape[5] = {1, D, H, W, 3};
    if (tensor_alloc(total, 5, shape, DTYPE_FLOAT32, DEVICE_CPU) != 0) return -1;
    cpu_resize_disp(&r->fwd_disp, &fwd, D, H, W);
    cpu_resize_disp(&r->rev_disp, &rev, D, H, W);
    float *t = tensor_data_f32(total);
    cpu_warp_inverse(tensor_data_f32(&rev), t, D, H, W, 550);
    cpu_compose_disp(tensor_data_f32(&fwd), t, D, H, W);
    tensor_free(&fwd); tensor_free(&rev);
    return 0;
}

int transform_disp_to_mm(const image_t *fixed, const image_t *moving,
                         const float affine_44[4][4], const tensor_t *disp,
                         tensor_t *mm) {
    int D = fixed->data.shape[2], H = fixed->data.shape[3], W = fixed->data.shape[4];
    tensor_init(mm);
    if (!disp->data) return -1;

    /* u = A^-1 * (normalized moving -> mm) * disp, linear parts only */
    mat44d A, Ainv, M;
    mat44d_identity(&A);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) A.m[i][j] = affine_44[i][j];
    if (mat44d_inverse(&Ainv, &A) != 0) {
        fprintf(stderr, "The affine cannot be inverted; no displacement field\n");
        return -1;
    }
    mat44d_mul(&M, &Ainv, &moving->meta.torch2phy);

    if (cpu_resize_disp(disp, mm, D, H, W) != 0) return -1;
    float *u = tensor_data_f32(mm);
    size_t n = (size_t)D * H * W;
    for (size_t s = 0; s < n; s++, u += 3) {
        double x = u[0], y = u[1], z = u[2];
        for (int i = 0; i < 3; i++)
            u[i] = (float)(M.m[i][0] * x + M.m[i][1] * y + M.m[i][2] * z);
    }
    return 0;
}

int transform_save_affine(const char *path, const float affine_44[4][4]) {
    FILE *f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "Cannot write the affine: %s\n", path);
        return -1;
    }
    int bad = 0;
    for (int i = 0; i < 4; i++)      /* 9 digits give the same float back */
        bad |= fprintf(f, "%.9g %.9g %.9g %.9g\n", affine_44[i][0], affine_44[i][1],
                       affine_44[i][2], affine_44[i][3]) < 0;
    bad |= fclose(f) != 0;
    if (bad) fprintf(stderr, "Cannot write the affine: %s\n", path);
    return bad ? -1 : 0;
}

int transform_save_warp(const char *path, const char *ref_path, const tensor_t *mm) {
    int D = mm->shape[1], H = mm->shape[2], W = mm->shape[3];
    size_t n = (size_t)D * H * W;
    nifti_image *nim = nifti_image_read(ref_path, 0);
    if (!nim) {
        fprintf(stderr, "Cannot read the header of %s\n", ref_path);
        return -1;
    }
    float *planar = (float *)malloc(n * 3 * sizeof(float));
    if ((size_t)nim->nvox != n || !planar) {
        fprintf(stderr, "Cannot write the displacement field: %s\n",
                planar ? "the fixed image has another size" : "out of memory");
        free(planar); nifti_image_free(nim);
        return -1;
    }
    const float *u = tensor_data_f32(mm);
    for (size_t s = 0; s < n; s++)   /* NIfTI keeps the vector axis last */
        for (int c = 0; c < 3; c++) planar[c * n + s] = u[s * 3 + c];

    nim->ndim = nim->dim[0] = 5;
    nim->nz = nim->dim[3] = D;
    nim->nt = nim->dim[4] = 1;
    nim->nu = nim->dim[5] = 3;
    nim->nv = nim->dim[6] = nim->nw = nim->dim[7] = 1;
    if (nim->dz == 0) nim->dz = nim->pixdim[3] = 1;
    nim->dt = nim->pixdim[4] = nim->du = nim->pixdim[5] = 1;
    nim->nvox = n * 3;
    /* VECTOR, not DISPVECT: ITK takes DISPVECT as RAS and flips x and y */
    nim->intent_code = NIFTI_INTENT_VECTOR;
    nim->intent_p1 = nim->intent_p2 = nim->intent_p3 = 0;
    nim->intent_name[0] = 0;
    nim->datatype = DT_FLOAT32;
    nim->nbyper = 4;
    nim->scl_slope = nim->scl_inter = nim->cal_min = nim->cal_max = 0;
    nim->data = planar;
    free(nim->fname); nim->fname = strdup(path);
    free(nim->iname); nim->iname = strdup(path);
    if (nim->nifti_type == 0) nim->nifti_type = 1;
    int bad = nifti_image_write(nim) != 0;
    if (bad) fprintf(stderr, "Cannot write the displacement field: %s\n", path);
    nim->data = NULL;
    nifti_image_free(nim);
    free(planar);
    return bad ? -1 : 0;
}
