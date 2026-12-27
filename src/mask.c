/*
 * mask.c - Registration with missing tissue
 *
 * Added to cfireants, 2026-12. See mask.h.
 */

#include "cfireants/mask.h"
#include "cfireants/interpolator.h"
#include "cfireants/threading.h"
#include "cfireants/utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Box filter with a running sum. losses.c has its own one; it stays private there,
 * because one more caller changes how the compiler rounds the plain losses. */
typedef struct { float *data; int n, ks; size_t stride; } box_context_t;

static void box_range(size_t begin, size_t end, void *opaque) {
    box_context_t *c = (box_context_t *)opaque;
    int n = c->n, r = c->ks / 2;
    float line[n];
    for (size_t l = begin; l < end; l++) {
        float *q = c->data + l / c->stride * c->stride * n + l % c->stride;
        double sum = 0;
        for (int i = 0; i < n; i++) line[i] = q[i * c->stride];
        for (int i = 0; i < r && i < n; i++) sum += line[i];
        for (int i = 0; i < n; i++) {
            if (i + r < n) sum += line[i + r];
            if (i - r - 1 >= 0) sum -= line[i - r - 1];
            q[i * c->stride] = (float)(sum / c->ks);
        }
    }
}

static void box_filter(float *data, int D, int H, int W, int ks) {
    box_context_t c[3] = {{data, W, ks, 1},
                          {data, H, ks, (size_t)W},
                          {data, D, ks, (size_t)H * W}};
    for (int a = 0; a < 3; a++)
        if (c[a].n > 1)          /* a single plane has no neighbors along D */
            cfireants_parallel_for((size_t)D * H * W / c[a].n, 64, box_range, &c[a]);
}

/* Part of the box window that lies inside the image, along one axis */
static float *window_inside(int n, int ks) {
    float *f = (float *)malloc(n * sizeof(float));
    for (int i = 0; f && i < n; i++) {
        int in = 0;
        for (int k = i - ks / 2; k <= i + ks / 2; k++) in += k >= 0 && k < n;
        f[i] = n > 1 ? (float)in / ks : 1.0f;
    }
    return f;
}

int cpu_cc_loss_masked_3d(const tensor_t *pred, const tensor_t *target, const float *w,
                          int kernel_size, float *loss_out, tensor_t *grad_pred) {
    int D = pred->shape[2], H = pred->shape[3], W = pred->shape[4], ks = kernel_size;
    size_t n = (size_t)D * H * W;
    const float *P = tensor_data_f32(pred), *T = tensor_data_f32(target);
    const float nr = 1e-5f, dr = 1e-5f;
    float *buf = (float *)malloc(n * 9 * sizeof(float));
    float *id = window_inside(D, ks), *ih = window_inside(H, ks), *iw = window_inside(W, ks);
    int shape[5] = {1, 1, D, H, W};
    if (!buf || !id || !ih || !iw ||
        (grad_pred && tensor_alloc(grad_pred, 5, shape, DTYPE_FLOAT32, DEVICE_CPU) != 0)) {
        free(buf); free(id); free(ih); free(iw);
        return -1;
    }
    float *s = buf, *p = buf + n, *t = buf + 2*n, *pp = buf + 3*n, *tt = buf + 4*n,
          *tp = buf + 5*n, *a_p = buf + 6*n, *a_pp = buf + 7*n, *a_tp = buf + 8*n;

    /* Weighted local sums; dividing by the sum of the weights gives the means */
    for (size_t i = 0; i < n; i++) {
        float x = P[i] * w[i], y = T[i] * w[i];
        s[i] = w[i]; p[i] = x; t[i] = y;
        pp[i] = x * P[i]; tt[i] = y * T[i]; tp[i] = x * T[i];
    }
    for (int k = 0; k < 6; k++)
        box_filter(buf + k*n, D, H, W, ks);

    double loss = 0, total = 0;
    for (size_t i = 0; i < n; i++) {
        float inside = id[i / ((size_t)H * W)] * ih[i / W % (size_t)H] * iw[i % (size_t)W];
        a_p[i] = a_pp[i] = a_tp[i] = 0;
        if (w[i] <= 0 || s[i] < 0.3f * inside) continue;
        float k = 1.0f / s[i], ps = p[i] * k, ts = t[i] * k;
        float cross = tp[i] * k - ps * ts;
        float p_var = pp[i] * k - ps * ps, t_var = tt[i] * k - ts * ts;
        int flat = p_var < dr;               /* clamped: no gradient through p_var */
        if (p_var < dr) p_var = dr;
        if (t_var < dr) t_var = dr;
        float f = cross * cross + nr, g = p_var * t_var + dr;
        loss += (double)w[i] * f / g;
        total += w[i];
        /* d(w * ncc) / d(weighted sums); same terms as in cpu_cc_loss_3d */
        float c = w[i] * k, dvar = flat ? 0 : -f * t_var / (g * g);
        a_tp[i] = c * 2.0f * cross / g;
        a_pp[i] = c * dvar;
        a_p[i]  = -c * (2.0f * cross * ts / g + 2.0f * ps * dvar);
    }
    if (total <= 0) total = 1;
    if (loss_out) *loss_out = -(float)(loss / total);
    if (grad_pred) {
        box_filter(a_p, D, H, W, ks);
        box_filter(a_pp, D, H, W, ks);
        box_filter(a_tp, D, H, W, ks);
        float *g = tensor_data_f32(grad_pred), q = (float)(-1.0 / total);
        for (size_t i = 0; i < n; i++)
            g[i] = q * w[i] * (a_p[i] + 2.0f * P[i] * a_pp[i] + T[i] * a_tp[i]);
    }
    free(buf); free(id); free(ih); free(iw);
    return 0;
}

static int same_size(const image_t *a, const image_t *b) {
    return a->data.ndim == 5 && b->data.ndim == 5 && a->data.numel == b->data.numel &&
           memcmp(a->data.shape + 2, b->data.shape + 2, 3 * sizeof(int)) == 0;
}

int mask_load(image_t *mask, const char *path, const image_t *of, const char *option) {
    if (image_load(mask, path, DEVICE_CPU) != 0) {
        fprintf(stderr, "%s: cannot load %s\n", option, path);
        return -1;
    }
    if (!same_size(mask, of)) {
        const int *m = mask->data.shape + 2, *i = of->data.shape + 2;
        fprintf(stderr, "%s: the mask has %d x %d x %d voxels and its image %d x %d x %d\n",
                option, m[2], m[1], m[0], i[2], i[1], i[0]);
        return -1;
    }
    size_t valid = 0;
    float *d = tensor_data_f32(&mask->data);
    for (size_t k = 0; k < mask->data.numel; k++)
        valid += (d[k] = cpu_all_finite(&d[k], 1) && d[k] > 0.5f) != 0;
    if (!valid) {
        fprintf(stderr, "%s: no voxel of the mask is above 0.5\n", option);
        return -1;
    }
    return 0;
}

int mask_apply(const image_t *img, const image_t *mask, image_t *out) {
    *out = *img;
    if (tensor_alloc(&out->data, 5, img->data.shape, DTYPE_FLOAT32, DEVICE_CPU) != 0) return -1;
    const float *s = tensor_data_f32(&img->data), *m = tensor_data_f32(&mask->data);
    float *d = tensor_data_f32(&out->data);
    for (size_t i = 0; i < out->data.numel; i++) d[i] = m[i] > 0 ? s[i] : 0;   /* not a product: s may be NaN */
    return 0;
}

int mask_check(const image_t *fixed, const image_t *moving,
               const image_t *fixed_mask, const image_t *moving_mask, const char *who) {
    if ((fixed_mask && !same_size(fixed_mask, fixed)) ||
        (moving_mask && !same_size(moving_mask, moving))) {
        fprintf(stderr, "%s: a mask has another size than its image\n", who);
        return -1;
    }
    return 0;
}

/* Resample `img` to o[3] from its valid voxels: blur(img * mask) / blur(mask).
 * A masked voxel is never read, it may be NaN.
 * The weight is the valid part of the blur window that lies inside the image. */
static int masked_resample(const image_t *img, const image_t *mask, const int o[3],
                           const float extra[3], tensor_t *out, tensor_t *weight) {
    const int *i = img->data.shape + 2;
    size_t n = img->data.numel, no = (size_t)o[0] * o[1] * o[2];
    int shape[5] = {1, 1, o[0], o[1], o[2]}, same = n == no && !memcmp(i, o, 3 * sizeof(int));
    const float *src = tensor_data_f32(&img->data);
    const float *m = mask ? tensor_data_f32(&mask->data) : NULL;
    float *in = (float *)malloc(n * sizeof(float));
    float *one = (float *)malloc(no * sizeof(float));
    tensor_init(out); tensor_init(weight);
    if (!in || !one || tensor_alloc(out, 5, shape, DTYPE_FLOAT32, DEVICE_CPU) != 0 ||
        tensor_alloc(weight, 5, shape, DTYPE_FLOAT32, DEVICE_CPU) != 0) {
        free(in); free(one); tensor_free(out);
        return -1;
    }
    float *res[3] = {tensor_data_f32(out), tensor_data_f32(weight), one};
    for (int k = 0; k < 3; k++) {
        for (size_t v = 0; v < n; v++) {
            float w = m ? m[v] : 1.0f;
            in[v] = k == 0 ? (w > 0 ? src[v] : 0) : k == 1 ? w : 1.0f;
        }
        if (!same) cpu_blur_downsample(in, res[k], i[0], i[1], i[2], o[0], o[1], o[2]);
        else {
            memcpy(res[k], in, n * sizeof(float));
            if (!extra) cpu_blur_volume(res[k], o[0], o[1], o[2], 0.5f, 0.5f, 0.5f, 2.0f);
        }
        if (extra) cpu_blur_volume(res[k], o[0], o[1], o[2], extra[0], extra[1], extra[2], 2.0f);
    }
    for (size_t v = 0; v < no; v++) {
        res[0][v] = res[1][v] > 0.05f * one[v] ? res[0][v] / res[1][v] : 0.0f;
        res[1][v] /= one[v];
        /* Full resolution: keep the image, and fill only the voxels next to it, so
         * that interpolation at the edge of a gap does not mix in what is missing */
        if (same && !extra) {
            float w = m ? m[v] : 1.0f;
            if (w > 0) res[0][v] = src[v];
            res[1][v] = w;
        }
    }
    free(in); free(one);
    return 0;
}

int mask_level_build(const image_t *fixed, const image_t *moving,
                     const image_t *fixed_mask, const image_t *moving_mask,
                     const int f[3], const int m[3], int blur_moving,
                     tensor_t *fixed_down, tensor_t *moving_down, mask_level_t *level) {
    memset(level, 0, sizeof(*level));
    if (!fixed_mask && !moving_mask) return 0;
    float blur[3];
    for (int i = 0; i < 3; i++) blur[i] = 0.5f * (float)fixed->data.shape[2 + i] / (float)f[i];
    tensor_free(fixed_down);
    tensor_free(moving_down);
    if (masked_resample(fixed, fixed_mask, f, NULL, fixed_down, &level->fixed) != 0 ||
        masked_resample(moving, moving_mask, m, blur_moving ? blur : NULL, moving_down, &level->moving) != 0) {
        fprintf(stderr, "mask: out of memory\n");
        tensor_free(fixed_down);
        mask_level_free(level);
        return -1;
    }
    level->on = 1;
    return 0;
}

void mask_level_free(mask_level_t *level) {
    tensor_free(&level->fixed);
    tensor_free(&level->moving);
    level->on = 0;
}

/* A sample made of half or less valid voxels does not count */
static inline float ramp(float w) {
    w = 2.0f * w - 1.0f;
    return w < 0 ? 0 : w > 1 ? 1 : w;
}

int mask_weights(const mask_level_t *level, const tensor_t *grid,
                 const tensor_t *fixed_grid, tensor_t *weights) {
    if (cpu_grid_sample_3d_forward(&level->moving, grid, weights, 1) != 0) return -1;
    tensor_t wf;
    tensor_view(&wf, &level->fixed);
    if (fixed_grid && cpu_grid_sample_3d_forward(&level->fixed, fixed_grid, &wf, 1) != 0) {
        tensor_free(weights);
        return -1;
    }
    float *w = tensor_data_f32(weights);
    const float *f = tensor_data_f32(&wf);
    for (size_t v = 0; v < weights->numel; v++) w[v] = ramp(w[v]) * ramp(f[v]);
    if (fixed_grid) tensor_free(&wf);
    return 0;
}

int mask_cc_loss(const mask_level_t *level, const tensor_t *moved, const tensor_t *fixed_down,
                 const tensor_t *grid, int kernel_size, float *loss, tensor_t *grad_moved) {
    tensor_t w;
    if (mask_weights(level, grid, NULL, &w) != 0) return -1;
    int rc = cpu_cc_loss_masked_3d(moved, fixed_down, tensor_data_f32(&w), kernel_size,
                                   loss, grad_moved);
    tensor_free(&w);
    return rc;
}

int mask_final_ncc(const image_t *fixed, const image_t *moving,
                   const image_t *fixed_mask, const image_t *moving_mask,
                   const tensor_t *grid, float *ncc_loss) {
    tensor_t fd, md, moved;
    mask_level_t level;
    tensor_view(&fd, &fixed->data);
    tensor_view(&md, &moving->data);
    if (mask_level_build(fixed, moving, fixed_mask, moving_mask, fixed->data.shape + 2,
                         moving->data.shape + 2, 0, &fd, &md, &level) != 0) return -1;
    int rc = cpu_grid_sample_3d_forward(&md, grid, &moved, 1);
    if (rc == 0) {
        rc = mask_cc_loss(&level, &moved, &fd, grid, 9, ncc_loss, NULL);
        tensor_free(&moved);
    }
    tensor_free(&fd); tensor_free(&md);
    mask_level_free(&level);
    return rc;
}

int mask_affine_ncc(const image_t *fixed, const image_t *moving,
                    const image_t *fixed_mask, const image_t *moving_mask,
                    const float affine[3][4], float *ncc_loss) {
    mat44d A, tmp, c;
    mat44d_identity(&A);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++) A.m[i][j] = affine[i][j];
    mat44d_mul(&tmp, &A, &fixed->meta.torch2phy);
    mat44d_mul(&c, &moving->meta.phy2torch, &tmp);
    tensor_t aff, grid;
    int shape[3] = {1, 3, 4};
    if (tensor_alloc(&aff, 3, shape, DTYPE_FLOAT32, DEVICE_CPU) != 0) return -1;
    for (int i = 0; i < 12; i++) tensor_data_f32(&aff)[i] = (float)c.m[i / 4][i % 4];
    affine_grid_3d(&aff, fixed->data.shape + 2, &grid);
    int rc = mask_final_ncc(fixed, moving, fixed_mask, moving_mask, &grid, ncc_loss);
    tensor_free(&aff); tensor_free(&grid);
    return rc;
}
