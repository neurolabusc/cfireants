/*
 * plane.c - Registration of two single planes (nz = 1)
 *
 * Added to cfireants, 2026-12.
 *
 * A plane is a volume with D = 1. It keeps its orientation in space, but only
 * its two in-plane axes take part in a registration. This file holds what the
 * header and a 3x4 affine cannot say on their own: which way the planes face,
 * which pairs make sense, and the part of an affine that a plane leaves open.
 */

#include "cfireants/registration.h"
#include <stdio.h>
#include <string.h>
#include <math.h>

double image_plane_normals(const image_t *fixed, const image_t *moving,
                           double nf[3], double nm[3]) {
    double lf = 0, lm = 0, dot = 0;
    for (int i = 0; i < 3; i++) {
        nf[i] = fixed->meta.px2phy.m[i][2];
        nm[i] = moving->meta.px2phy.m[i][2];
        lf += nf[i] * nf[i]; lm += nm[i] * nm[i];
    }
    lf = sqrt(lf); lm = sqrt(lm);
    for (int i = 0; i < 3; i++) { nf[i] /= lf; nm[i] /= lm; dot += nf[i] * nm[i]; }
    /* Which side a plane faces depends on its storage order, not on the tissue */
    if (dot < 0) { dot = -dot; for (int i = 0; i < 3; i++) nm[i] = -nm[i]; }
    return dot;
}

int image_check_planes(const image_t *fixed, const image_t *moving,
                       int backend_has_planes, const char *who) {
    int f = image_is_plane(fixed), m = image_is_plane(moving);
    if (!f && !m) return 0;
    if (f != m) {
        fprintf(stderr, "%s: the %s image is a single plane and the other one is a volume; "
                "both have to be single planes or both volumes\n", who, f ? "fixed" : "moving");
        return -1;
    }
    if (!backend_has_planes) {
        fprintf(stderr, "%s: single planes are not supported by this backend; "
                "use --backend cpu or webgpu\n", who);
        return -1;
    }
    return 0;
}

void image_plane_align_affine(const image_t *fixed, const image_t *moving,
                              float A[3][4]) {
    if (!image_is_plane(fixed) || !image_is_plane(moving)) return;
    double nf[3], nm[3], An[3], L[3][3], c[3], q[3];
    image_plane_normals(fixed, moving, nf, nm);

    double side = 0, off = 0;
    for (int i = 0; i < 3; i++) {
        An[i] = A[i][0] * nf[0] + A[i][1] * nf[1] + A[i][2] * nf[2];
        side += An[i] * nm[i];
        c[i] = fixed->meta.torch2phy.m[i][3];
    }
    if (side < 0) for (int i = 0; i < 3; i++) nm[i] = -nm[i];

    /* Linear part: drop what leaves either plane, then map normal to normal */
    for (int j = 0; j < 3; j++) {
        double col[3], out = 0;
        for (int i = 0; i < 3; i++) { col[i] = A[i][j] - An[i] * nf[j]; out += col[i] * nm[i]; }
        for (int i = 0; i < 3; i++) L[i][j] = col[i] - out * nm[i] + nm[i] * nf[j];
    }
    /* Translation: the fixed center moves along the normal onto the moving plane */
    for (int i = 0; i < 3; i++) {
        q[i] = A[i][3];
        for (int j = 0; j < 3; j++) q[i] += A[i][j] * c[j];
        off += (q[i] - moving->meta.torch2phy.m[i][3]) * nm[i];
    }
    for (int i = 0; i < 3; i++) {
        double t = q[i] - off * nm[i];
        for (int j = 0; j < 3; j++) t -= L[i][j] * c[j];
        A[i][3] = (float)t;
        for (int j = 0; j < 3; j++) A[i][j] = (float)L[i][j];
    }
}

/* ------------------------------------------------------------------ */
/* Rigid registration in the frame of the planes                       */
/* ------------------------------------------------------------------ */

/* Frame of a plane: orthonormal in-plane axes, the normal `n`, the origin */
static void plane_frame(const image_t *img, const double n[3], mat44d *M) {
    const double (*p)[4] = img->meta.px2phy.m;
    double l0 = 0, l1 = 0, along = 0, e1[3];
    mat44d_identity(M);
    for (int i = 0; i < 3; i++) l0 += p[i][0] * p[i][0];
    l0 = sqrt(l0);
    for (int i = 0; i < 3; i++) along += p[i][1] * p[i][0] / l0;
    for (int i = 0; i < 3; i++) {
        e1[i] = p[i][1] - along * p[i][0] / l0;
        l1 += e1[i] * e1[i];
    }
    l1 = sqrt(l1);
    for (int i = 0; i < 3; i++) {
        M->m[i][0] = p[i][0] / l0;
        M->m[i][1] = e1[i] / l1;
        M->m[i][2] = n[i];
        M->m[i][3] = p[i][3];
    }
}

/* The same picture with its coordinates in the frame M. Shares the data. */
static image_t image_in_frame(const image_t *img, const mat44d *M) {
    image_t out = *img;
    mat44d inv;
    out.data.owns_data = 0;
    mat44d_inverse(&inv, M);
    mat44d_mul(&out.meta.px2phy, &inv, &img->meta.px2phy);
    /* Exact zeros: nothing in this frame leaves the plane */
    for (int i = 0; i < 3; i++) out.meta.px2phy.m[2][i] = out.meta.px2phy.m[i][2] = 0;
    out.meta.px2phy.m[2][2] = 1;
    for (int i = 0; i < 3; i++) out.meta.px2phy.m[i][3] = 0;
    mat44d_mul(&out.meta.torch2phy, &out.meta.px2phy, &img->meta.torch2px);
    mat44d_inverse(&out.meta.phy2torch, &out.meta.torch2phy);
    return out;
}

int plane_rigid_register(rigid_register_fn optimize,
                         const image_t *fixed, const image_t *moving,
                         const moments_result_t *moments_init,
                         rigid_opts_t opts, rigid_result_t *result) {
    double nf[3], nm[3];
    mat44d Mf, Mm, Mf_inv, Mm_inv, A, L;
    memset(result, 0, sizeof(*result));
    image_plane_normals(fixed, moving, nf, nm);
    plane_frame(fixed, nf, &Mf);
    plane_frame(moving, nm, &Mm);
    mat44d_inverse(&Mf_inv, &Mf);
    mat44d_inverse(&Mm_inv, &Mm);

    /* Start: the moments result (or identity) as an in-plane turn and shift */
    mat44d_identity(&A);
    if (moments_init)
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) A.m[i][j] = moments_init->Rf[i][j];
            A.m[i][3] = moments_init->tf[i];
        }
    mat44d_mul(&L, &Mm_inv, &A);
    mat44d_mul(&L, &L, &Mf);
    double det = L.m[0][0] * L.m[1][1] - L.m[0][1] * L.m[1][0];
    double s = det < 0 ? -1.0 : 1.0;   /* -1: the two are stored mirrored */
    double angle = atan2(L.m[1][0] - s * L.m[0][1], L.m[0][0] + s * L.m[1][1]);
    moments_result_t start;
    memset(&start, 0, sizeof(start));
    start.Rf[0][0] = (float)cos(angle); start.Rf[0][1] = (float)(-s * sin(angle));
    start.Rf[1][0] = (float)sin(angle); start.Rf[1][1] = (float)(s * cos(angle));
    start.Rf[2][2] = 1.0f;
    start.tf[0] = (float)L.m[0][3];
    start.tf[1] = (float)L.m[1][3];

    image_t f = image_in_frame(fixed, &Mf), m = image_in_frame(moving, &Mm);
    int rc = optimize(&f, &m, &start, opts, result);
    if (rc != 0) return rc;

    mat44d_identity(&L);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++) L.m[i][j] = result->rigid_mat[i][j];
    mat44d_mul(&A, &Mm, &L);
    mat44d_mul(&A, &A, &Mf_inv);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++) result->rigid_mat[i][j] = (float)A.m[i][j];
    return 0;
}
