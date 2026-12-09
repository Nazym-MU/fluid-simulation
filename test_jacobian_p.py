from residual import residual
from jacobian import jacobian
import numpy as np

def test_jacobian_p(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t, pert=.000001):
    JR = jacobian(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t)

    for ii in range(len(mesh.p_unknown)):

        node = mesh.p_unknown[ii]
        aux_store = p[node]
        # forward perturbation
        p[node] = aux_store + pert
        R_forward = residual(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t)
        p[node] = aux_store

        # backward perturbation
        p[node] = aux_store - pert
        R_backward = residual(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t)
        p[node] = aux_store

        J_numerical = (R_forward - R_backward) / (2 * pert)
        print(ii, np.max(np.abs(J_numerical - JR[:, len(mesh.u_unknown) + len(mesh.w_unknown) + ii])))
