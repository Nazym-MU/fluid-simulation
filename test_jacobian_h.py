from residual import residual
from jacobian import jacobian
import numpy as np

def test_jacobian_h(mesh, quad, params, z_surface, u, w, p, u_old, w_old, coords_old, delta_t, pert=.000001):
    JR = jacobian(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t)

    for qq in range(1, mesh.n_spines - 1):

        aux_store = z_surface[qq]
        length = z_surface[qq] + params['H']
        # forward perturbation
        z_surface[qq] = length * (1 + pert) - params['H']
        mesh.coordinates_matrix(z_surface) 
        R_forward = residual(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t)
        z_surface[qq] = aux_store
        mesh.coordinates_matrix(z_surface)

        # backward perturbation
        z_surface[qq] = length * (1 - pert) - params['H']
        mesh.coordinates_matrix(z_surface) 
        R_backward = residual(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t)
        z_surface[qq] = aux_store
        mesh.coordinates_matrix(z_surface)

        J_numerical = (R_forward - R_backward) / (2 * length * pert)
        print(qq, np.max(np.abs(J_numerical - JR[:, len(mesh.u_unknown) + len(mesh.w_unknown) + len(mesh.p_unknown) + qq - 1])))
