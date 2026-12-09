from test_jacobian_u import test_jacobian_u
from test_jacobian_w import test_jacobian_w
from test_jacobian_p import test_jacobian_p
from test_jacobian_h import test_jacobian_h
from constants import make_constants
from mesh_maker import Mesh
from quadrature import quadrature
import numpy as np

params = make_constants(length=0.1, height=0.05, n_spines=19, layers=2, delta_t=0.4, n_steps=3000)
mesh = Mesh(params)
quad = quadrature()

def run_tests():
    # old surface
    n = mesh.num_global_nodes
    x_spines = mesh.coords[mesh.surface_nodes, 0]
    coords_old = mesh.coords.copy()

    # current surface
    z_surface = 0.02 * np.sin(2 * np.pi * x_spines)
    mesh.coordinates_matrix(z_surface)
    u = np.ones(n) + 0.5 * np.random.random(n)
    w = np.ones(n) + 0.5 * np.random.random(n)
    u_old = np.ones(n) + 0.5 * np.random.random(n)
    w_old = np.ones(n) + 0.5 * np.random.random(n)
    p = np.ones(mesh.num_p_nodes) + 0.5 * np.random.random(mesh.num_p_nodes)

    print('Tests for u')
    test_jacobian_u(mesh, quad, params, u, w, p, u_old, w_old, coords_old, params['delta_t'])
    print('--------')
    print('Tests for w')
    test_jacobian_w(mesh, quad, params, u, w, p, u_old, w_old, coords_old, params['delta_t'])
    print('--------')
    print('Tests for p')
    test_jacobian_p(mesh, quad, params, u, w, p, u_old, w_old, coords_old, params['delta_t'])
    print('--------')
    print('Tests for h')
    test_jacobian_h(mesh, quad, params, z_surface, u, w, p, u_old, w_old, coords_old, params['delta_t'])
    print('--------')

if __name__ == '__main__':
    run_tests()