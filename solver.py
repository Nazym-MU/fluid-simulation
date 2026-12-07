import numpy as np
import os
from residual import residual
from jacobian import jacobian

def loop(params, mesh, quad, tol_R=1e-9, tol_err_base=1e-4, max_attemps=20):
    '''
    - delta_t: the time step; default set to 0.01

    convergence criteria:
    - n_steps: the number of total time steps; default set to 100 steps
    - tol_R: tolerance of the residual
    - tol_err_base: tolerance of the error
    - max_attempts: the number of attemps per time step
    '''
    n = mesh.num_global_nodes
    delta_t = params['delta_t']
    n_steps = params['n_steps']
    lenU = len(mesh.u_unknown)
    lenW = len(mesh.w_unknown)
    lenP = len(mesh.p_unknown)
    # time
    time = 0.0

    # initial guess vectors - still surface, velocity = 0
    u, u_old, w, w_old = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    p = np.zeros(mesh.num_p_nodes)
    coords_old = mesh.coords.copy()
    z_surface = mesh.coords[mesh.surface_nodes, 1].copy()
    norm_err = float('inf')
    tol_err = tol_err_base
    x = np.concatenate([u[mesh.u_unknown],
                        w[mesh.w_unknown],
                        p[mesh.p_unknown],
                        mesh.coords[mesh.surface_unknown, 1] + params['H']])

    os.makedirs('frames', exist_ok=True)

    print('Start the loop')
    for step in range(n_steps):
        print(f'step = {step}')
        # finding the residual
        R = residual(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t)
        norm_R = np.linalg.norm(R, ord=np.inf)
        norm_err = float('inf')
        attempt = 0

        while (norm_R > tol_R or norm_err > tol_err) and attempt < max_attemps:
            attempt += 1
            JR = jacobian(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t)
            correction = np.linalg.solve(JR, -R)
            # updated vector of unknowns
            x += correction
            u[mesh.u_unknown] = x[:lenU]
            w[mesh.w_unknown] = x[lenU:lenU + lenW]
            p[mesh.p_unknown] = x[lenU + lenW:lenU + lenW + lenP]
            z_surface[1:-1] = x[lenU + lenW + lenP:] - params['H'] # turn the depths into surface elevation by subtracting H
            # relocate mesh
            prev = mesh.coords[:, 1]
            mesh.coordinates_matrix(z_surface)
            # updated residual
            R = residual(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t)

            # calculate error again
            norm_err1 = np.linalg.norm(correction[x == 0], ord=np.inf) if any(correction[x == 0]) else -float('inf') # absolute error
            norm_err2 = np.linalg.norm(correction[x != 0] / x[x != 0], ord=np.inf) # relative error
            norm_err = max(norm_err1, norm_err2)
            norm_R = np.linalg.norm(R, ord=np.inf) # largest error
            print(f't = {time}; attempt = {attempt}; residual = {norm_R:.2e}; error = {norm_err:.2e}')
        if norm_R > tol_R: print('Newton did not converge')
        print('--------------------')

        # update the time step and coordinates and unknown values
        time += delta_t
        if step % 10 == 0:
            mesh.plot(labels=False, title=f't = {time:.2f}', step=step, filename=f'frames/step_{step:06d}.png')
        u_old, w_old, coords_old = u.copy(), w.copy(), mesh.coords.copy()

    return u, w, p, z_surface