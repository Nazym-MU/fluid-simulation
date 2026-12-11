import numpy as np

def residual(mesh, quad, params, u, w, p, u_old, w_old, coords_old, delta_t):
    '''
    Writes the residual equations

    Inputs:
    - mesh: Mesh object (coords, loc_to_glob, loc_to_glob_p, ...)
    - quad: dict from quadrature()
    '''
    T = quad['T']
    W_G = quad['W_G']
    W_lG = quad['W_lG']
    phi_G = quad['phi_G']
    psi_G = quad['psi_G']
    phi1_lG = quad['phi1_lG']
    diff_xi_phi1_lG = quad['diff_xi_phi1_lG']
    n_Gaussian_Q = quad['n_Gaussian_Q']
    n_lGaussian_Q = quad['n_lGaussian_Q']
    Re, St, Ca = params['Re'], params['St'], params['Ca']

    # Set up Mx and Mz to calculate the sum from equation 65 and 66
    Mx, Mz = np.zeros(mesh.num_global_nodes), np.zeros(mesh.num_global_nodes)
    # Set up Continuity and KBC residuals
    C, K = np.zeros(mesh.num_p_nodes), np.zeros(mesh.num_global_nodes)

    # bulk terms first

    for ee in range(mesh.num_elements):
        nodes = mesh.loc_to_glob[ee]
        # find the x and z coordinates of the element nodes
        x_e, z_e = mesh.coords[nodes, 0], mesh.coords[nodes, 1]
        # derivatives
        x_dot_e, z_dot_e = (x_e - coords_old[nodes, 0]) / delta_t, (z_e - coords_old[nodes, 1]) / delta_t
        # velocities at element nodes
        u_e, w_e = u[nodes], w[nodes]
        # derivatives
        u_dot_e, w_dot_e = (u_e - u_old[nodes]) / delta_t, (w_e - w_old[nodes]) / delta_t

    
        det_Je = np.zeros(n_Gaussian_Q)
        for pp in range(n_Gaussian_Q):
            det_Je[pp] = x_e @ T[pp] @ z_e

        # x-momentum residual bulk terms
        # eq. 98
        Mx[nodes] += Re * np.einsum('j,p,ip,jp,p->i', u_dot_e, W_G, phi_G, phi_G, det_Je)

        Tx, Tz = T @ x_e, T @ z_e

        # eqs. 99-100
        Mx[nodes] += Re * np.einsum('j,k,p,ip,jp,pk->i', u_e, u_e, W_G, phi_G, phi_G, Tz)
        Mx[nodes] -= Re * np.einsum('j,k,p,ip,jp,pk->i', x_dot_e, u_e, W_G, phi_G, phi_G, Tz)
        Mx[nodes] += Re * np.einsum('j,k,p,ip,jp,pk->i', w_e, u_e, W_G, phi_G, phi_G, -Tx)
        Mx[nodes] -= Re * np.einsum('j,k,p,ip,jp,pk->i', z_dot_e, u_e, W_G, phi_G, phi_G, -Tx)

        # eq. 104: pressure term
        Mx[nodes] -= np.einsum('j,p,jp,pi->i', p[mesh.loc_to_glob_p[ee]], W_G, psi_G, Tz)

        # eq. 101-103
        Mx[nodes] += 2 * np.einsum('j,p,pi,pj,p->i', u_e, W_G, Tz, Tz, 1/det_Je)
        Mx[nodes] += np.einsum('j,p,pi,pj,p->i', u_e, W_G, Tx, Tx, 1/det_Je)
        Mx[nodes] -= np.einsum('j,p,pi,pj,p->i', w_e, W_G, Tx, Tz, 1/det_Je)

        
        # z-momentum residual bulk terms
        # eq. 98
        Mz[nodes] += Re * np.einsum('j,p,ip,jp,p->i', w_dot_e, W_G, phi_G, phi_G, det_Je)

        # eqs. 99-100
        Mz[nodes] += Re * np.einsum('j,k,p,ip,jp,pk->i', u_e, w_e, W_G, phi_G, phi_G, Tz)
        Mz[nodes] -= Re * np.einsum('j,k,p,ip,jp,pk->i', x_dot_e, w_e, W_G, phi_G, phi_G, Tz)
        Mz[nodes] += Re * np.einsum('j,k,p,ip,jp,pk->i', w_e, w_e, W_G, phi_G, phi_G, -Tx)
        Mz[nodes] -= Re * np.einsum('j,k,p,ip,jp,pk->i', z_dot_e, w_e, W_G, phi_G, phi_G, -Tx)

        # eq. 107: pressure term
        Mz[nodes] -= np.einsum('j,p,jp,pi->i', p[mesh.loc_to_glob_p[ee]], W_G, psi_G, -Tx)

        # eqs. 101-102 and eq. 106
        Mz[nodes] += 2 * np.einsum('j,p,pi,pj,p->i', w_e, W_G, Tx, Tx, 1/det_Je)
        Mz[nodes] -= np.einsum('j,p,pi,pj,p->i', u_e, W_G, Tz, Tx, 1/det_Je)
        Mz[nodes] += np.einsum('j,p,pi,pj,p->i', w_e, W_G, Tz, Tz, 1/det_Je)


        # eq. 105: gravity term
        Mz[nodes] += St * np.einsum('p,ip,p->i', W_G, phi_G, det_Je)

        # Continuity residual bulk terms
        # eq. 67 and the approximation in eqs. 108-109
        C[mesh.loc_to_glob_p[ee]] += np.einsum('j,p,ip,pj->i', u_e, W_G, psi_G, Tz)
        C[mesh.loc_to_glob_p[ee]] -= np.einsum('j,p,ip,pj->i', w_e, W_G, psi_G, Tx)

    # line integral terms next

    for ee in range(len(mesh.loc_to_glob_1)):
        nodes_1 = mesh.loc_to_glob_1[ee]
        x_le, z_le = mesh.coords[nodes_1, 0], mesh.coords[nodes_1, 1]
        u_le, w_le = u[nodes_1], w[nodes_1]
        x_dot_le, z_dot_le = (x_le - coords_old[nodes_1, 0]) / delta_t, (z_le - coords_old[nodes_1, 1]) / delta_t
        J_le_1 = np.zeros(n_lGaussian_Q)

        # derivatives with respect to the master element parametrization:  x' and z'
        diff_xi_x_l, diff_xi_z_l = np.zeros(n_lGaussian_Q), np.zeros(n_lGaussian_Q)

        for pp in range(n_lGaussian_Q):
            diff_xi_x_l[pp], diff_xi_z_l[pp] = diff_xi_phi1_lG[:, pp] @ x_le, diff_xi_phi1_lG[:, pp] @ z_le

            # length of the tangent
            J_le_1[pp] = np.sqrt(diff_xi_x_l[pp]**2 + diff_xi_z_l[pp]**2)


        # x-momentum and z-momentum residuals
        # eqs. 122 and 123
        Mx[nodes_1] += 1/Ca * np.einsum('p,p,ip,p->i', W_lG, diff_xi_x_l, diff_xi_phi1_lG, 1/J_le_1)
        Mz[nodes_1] += 1/Ca * np.einsum('p,p,ip,p->i', W_lG, diff_xi_z_l, diff_xi_phi1_lG, 1/J_le_1)

        # KBC residual
        # eqs. 125-126
        K[nodes_1] -= np.einsum('j,p,ip,jp,p->i', u_le, W_lG, phi1_lG, phi1_lG, diff_xi_z_l)
        K[nodes_1] += np.einsum('j,p,ip,jp,p->i', x_dot_le, W_lG, phi1_lG, phi1_lG, diff_xi_z_l)
        K[nodes_1] += np.einsum('j,p,ip,jp,p->i', w_le, W_lG, phi1_lG, phi1_lG, diff_xi_x_l)
        K[nodes_1] -= np.einsum('j,p,ip,jp,p->i', z_dot_le, W_lG, phi1_lG, phi1_lG, diff_xi_x_l)

        # endpoints (all variables with a suffix -end)
        if ee == 0:
            d = np.array([-3/2, 2, -1/2])
            diff_xi_x_end = d @ x_le
            diff_xi_z_end = d @ z_le
            J_end = np.sqrt(diff_xi_x_end**2 + diff_xi_z_end**2)

            Mx[nodes_1[0]] += 1/Ca * diff_xi_x_end / J_end
            Mz[nodes_1[0]] += 1/Ca * diff_xi_z_end / J_end

        if ee == len(mesh.loc_to_glob_1) - 1:
            d = np.array([1/2, -2, 3/2])
            diff_xi_x_end = d @ x_le
            diff_xi_z_end = d @ z_le
            J_end = np.sqrt(diff_xi_x_end**2 + diff_xi_z_end**2)

            Mx[nodes_1[-1]] -= 1/Ca * diff_xi_x_end / J_end
            Mz[nodes_1[-1]] -= 1/Ca * diff_xi_z_end / J_end

    # return the values for the unknown indices
    return np.concatenate([Mx[mesh.u_unknown], Mz[mesh.w_unknown], C, K[mesh.surface_unknown]])