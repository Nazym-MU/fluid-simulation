import numpy as np
import matplotlib.pyplot as plt
'''
    |~~|~~|~~|~~|~~|~~| -
    | /| /| /| /| /| /| |
    |/_|/_|/_|/_|/_|/_| |
    | /| /| /| /| /| /| m
    |/_|/_|/_|/_|/_|/_| | 
n   1  2  3  4  5  6  7 |
    |--------L--------| -
'''

class Mesh:

    def __init__(self, params):
        '''
        TODO: write the docstring
        '''
        self.length = params['L']
        self.height = params['H']
        self.n_spines = params['n_spines']
        self.layers = params['layers']

        self.nodes_per_col = self.layers * 2 + 1
        self.num_elements = self.layers * (self.n_spines-1) # total number of elements (triangles)
        self.num_global_nodes = self.nodes_per_col * self.n_spines
        self.num_p_nodes = (self.n_spines + 1) // 2 * (self.layers + 1)

        self.loc_to_glob = np.zeros((self.num_elements, 6), dtype=int)
        self.loc_to_glob_p = np.zeros((self.num_elements, 3), dtype=int) # lp: map from local node number to pressure-node number
        self.coords = np.zeros((self.num_global_nodes, 2))

        self.element_matrix()
        self.unknown_nodes()
        self.coordinates_matrix()

    
    def element_matrix(self):
        '''
            2
            |\ 
           3| \ 5
            |__\ 
            0 4 1
        '''
        n = self.nodes_per_col
        cols = np.arange((self.n_spines - 1) // 2)
        rows = np.arange(self.layers)

        # velocity node numbering
        start = (2*n*cols[:, None] + 2*rows[None, :]).flatten()
        lower = np.array([0, 2*n, 2*n+2, n+1, n, 2*n+1])
        upper = np.array([0, 2*n+2, 2, 1, n+1, n+2])
        self.loc_to_glob[0::2] = start[:, None] + lower
        self.loc_to_glob[1::2] = start[:, None] + upper

        # pressure node numbering
        m = self.layers + 1
        start_p = (m*cols[:, None] + rows[None, :]).flatten()
        lower_p = np.array([0, m, m+1])
        upper_p = np.array([0, m+1, 1])
        self.loc_to_glob_p[0::2] = start_p[:, None] + lower_p
        self.loc_to_glob_p[1::2] = start_p[:, None] + upper_p

        # free surface node numbering
        self.surface_nodes = np.arange(1, self.n_spines + 1) * n - 1 
        self.loc_to_glob_1 = np.column_stack([self.surface_nodes[:-1:2],
                                              self.surface_nodes[1::2],
                                              self.surface_nodes[2::2]])


    def coordinates_matrix(self, z_surface=None):
        '''
        Places the nodes of each spine evenly between z = -H and the top of the surface.
        Inputs:
        - z_surface: an array of z-coordinates of the surface nodes.
        One coordinate for each spine. x-coordinates stay fixed.
        '''
        gn = np.arange(self.num_global_nodes)
        col, row = gn // self.nodes_per_col, gn % self.nodes_per_col
        x_spines = np.arange(self.n_spines) * self.length / (self.n_spines - 1) # x positions of the spines

        # Initial surface
        if z_surface is None:
            z_surface = 0.05 * np.sin(2 * np.pi * x_spines / self.length)

        z = -self.height + (self.height + z_surface[col]) * row / (2*self.layers)
        self.coords = np.column_stack([x_spines[col], z])

    def unknown_nodes(self):
        '''
        Creates a list of indices of unknown velocities,
        i.e. every node except for those at the walls and at the bottom (no-slip, u = 0, w = 0 at those points)
        '''
        gn = np.arange(self.num_global_nodes) # global nodes
        n = self.nodes_per_col

        col, row = gn // n, gn % n
        on_wall = (col == 0) | (col == self.n_spines - 1) | (row == 0)
        self.u_unknown = gn[~on_wall]
        self.w_unknown = gn[~(row == 0)]
        self.p_unknown = np.arange(self.num_p_nodes)
        self.surface_unknown = self.surface_nodes

    def plot(self, title=None, labels=True, step=None, filename=None):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.set_aspect('equal')

        xs, zs = self.coords[:, 0], self.coords[:, 1]

        # quadratic interpolation
        for nodes in self.loc_to_glob:
            for (a, b), mid in {(0,1): 4, (1,2): 5, (2,0): 3}.items():
                self.plot_edge(ax, nodes[a], nodes[mid], nodes[b])

        # all velocity nodes
        ax.plot(xs, zs, 'ko', ms=4)

        if labels:
            for gn in range(self.num_global_nodes):
                ax.text(xs[gn], zs[gn], str(gn), fontsize=8,
                        ha='center', va='bottom', color='purple')

        ax.set_xlabel('x')
        ax.set_ylabel('z')
        ax.set_title('Mesh')
        ax.set_ylim(-self.height - 0.05, 0.2)
        if filename:
            fig.savefig(filename)
            plt.close(fig)
        else:
            plt.show()

    def plot_edge(self, ax, l, m, r):
        xi = np.linspace(-1, 1, 40)
        # 1D quadratic basis defined on [-1, 1], same as phi1_lG
        phi_l, phi_m, phi_r = xi**2 / 2 - xi / 2, 1 - xi**2, xi**2 / 2 + xi/2
        ax.set_aspect('equal')
        xl, zl = self.coords[l]
        xm, zm = self.coords[m]
        xr, zr = self.coords[r]

        ax.plot(xl * phi_l + xm * phi_m + xr * phi_r,
                zl * phi_l + zm * phi_m + zr * phi_r, color='b')


if __name__ == '__main__':
    from constants import make_constants
    Mesh(make_constants(0.1, 0.05, 19, 2)).plot()