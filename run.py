from constants import make_constants
from mesh_maker import Mesh
from solver import loop
from quadrature import quadrature
from plot import animate
import time

def main():
    params = make_constants(length=0.1, height=0.05, n_spines=19, layers=2)
    mesh = Mesh(params)
    quad = quadrature()
    start = time.time()
    _, _, _, _, history = loop(params, mesh, quad, n_steps=1)
    print(f'Running 1 step: {time.time() - start}')
    animate(history, mesh)

if __name__ == '__main__':
    main()