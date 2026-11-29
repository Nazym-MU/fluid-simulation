from constants import make_constants
from mesh_maker import Mesh
from solver import loop
from quadrature import quadrature
import time
from PIL import Image
import glob
import numpy as np

def main():
    params = make_constants(length=0.1, height=0.05, n_spines=19, layers=2)
    mesh = Mesh(params)
    quad = quadrature()
    times = []
    for _ in range(100):
        start = time.perf_counter()
        loop(params, mesh, quad, n_steps=1)
        times.append(time.perf_counter() - start)
    print(f'Running time: {np.mean(times)} seconds')
    frames = [Image.open(f) for f in sorted(glob.glob('frames/step_*.png'))]
    frames[0].save('animation.gif', save_all=True, append_images=frames[1:], duration=100, loop=0)

if __name__ == '__main__':
    main()