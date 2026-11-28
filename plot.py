import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

def animate(history, mesh, fps=10):
    fig, ax = plt.subplots(figsize=(8, 5))
    all_z = np.concatenate([c[:, 1] for c in history['coords']])

    def draw(k):
        ax.clear()
        mesh.plot(labels=False)
        ax.set_ylim(all_z.min() - 0.02, all_z.max() + 0.05) 

    FuncAnimation(fig, draw, frames=len(history['coords']), interval=1000 / fps) \
        .save("animation.gif", writer=PillowWriter(fps=fps))
    plt.close(fig)