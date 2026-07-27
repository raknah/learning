
import numpy as np
import scipy as sp
from scipy.stats import norm
np.random.seed(2020)



J = 1
tau_s = 1 # ms
t_sp = 1 # ms
dt = 0.1
t = np.arange(0, 10, dt)\

PSP = J * t * np.exp(-((t - t_sp)/tau_s))

rectangle_areas = PSP * dt

numerical_integral = np.cumsum(rectangle_areas)

numerical_integral

def generate_random_walk(num_steps, step_size):
    x_coords = np.zeros(num_steps + 1)
    y_coords = np.zeros(num_steps + 1)

    for step in range(num_steps):
        x_coords[step + 1] = (
            x_coords[step] + np.random.uniform(-0.5, 0.5) * step_size
        )
        y_coords[step + 1] = (
            y_coords[step] + np.random.uniform(-0.5, 0.5) * step_size
        )

        x_coords[step + 1] = min(max(x_coords[step + 1], 0), 1)
        y_coords[step + 1] = min(max(y_coords[step + 1], 0), 1)

    return x_coords, y_coords

"hello"