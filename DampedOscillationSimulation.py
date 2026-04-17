import matplotlib
matplotlib.use('TkAgg')
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.animation import FuncAnimation

#  PARAMETERS
m = 1.0  # mass
k = 20.0  # spring constant
gamma = 1.5# damping//default to 1.5 critical for these conditions at 8.95

x0 = 1.0  # initial displacement
v0 = 0.0  # initial velocity

t_span = (0, 40)
t_eval = np.linspace(0, 40, 5000)


#  DIFFERENTIAL EQUATION
def damped_oscillator(t, X):
    x, v = X
    dxdt = v
    dvdt = -(gamma / m) * v - (k / m) * x
    return [dxdt, dvdt]


#  SOLVE
sol = solve_ivp(damped_oscillator, t_span, [x0, v0], t_eval=t_eval)

t = sol.t
x = sol.y[0]

#  PLOT: DISPLACEMENT
plt.figure()
plt.plot(t, x, linewidth=2, label="x(t)")

#  ENVELOPE
gamma_c = 2 * np.sqrt(k * m)

if gamma < gamma_c:
    envelope = x0 * np.exp(-(gamma / (2 * m)) * t)
    plt.plot(t, envelope, '--', label="Envelope")
    plt.plot(t, -envelope, '--')

plt.title("Damped Oscillator Motion")
plt.xlabel("Time (s)")
plt.ylabel("Displacement (m)")
plt.legend()
plt.grid()

#  ANIMATION
fig, ax = plt.subplots()
ax.set_xlim(-1.5, 1.5)
ax.set_ylim(-1, 1)

line, = ax.plot([], [], lw=3)
mass, = ax.plot([], [], 'o', markersize=10)


def init():
    line.set_data([], [])
    mass.set_data([], [])
    return line, mass


def update(frame):
    xi = x[frame]
    line.set_data([0, xi], [0, 0])
    mass.set_data([xi], [0])
    return line, mass


ani = FuncAnimation(fig, update, frames=range(len(t)), init_func=init,
                    interval=10, blit=False)

plt.title("🎬 Damped Oscillator Animation")
plt.grid()
plt.show()
#  TIME TO REST vs GAMMA

gammas = np.linspace(0.1, 10, 500)  # range of damping values
rest_times = []

epsilon = 0.00001  # tolerance level

for gamma in gammas:

    def system(t, X):
        x, v = X
        return [v, -(gamma / m) * v - (k / m) * x]


    sol = solve_ivp(system, t_span, [x0, v0], t_eval=t_eval)

    x_vals = sol.y[0]
    t_vals = sol.t

    # Find first time where amplitude stays within tolerance
    rest_time = t_vals[-1]  # default (if never settles)

    v_vals = sol.y[1]
    window = 200  # you can tweak this (50–150)

    for i in range(len(x_vals) - window):
        if np.all((np.abs(x_vals[i:i + window]) < epsilon) &
                  (np.abs(v_vals[i:i + window]) < epsilon)):
            rest_time = t_vals[i]
            break

    rest_times.append(rest_time)

# 🌟 PLOT
plt.figure()
plt.plot(gammas, rest_times, linewidth=2)
plt.xlabel("Damping Coefficient (gamma)")
plt.ylabel("Time to come to rest (s)")
plt.title("⏱ Time to Rest vs Damping")
plt.grid()

plt.show()