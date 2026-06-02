import matplotlib.pyplot as plt
import numpy as np
from numpy import pi

from controllers.mma_controller import MMAController
from trajectory_generators.poly3 import Poly3
from utils.simulation import simulate

Tp = 0.01
end = 3.0

controller = MMAController(Tp)

traj_gen = Poly3(
    np.array([0., 0.]),
    np.array([pi / 4, pi / 6]),
    end
)

Q, Q_d, u, T = simulate(
    "PYBULLET",
    traj_gen,
    controller,
    Tp,
    end,
    multimodel=True
)

e = Q_d[:, 0:2] - Q[:, 0:2]

plt.figure()

plt.subplot(321)
plt.plot(T, Q[:, 0], 'r', label="q1")
plt.plot(T, Q_d[:, 0], 'b', label="qd1")
plt.legend()
plt.title("q1")

plt.subplot(322)
plt.plot(T, Q[:, 1], 'r', label="q2")
plt.plot(T, Q_d[:, 1], 'b', label="qd2")
plt.legend()
plt.title("q2")

plt.subplot(323)
plt.plot(T, u[:, 0], 'r', label="u1")
plt.plot(T, u[:, 1], 'b', label="u2")
plt.legend()
plt.title("control")

plt.subplot(324)
plt.plot(T, e[:, 0], 'r', label="e1")
plt.plot(T, e[:, 1], 'b', label="e2")
plt.legend()
plt.title("tracking error")

model_history = np.array(controller.model_history)

if len(model_history) > 0:
    T_models = T[-len(model_history):]

    plt.subplot(325)
    plt.step(T_models, model_history, where='post')
    plt.yticks([0, 1, 2], ["Model I", "Model II", "Model III"])
    plt.title("selected model")

plt.tight_layout()
plt.show()