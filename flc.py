import matplotlib.pyplot as plt
import numpy as np
from numpy import pi

from controllers.feedback_linearization_controller import FeedbackLinearizationController
from trajectory_generators.poly3 import Poly3
from utils.simulation import simulate

Tp = 0.01
end = 3

controller = FeedbackLinearizationController(Tp)

traj_gen = Poly3(
    np.array([0.0, 0.0]),
    np.array([pi / 4, pi / 6]),
    end
)

Q, Q_d, u, T = simulate("PYBULLET", traj_gen, controller, Tp, end)

e = Q_d[:, 0:2] - Q[:, 0:2]

plt.figure()

plt.subplot(221)
plt.plot(T, Q[:, 0], 'r', label='q1')
plt.plot(T, Q_d[:, 0], 'b', label='q1 desired')
plt.title("q1")
plt.legend()

plt.subplot(222)
plt.plot(T, Q[:, 1], 'r', label='q2')
plt.plot(T, Q_d[:, 1], 'b', label='q2 desired')
plt.title("q2")
plt.legend()

plt.subplot(223)
plt.plot(T, u[:, 0], 'r', label='u1')
plt.plot(T, u[:, 1], 'b', label='u2')
plt.title("control")
plt.legend()

plt.subplot(224)
plt.plot(T, e[:, 0], 'r', label='e1')
plt.plot(T, e[:, 1], 'b', label='e2')
plt.title("tracking error")
plt.legend()

plt.tight_layout()
plt.show()