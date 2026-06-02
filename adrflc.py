import matplotlib.pyplot as plt
import numpy as np
from numpy import pi

from controllers.adrc_flc_controller import ADRFLController
from trajectory_generators.poly3 import Poly3
from utils.simulation import simulate

Tp = 0.001
end = 5

traj_gen = Poly3(
    np.array([0.0, 0.0]),
    np.array([pi / 4, pi / 6]),
    end
)

kp_est_1 = 40.0
kp_est_2 = 40.0

kd_est_1 = 12.0
kd_est_2 = 12.0

p1 = 80.0
p2 = 80.0

q0, qdot0, _ = traj_gen.generate(0.0)

Kp = np.diag([kp_est_1, kp_est_2])
Kd = np.diag([kd_est_1, kd_est_2])
p = np.array([p1, p2])

controller = ADRFLController(
    Tp,
    np.concatenate([q0, qdot0]),
    Kp,
    Kd,
    p
)

Q, Q_d, u, T = simulate("PYBULLET", traj_gen, controller, Tp, end)

eso = np.array(controller.eso.states)
T_eso = T[:len(eso)]

plt.figure()

plt.subplot(221)
plt.plot(T_eso, eso[:, 0], 'b', label="q1 estimated")
plt.plot(T_eso, Q[:len(eso), 0], 'r', label="q1 real")
plt.title("ESO q1")
plt.legend()

plt.subplot(222)
plt.plot(T_eso, eso[:, 2], 'b', label="q1_dot estimated")
plt.plot(T_eso, Q[:len(eso), 2], 'r', label="q1_dot real")
plt.title("ESO q1_dot")
plt.legend()

plt.subplot(223)
plt.plot(T_eso, eso[:, 1], 'b', label="q2 estimated")
plt.plot(T_eso, Q[:len(eso), 1], 'r', label="q2 real")
plt.title("ESO q2")
plt.legend()

plt.subplot(224)
plt.plot(T_eso, eso[:, 3], 'b', label="q2_dot estimated")
plt.plot(T_eso, Q[:len(eso), 3], 'r', label="q2_dot real")
plt.title("ESO q2_dot")
plt.legend()

plt.tight_layout()
plt.show()

e = Q_d[:, 0:2] - Q[:, 0:2]

plt.figure()

plt.subplot(221)
plt.plot(T, Q[:, 0], 'r', label="q1")
plt.plot(T, Q_d[:, 0], 'b', label="q1 desired")
plt.title("q1 tracking")
plt.legend()

plt.subplot(222)
plt.plot(T, Q[:, 1], 'r', label="q2")
plt.plot(T, Q_d[:, 1], 'b', label="q2 desired")
plt.title("q2 tracking")
plt.legend()

plt.subplot(223)
plt.plot(T, u[:, 0], 'r', label="u1")
plt.plot(T, u[:, 1], 'b', label="u2")
plt.title("control")
plt.legend()

plt.subplot(224)
plt.plot(T, e[:, 0], 'r', label="e1")
plt.plot(T, e[:, 1], 'b', label="e2")
plt.title("tracking error")
plt.legend()

plt.tight_layout()
plt.show()