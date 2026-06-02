import matplotlib.pyplot as plt
import numpy as np
from numpy import pi

from controllers.adrc_controller import ADRController
from trajectory_generators.sinusonidal import Sinusoidal
from trajectory_generators.poly3 import Poly3
from utils.simulation import simulate

Tp = 0.001
end = 5

# Trajektoria sinusoidalna
# traj_gen = Sinusoidal(np.array([0., 1.]), np.array([2., 2.]), np.array([0., 0.]))

# Trajektoria Poly3
traj_gen = Poly3(
    np.array([0.0, 0.0]),
    np.array([pi / 4, pi / 6]),
    end
)

b_est_1 = 8.0
b_est_2 = 45.0

kp_est_1 = 40.0
kp_est_2 = 40.0

kd_est_1 = 12.0
kd_est_2 = 12.0

p1 = 80.0
p2 = 80.0

q0, qdot0, _ = traj_gen.generate(0.0)

q1_0 = np.array([q0[0], qdot0[0]])
q2_0 = np.array([q0[1], qdot0[1]])

controller = ADRController(
    Tp,
    params=[
        [b_est_1, kp_est_1, kd_est_1, p1, q1_0],
        [b_est_2, kp_est_2, kd_est_2, p2, q2_0]
    ]
)

Q, Q_d, u, T = simulate("PYBULLET", traj_gen, controller, Tp, end)

eso1 = np.array(controller.joint_controllers[0].eso.states)
eso2 = np.array(controller.joint_controllers[1].eso.states)

T_eso = T[:len(eso1)]

# Wykres pracy ESO
plt.figure()

plt.subplot(221)
plt.plot(T_eso, eso1[:, 0], 'b', label="q1 estimated")
plt.plot(T_eso, Q[:len(eso1), 0], 'r', label="q1 real")
plt.title("ESO q1")
plt.legend()

plt.subplot(222)
plt.plot(T_eso, eso1[:, 1], 'b', label="q1_dot estimated")
plt.plot(T_eso, Q[:len(eso1), 2], 'r', label="q1_dot real")
plt.title("ESO q1_dot")
plt.legend()

plt.subplot(223)
plt.plot(T_eso, eso2[:, 0], 'b', label="q2 estimated")
plt.plot(T_eso, Q[:len(eso2), 1], 'r', label="q2 real")
plt.title("ESO q2")
plt.legend()

plt.subplot(224)
plt.plot(T_eso, eso2[:, 1], 'b', label="q2_dot estimated")
plt.plot(T_eso, Q[:len(eso2), 3], 'r', label="q2_dot real")
plt.title("ESO q2_dot")
plt.legend()

plt.tight_layout()
plt.show()

# Wykres regulacji ADRC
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