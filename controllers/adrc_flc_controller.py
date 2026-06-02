import numpy as np

from observers.eso import ESO
from .controller import Controller
from models.manipulator_model import ManiuplatorModel


class ADRFLController(Controller):
    def __init__(self, Tp, q0, Kp, Kd, p):
        self.Tp = Tp
        self.model = ManiuplatorModel(Tp)

        self.Kp = Kp
        self.Kd = Kd

        p1 = p[0]
        p2 = p[1]

        self.L = np.array([
            [3.0 * p1, 0.0],
            [0.0, 3.0 * p2],
            [3.0 * p1 ** 2, 0.0],
            [0.0, 3.0 * p2 ** 2],
            [p1 ** 3, 0.0],
            [0.0, p2 ** 3]
        ])

        W = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        ])

        A = np.zeros((6, 6))
        B = np.zeros((6, 2))

        self.eso = ESO(A, B, W, self.L, q0, Tp)
        self.update_params(q0[:2], q0[2:])

    def update_params(self, q, q_dot):
        x_hat = np.array([q[0], q[1], q_dot[0], q_dot[1]])

        M = self.model.M(x_hat)
        C = self.model.C(x_hat)

        M_inv = np.linalg.inv(M)

        A = np.zeros((6, 6))
        A[0:2, 2:4] = np.eye(2)
        A[2:4, 2:4] = -M_inv @ C
        A[2:4, 4:6] = np.eye(2)

        B = np.zeros((6, 2))
        B[2:4, :] = M_inv

        self.eso.A = A
        self.eso.B = B

    def calculate_control(self, x, q_d, q_d_dot, q_d_ddot):
        x = np.asarray(x, dtype=float)

        z = self.eso.get_state()

        q_hat = z[0:2]
        q_dot_hat = z[2:4]
        f_hat = z[4:6]

        self.update_params(q_hat, q_dot_hat)

        x_hat = np.array([
            q_hat[0],
            q_hat[1],
            q_dot_hat[0],
            q_dot_hat[1]
        ])

        M = self.model.M(x_hat)
        C = self.model.C(x_hat)

        e = q_d - q_hat
        e_dot = q_d_dot - q_dot_hat

        v = q_d_ddot + self.Kd @ e_dot + self.Kp @ e

        u = M @ (v - f_hat) + C @ q_dot_hat

        self.eso.update(x[0:2], u)

        return np.array(u, dtype=float)