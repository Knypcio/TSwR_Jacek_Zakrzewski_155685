import numpy as np
from models.manipulator_model import ManiuplatorModel
from .controller import Controller


class FeedbackLinearizationController(Controller):
    def __init__(self, Tp):
        self.model = ManiuplatorModel(Tp)

    def calculate_control(self, x, q_r, q_r_dot, q_r_ddot):
        q = np.array([x[0], x[1]])
        q_dot = np.array([x[2], x[3]])

        M = self.model.M(x)
        C = self.model.C(x)

        Kp = np.diag([40.0, 40.0])
        Kd = np.diag([12.0, 12.0])

        e = q_r - q
        e_dot = q_r_dot - q_dot

        v = q_r_ddot + Kd @ e_dot + Kp @ e

        tau = M @ v + C @ q_dot

        return tau