import numpy as np

from .adrc_joint_controller import ADRCJointController
from .controller import Controller
from models.manipulator_model import ManiuplatorModel


class ADRController(Controller):
    def __init__(self, Tp, params):
        self.Tp = Tp
        self.model = ManiuplatorModel(Tp)

        self.joint_controllers = []
        for param in params:
            self.joint_controllers.append(ADRCJointController(*param, Tp))

    def calculate_b_estimates(self, x):
        M = self.model.M(x)
        M_inv = np.linalg.inv(M)

        b1 = M_inv[0, 0]
        b2 = M_inv[1, 1]

        return b1, b2

    def calculate_control(self, x, q_d, q_d_dot, q_d_ddot):
        b1, b2 = self.calculate_b_estimates(x)

        self.joint_controllers[0].set_b(b1)
        self.joint_controllers[1].set_b(b2)

        u = []

        for i, controller in enumerate(self.joint_controllers):
            u_i = controller.calculate_control(
                [x[i], x[i + 2]],
                q_d[i],
                q_d_dot[i],
                q_d_ddot[i]
            )
            u.append(u_i)

        return np.array(u, dtype=float)