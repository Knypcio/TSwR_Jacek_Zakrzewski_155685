import numpy as np

from .controller import Controller
from models.manipulator_model import ManiuplatorModel


class MMAController(Controller):
    def __init__(self, Tp):
        self.Tp = Tp

        self.models = [
            self.create_model(Tp, m3=0.1, r3=0.05),
            self.create_model(Tp, m3=0.01, r3=0.01),
            self.create_model(Tp, m3=1.0, r3=0.3),
        ]

        self.i = 0
        self.prev_x = None
        self.prev_u = np.zeros(2)

        self.model_history = []

    def create_model(self, Tp, m3, r3):
        model = ManiuplatorModel(Tp)

        model.m3 = m3
        model.r3 = r3
        model.I_3 = 2.0 / 5.0 * m3 * r3 ** 2

        return model

    def predict_next_state(self, model, x, u):
        x = np.asarray(x)
        u = np.asarray(u)

        q_dot = x[2:4]

        M = model.M(x)
        C = model.C(x)

        q_ddot = np.linalg.solve(M, u - C @ q_dot)

        x_dot = np.array([
            q_dot[0],
            q_dot[1],
            q_ddot[0],
            q_ddot[1]
        ])

        return x + self.Tp * x_dot

    def choose_model(self, x):
        x = np.asarray(x)

        if self.prev_x is None:
            self.prev_x = x.copy()
            self.i = 0
            return

        errors = []

        for model in self.models:
            x_pred = self.predict_next_state(model, self.prev_x, self.prev_u)

            # większą wagę dajemy pozycjom, mniejszą prędkościom
            position_error = np.linalg.norm(x[0:2] - x_pred[0:2])
            velocity_error = np.linalg.norm(x[2:4] - x_pred[2:4])

            error = position_error + 0.1 * velocity_error
            errors.append(error)

        self.i = int(np.argmin(errors))
        self.model_history.append(self.i)

    def calculate_control(self, x, q_r, q_r_dot, q_r_ddot):
        x = np.asarray(x)

        q = x[0:2]
        q_dot = x[2:4]

        self.choose_model(x)

        model = self.models[self.i]

        M = model.M(x)
        C = model.C(x)

        Kp = np.diag([40.0, 40.0])
        Kd = np.diag([12.0, 12.0])

        e = q_r - q
        e_dot = q_r_dot - q_dot

        v = q_r_ddot + Kd @ e_dot + Kp @ e

        u = M @ v + C @ q_dot

        self.prev_x = x.copy()
        self.prev_u = u.copy()

        return u