from copy import copy
import numpy as np


class ESO:
    def __init__(self, A, B, W, L, state, Tp):
        self.A = A
        self.B = B
        self.W = W
        self.L = L
        self.state = np.pad(np.array(state, dtype=float), (0, A.shape[0] - len(state)))
        self.Tp = Tp
        self.states = []

    def set_B(self, B):
        self.B = B

    def update(self, q, u):
        self.states.append(copy(self.state))

        y = np.asarray(q, dtype=float).reshape(-1)
        u = np.asarray(u, dtype=float).reshape(-1)

        estimation_error = y - self.W @ self.state

        state_dot = (
            self.A @ self.state
            + self.B @ u
            + self.L @ estimation_error
        )

        self.state = self.state + self.Tp * state_dot

    def get_state(self):
        return self.state