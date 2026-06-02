import numpy as np
from trajectory_generators.trajectory_generator import TrajectoryGenerator


class Poly3(TrajectoryGenerator):
    def __init__(self, start_q, desired_q, T):
        self.T = T
        self.q_0 = start_q
        self.q_k = desired_q

        # dla zerowych prędkości na początku i końcu:
        # q(0) = q_0
        # q(1) = q_k
        # q_dot(0) = 0
        # q_dot(1) = 0
        self.a_0 = self.q_0
        self.a_1 = self.q_0
        self.a_2 = self.q_k
        self.a_3 = self.q_k

    def generate(self, t):
        t = t / self.T

        q = (
            self.a_3 * t**3
            + self.a_2 * t**2 * (1 - t)
            + self.a_1 * t * (1 - t)**2
            + self.a_0 * (1 - t)**3
        )

        q_dot = (
            3 * self.a_3 * t**2
            + self.a_2 * (2 * t * (1 - t) - t**2)
            + self.a_1 * ((1 - t)**2 - 2 * t * (1 - t))
            - 3 * self.a_0 * (1 - t)**2
        )

        q_ddot = (
            6 * self.a_3 * t
            + self.a_2 * (2 - 6 * t)
            + self.a_1 * (-4 + 6 * t)
            + 6 * self.a_0 * (1 - t)
        )

        return q, q_dot / self.T, q_ddot / self.T**2