import numpy as np


def cross_in_tray(x):
    x = np.asarray(x)
    x1, x2 = x[..., 0], x[..., 1]
    exponent = np.abs(100 - np.sqrt(x1 * x1 + x2 * x2) / np.pi)
    return -0.0001 * (np.abs(np.sin(x1) * np.sin(x2) * np.exp(exponent)) + 1) ** 0.1


BOUNDS = [(-10.0, 10.0), (-10.0, 10.0)]
A = float(np.arctan(np.pi * np.sqrt(2)))
MINIMA = np.array([[-A, -A], [-A, A], [A, -A], [A, A]])
F_STAR = float(cross_in_tray(MINIMA[0]))


def get_function(name):
    if name != "cross_in_tray":
        raise ValueError("В варианте 9 используется функция cross_in_tray")
    return cross_in_tray, BOUNDS, F_STAR
