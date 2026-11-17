import numpy as np
import matplotlib.pyplot as plt


def rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)],
                     [np.sin(a),  np.cos(a)]])


# 1
k = np.arange(6)
hexa = np.column_stack([np.cos(2 * np.pi * k / 6), np.sin(2 * np.pi * k / 6)])
hexa = np.vstack([hexa, hexa[0]])      
R45 = rot(45)
F = np.array([[0, 1],
              [1, 0]])                     
hex_rot = hexa @ R45.T
hex_ref = hexa @ F.T

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(*hexa.T, "b-o", label="Исходный")
ax.plot(*hex_rot.T, "r-o", label="Повёрнутый на 45°")
ax.plot(*hex_ref.T, "g-o", label="Отражённый (y = x)")
ax.plot([-1.2, 1.2], [-1.2, 1.2], "k--", lw=0.7, label="y = x")
ax.set_aspect("equal")
ax.grid(True)
ax.legend()
ax.set_title("Задача 1")
fig.savefig("task1.png", dpi=150)

# 2
rng = np.random.default_rng(42)
P = rng.uniform(-2, 2, size=(200, 2))
Ph = np.column_stack([P, np.ones(len(P))])  # однородные координаты, (200, 3)


def S(sx, sy):
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=float)


def R(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0],
                     [np.sin(a),  np.cos(a), 0],
                     [0, 0, 1]])


def T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=float)


# прямая композиция: сначала масштаб, потом поворот, потом перенос
M = T(1, -1) @ R(60) @ S(1.5, 0.5)
Q = Ph @ M.T


Minv = S(1 / 1.5, 1 / 0.5) @ R(-60) @ T(-1, 1)
Rec = Q @ Minv.T

print("Восстановленные точки совпадают с исходными:",
      np.allclose(Rec[:, :2], P, atol=1e-12))

Wrong = T(-1, 1) @ R(-60) @ S(1 / 1.5, 1 / 0.5)
Bad = Q @ Wrong.T
print("При прямом порядке совпадают:", np.allclose(Bad[:, :2], P, atol=1e-12))

fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(*P.T, s=15, c="b", label="Исходные")
ax.scatter(*Q[:, :2].T, s=15, c="r", label="Преобразованные")
ax.scatter(*Rec[:, :2].T, s=40, facecolors="none", edgecolors="g",
           label="Восстановленные")
ax.set_aspect("equal")
ax.grid(True)
ax.legend()
ax.set_title("Задача 2")
fig.savefig("task2.png", dpi=150)
plt.show()
