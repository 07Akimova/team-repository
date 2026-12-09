########################################
# Быстрая проверка записей прямо на лабораторной (ЛР4)
#
#   python3 sound/scripts/soundCheck.py air1 air2 breath1
#
# Для каждой записи: вычитает фон (первые 200 отсчётов), ищет, где сигнал
# каждого микрофона отходит от фона, и оценивает задержку и скорость звука.
# Это ГРУБАЯ автоматическая оценка, чтобы сразу понять, удалась ли запись
# (ожидаем ~840 отсчётов, ~345 м/с в воздухе и чуть меньше в выдохе).
# Итоговую задержку программист находит по графикам, как в п4.6.
########################################

import sys
import numpy as np
import matplotlib.pyplot as plt

dataPath = "sound/data/"
L = 1.158        # расстояние между микрофонами, м
DT = 4e-6        # шаг отсчётов, с
SHIFT = 2e-6     # микрофон 1 измеряется на 2 мкс позже микрофона 0
NBG = 200        # отсчётов на фон
K = 6            # порог: во сколько раз отклонение больше шума фона


def onset(signal):
    # Первый отсчёт, где |сигнал| устойчиво (3 отсчёта подряд) больше K·σ фона
    noise = np.std(signal[:NBG])
    above = np.abs(signal) > K * max(noise, 1.0)
    run = above[:-2] & above[1:-1] & above[2:]
    idx = np.argmax(run)
    return idx if run[idx] else None


names = sys.argv[1:]
if not names:
    print("Укажите записи: python3 sound/scripts/soundCheck.py air1 breath1")
    sys.exit(1)

fig, axes = plt.subplots(len(names), 1, figsize=(10, 3.2 * len(names)), squeeze=False)

for ax, name in zip(axes[:, 0], names):
    mic0 = np.loadtxt(dataPath + name + "_0.txt")
    mic1 = np.loadtxt(dataPath + name + "_1.txt")
    s0 = mic0 - mic0[:NBG].mean()
    s1 = mic1 - mic1[:NBG].mean()

    n0, n1 = onset(s0), onset(s1)
    ax.plot(s0, label="микрофон 0")
    ax.plot(s1, label="микрофон 1")

    if n0 is None or n1 is None or n1 <= n0:
        print("%-10s начало импульса не найдено — посмотрите график, возможно, запись неудачная" % name)
    else:
        N = n1 - n0
        tau = N * DT + SHIFT
        c = L / tau
        verdict = "OK" if 780 <= N <= 900 else "ПОДОЗРИТЕЛЬНО (ожидали ~840)"
        print("%-10s начало: мик0 %4d, мик1 %4d  ->  N = %d, tau = %.3f мс, c ≈ %.1f м/с   %s"
              % (name, n0, n1, N, tau * 1e3, c, verdict))
        ax.axvline(n0, color="C0", linestyle="--", linewidth=1)
        ax.axvline(n1, color="C1", linestyle="--", linewidth=1)
        ax.set_title("%s:  N = %d отсч.,  c ≈ %.1f м/с (грубо)" % (name, N, c))

    ax.set_xlim(0, 2000)
    ax.set_xlabel("Номер отсчёта")
    ax.set_ylabel("Код АЦП − фон")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

plt.tight_layout()
plt.show()
