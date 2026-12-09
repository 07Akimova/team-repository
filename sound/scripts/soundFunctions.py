import numpy as np

# Газовая постоянная, Дж/(моль·К)
R = 8.314

# Атмосферное давление, Па
PA = 101325

# Давление насыщенных паров воды, Па, при температурах, °C (таблица из т4.3)
TEMPS = [20, 22, 24, 26, 28, 30]
PW0 = [2336.8, 2642.4, 2982.4, 3360.0, 3778.5, 4241.7]

# Молярные массы, кг/моль, и числа степеней свободы молекул (таблица из т4.2)
M_N2, M_O2, M_AR, M_CO2, M_H2O = 0.02801, 0.03200, 0.03995, 0.04401, 0.01802
I_N2, I_O2, I_AR, I_CO2, I_H2O = 5, 5, 3, 6, 6

# Доли газов в сухом воздухе (т4.3). X_O2 — сумма долей кислорода и CO2: 0,2095 + 0,0003
X_N2, X_O2, X_AR = 0.7809, 0.2098, 0.0093


def h2oFraction(temperature, rh):
    # temperature — температура, °C; rh — относительная влажность, %
    # Возвращает мольную долю паров воды. Шаг 1 в п4.5
    pw0 = np.interp(temperature, TEMPS, PW0)   # давление насыщенных паров, Па
    h2oX = rh / 100 * pw0 / PA                 # мольная доля паров воды
    return h2oX


def speedOfSound(temperature, h2oX, co2Max):
    # temperature — температура, °C; h2oX — мольная доля паров воды; co2Max — наибольшая доля CO2, %
    # Возвращает массив долей CO2, %, и массив скоростей звука, м/с. Шаг 2 в п4.5:
    # а) температура в кельвинах и массив долей CO2
    # б) доли газов во влажном воздухе
    # в) молярная масса смеси
    # г) теплоёмкости смеси
    # д) скорость звука
    # а) температура в кельвинах и массив долей CO2
    T = temperature + 273.15
    co2 = np.linspace(0, co2Max / 100, 51)   # доля CO2 в сухом воздухе

    # б) доли газов во влажном воздухе: CO2 замещает кислород, пары воды разбавляют всё
    k = 1 - h2oX
    xN2 = X_N2 * k
    xO2 = (X_O2 - co2) * k
    xAr = X_AR * k
    xCO2 = co2 * k

    # в) молярная масса смеси, кг/моль
    M = M_N2 * xN2 + M_O2 * xO2 + M_AR * xAr + M_CO2 * xCO2 + M_H2O * h2oX

    # г) молярные теплоёмкости смеси
    Cv = (I_N2 * xN2 + I_O2 * xO2 + I_AR * xAr + I_CO2 * xCO2 + I_H2O * h2oX) / 2 * R
    Cp = Cv + R

    # д) скорость звука
    soundSpeed = np.sqrt(Cp / Cv * R * T / M)
    return co2 * 100, soundSpeed


# ---------- Задержка между микрофонами программой (+1 балл в п4.6, порядок из т4.4) ----------
DT = 4e-6        # шаг отсчётов, с (250 кГц на канал)
DT_MIC1 = 2e-6   # микрофон 1 Pico измеряет на 2 мкс позже микрофона 0


def removeBackground(signal, n=200):
    # вычитает фон: среднее по первым n отсчётам, до начала импульса
    return signal - np.mean(signal[:n])


def pulseStart(signal, k=6, n=200):
    # номер отсчёта, где сигнал (уже без фона) впервые выходит за k шумов фона
    noise = np.std(signal[:n])
    return np.where(np.abs(signal) > k * noise)[0][0]


def findDelay(mic0, mic1, nMin=780, nMax=900, before=60, after=250):
    # Перебирает сдвиг N второго сигнала и ищет тот, при котором начальный участок
    # импульса микрофона 1, умноженный на подобранный масштаб, лучше всего совпадает
    # с микрофоном 0 (наименьшая сумма квадратов разности).
    # Возвращает задержку, с, сдвиг N, относительную невязку и начало импульса.
    mic0 = removeBackground(mic0)
    mic1 = removeBackground(mic1)
    start = pulseStart(mic0)
    a, b = start - before, start + after
    seg0 = mic0[a:b]
    bestN, bestErr = None, None
    for N in range(nMin, nMax + 1):
        seg1 = mic1[a + N:b + N]
        scale = np.dot(seg0, seg1) / np.dot(seg1, seg1)   # масштаб по МНК
        err = np.sum((seg0 - scale * seg1) ** 2) / np.sum(seg0 ** 2)
        if bestErr is None or err < bestErr:
            bestN, bestErr = N, err
    tau = bestN * DT + DT_MIC1
    return tau, bestN, bestErr, start


def readConditions(path):
    # читает все пары «влажность, температура» из conditions.txt
    rh, t = [], []
    for line in open(path, encoding="utf-8"):
        if "humidity" in line:
            rh.append(float(line.split("=")[1].replace("%", "")))
        if "Temperature" in line:
            t.append(float(line.split("=")[1].replace("C", "")))
    return np.array(t), np.array(rh)
