########################################
# Обработка ЛР4 «Скорость звука в газовой среде» (п4.5, п4.6)
# Запуск из корня репозитория команды:  python3 sound/scripts/soundProcessing.py
#
# Что делает:
#   1. читает условия опыта из sound/data/conditions.txt
#   2. считает расчётную скорость звука от доли CO2 для влажности аудитории и 100 %,
#      находит прямые «скорость -> доля CO2»
#   3. находит задержки между микрофонами программой (совмещение начальных участков, т4.4)
#   4. считает скорости звука, доли CO2 и погрешности
#   5. рисует графики в sound/plots и пишет итоги в sound/data/results.txt
########################################

import os
import numpy as np
import matplotlib.pyplot as plt
import soundFunctions as s

dataPath = "sound/data/"
plotsPath = "sound/plots/"
os.makedirs(plotsPath, exist_ok=True)

L = 1.158     # расстояние между микрофонами, м
dL = 0.002    # погрешность расстояния, м
dT = 0.5      # погрешность термогигрометра по температуре, °C

# Записи, по которым считаем. test1 — пробная запись;
# breath_5 и breath_10 не используем: на них нет импульса хлопка (только фон и наводка).
airNames = ["air1", "air2", "air3", "air4", "air5"]
breathNames = ["breath_1", "breath_2", "breath_3", "breath_4",
               "breath_6", "breath_7", "breath_8", "breath_9"]

# ---------- Шаг 1 (п4.5). Условия опыта ----------
# В conditions.txt два замера: в начале и в конце опытов. Берём среднее,
# а половину разницы учитываем в погрешности температуры.
temps, hums = s.readConditions(dataPath + "conditions.txt")
t = np.mean(temps)
rh = np.mean(hums)
dT = np.hypot(dT, (temps.max() - temps.min()) / 2)
print("Условия: t = %.2f °C, влажность %.1f %% (замеры: %s °C, %s %%)" % (t, rh, temps, hums))

# ---------- Шаг 2 (п4.5). Две расчётные зависимости и две прямые ----------
co2, speedRoom = s.speedOfSound(t, s.h2oFraction(t, rh), 5)
co2, speedWet = s.speedOfSound(t, s.h2oFraction(t, 100), 5)

fitRoom = np.polyfit(speedRoom, co2, 1)   # x — скорость звука, y — доля CO2, %
fitWet = np.polyfit(speedWet, co2, 1)
print("Прямая, влажность %.0f %%: CO2 = %.3f * c + %.2f" % (rh, fitRoom[0], fitRoom[1]))
print("Прямая, влажность 100 %%: CO2 = %.3f * c + %.2f" % (fitWet[0], fitWet[1]))
print("Расчётная скорость в воздухе без CO2: %.2f м/с" % speedRoom[0])

# ---------- Шаг 3 (п4.6). Задержки программой ----------
def delays(names):
    taus, shifts, errs = [], [], []
    for name in names:
        mic0 = np.loadtxt(dataPath + name + "_0.txt")
        mic1 = np.loadtxt(dataPath + name + "_1.txt")
        tau, N, err, start = s.findDelay(mic0, mic1)
        taus.append(tau * 1000)   # мс
        shifts.append(N)
        errs.append(err)
        print("  %-9s начало импульса %4d, N = %d, tau = %.3f мс, невязка %.3f" % (name, start, N, tau * 1000, err))
    return np.array(taus), np.array(shifts)

print("Воздух:")
tauAir, nAir = delays(airNames)
print("Выдох:")
tauBreath, nBreath = delays(breathNames)

# ---------- Шаг 4 (п4.6). Скорости звука, доли CO2 и погрешности ----------
def speedAndError(taus):
    tau = np.mean(taus) / 1000                            # с
    dTau = np.std(taus, ddof=1) / np.sqrt(len(taus)) / 1000   # случайная ошибка среднего, с
    c = L / tau
    dc = c * np.hypot(dTau / tau, dL / L)
    return tau, dTau, c, dc

# ошибка из-за температуры: насколько меняется расчётная скорость при t ± dT
dcTemp = s.speedOfSound(t + dT, s.h2oFraction(t + dT, rh), 0)[1][0] - speedRoom[0]

tA, dtA, cAir, dcAir = speedAndError(tauAir)
tB, dtB, cBreath, dcBreath = speedAndError(tauBreath)

co2Air = np.polyval(fitRoom, cAir)
co2Breath = np.polyval(fitWet, cBreath)
dco2Air = abs(fitRoom[0]) * np.hypot(dcAir, dcTemp)
dco2Breath = abs(fitWet[0]) * np.hypot(dcBreath, dcTemp)

# доли CO2 по каждой записи отдельно — для графика разброса
co2AirEach = np.polyval(fitRoom, L / (tauAir / 1000))
co2BreathEach = np.polyval(fitWet, L / (tauBreath / 1000))

# доля усвоенного кислорода (т4.3): CO2 в выдохе минус CO2 вдоха, делённое на O2 вдоха
eta = (co2Breath / 100 - 0.0003) / 0.2095
dEta = dco2Breath / 100 / 0.2095

# разность задержек выдох − воздух: ошибка L и выбора признака в ней почти сокращается
dTauDiff = (np.mean(tauBreath) - np.mean(tauAir)) * 1000   # мкс

lines = [
    "Условия: t = %.2f ± %.2f °C, влажность %.1f %%" % (t, dT, rh),
    "Прямая (влажность аудитории): CO2, %% = %.4f * c + %.2f" % (fitRoom[0], fitRoom[1]),
    "Прямая (влажность 100 %%):     CO2, %% = %.4f * c + %.2f" % (fitWet[0], fitWet[1]),
    "Расчётная скорость в воздухе (0,04 %% CO2): %.2f м/с" % np.interp(0.04, co2, speedRoom),
    "",
    "Воздух, %d записей: tau = %.3f ± %.3f мс (разброс sigma = %.3f мс)" % (len(tauAir), tA * 1000, dtA * 1000, np.std(tauAir, ddof=1)),
    "  c = %.1f ± %.1f м/с,  CO2 = %.1f ± %.1f %%" % (cAir, dcAir, co2Air, dco2Air),
    "Выдох, %d записей: tau = %.3f ± %.3f мс (разброс sigma = %.3f мс)" % (len(tauBreath), tB * 1000, dtB * 1000, np.std(tauBreath, ddof=1)),
    "  c = %.1f ± %.1f м/с,  CO2 = %.1f ± %.1f %%" % (cBreath, dcBreath, co2Breath, dco2Breath),
    "Разность задержек выдох − воздух: %.0f мкс (%.1f отсчёта)" % (dTauDiff, dTauDiff / 4),
    "Доля усвоенного кислорода: eta = %.2f ± %.2f" % (eta, dEta),
    "",
    "Задержки по записям, мс:",
] + ["  %-9s N = %d  tau = %.3f  CO2 = %5.1f %%" % (n, N, x, c2) for n, N, x, c2 in zip(airNames, nAir, tauAir, co2AirEach)] \
  + ["  %-9s N = %d  tau = %.3f  CO2 = %5.1f %%" % (n, N, x, c2) for n, N, x, c2 in zip(breathNames, nBreath, tauBreath, co2BreathEach)]

print("\n".join(lines))
with open(dataPath + "results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

plt.rcParams.update({"font.size": 13})

# ---------- Шаг 5 (п4.5, п4.6). Итоговый график speed-of-sound.png ----------
plt.figure(figsize=(9, 6))
plt.plot(co2, speedRoom, label="расчёт, влажность %.0f %%" % rh)
plt.plot(co2, speedWet, label="расчёт, влажность 100 %")
plt.errorbar(co2Air, cAir, xerr=dco2Air, yerr=dcAir, fmt="*", markersize=14, capsize=4,
             label="Воздух: %.1f ± %.1f м/с, %.1f ± %.1f %%" % (cAir, dcAir, co2Air, dco2Air))
plt.errorbar(co2Breath, cBreath, xerr=dco2Breath, yerr=dcBreath, fmt="*", markersize=14, capsize=4,
             label="Выдох: %.1f ± %.1f м/с, %.1f ± %.1f %%" % (cBreath, dcBreath, co2Breath, dco2Breath))
plt.xlabel("Доля CO₂ в сухом воздухе, %")
plt.ylabel("Скорость звука, м/с")
plt.title("Скорость звука и доля CO₂, t = %.1f °C" % t)
plt.xlim(-9, 9)
plt.grid()
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig(plotsPath + "speed-of-sound.png", dpi=150)

# ---------- Дополнительно: задержки по каждой записи ----------
plt.figure(figsize=(9, 5))
plt.plot(range(1, len(tauAir) + 1), tauAir, "o", markersize=9, label="воздух")
plt.plot(range(1, len(tauBreath) + 1), tauBreath, "s", markersize=9, label="выдох")
plt.axhline(np.mean(tauAir), color="C0", ls="--", label="среднее, воздух: %.3f мс" % np.mean(tauAir))
plt.axhline(np.mean(tauBreath), color="C1", ls="--", label="среднее, выдох: %.3f мс" % np.mean(tauBreath))
plt.axhline(L / np.interp(0.04, co2, speedRoom) * 1000, color="k", ls=":", label="расчёт для воздуха")
plt.xlabel("Номер опыта")
plt.ylabel("Задержка τ, мс")
plt.title("Задержка звука между микрофонами")
plt.grid()
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig(plotsPath + "delays.png", dpi=150)

# ---------- Дополнительно: совмещение сигналов (пример для воздуха и выдоха) ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, name in zip(axes, ["air2", "breath_6"]):
    mic0 = s.removeBackground(np.loadtxt(dataPath + name + "_0.txt"))
    mic1 = s.removeBackground(np.loadtxt(dataPath + name + "_1.txt"))
    tau, N, err, start = s.findDelay(mic0, mic1)
    time = np.arange(len(mic0)) * 0.004
    ax.plot(time, mic0, label="микрофон 0")
    ax.plot(time + 0.002, mic1, label="микрофон 1", alpha=0.6)
    ax.plot(time + 0.002 - N * 0.004, mic1, "--", label="микрофон 1, сдвиг N = %d" % N)
    ax.axvspan((start - 60) * 0.004, (start + 250) * 0.004, color="grey", alpha=0.15, label="участок совмещения")
    ax.set_xlim(0, 7)
    ax.set_xlabel("Время, мс")
    ax.set_ylabel("Сигнал без фона, коды АЦП")
    ax.set_title("%s: τ = %.3f мс" % (name, tau * 1000))
    ax.grid()
    ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(plotsPath + "signal-alignment.png", dpi=150)

# ---------- Дополнительно: все записи ----------
names = airNames + breathNames
fig, axes = plt.subplots(5, 3, figsize=(16, 17))
for ax, name in zip(axes.flat, names):
    mic0 = s.removeBackground(np.loadtxt(dataPath + name + "_0.txt"))
    mic1 = s.removeBackground(np.loadtxt(dataPath + name + "_1.txt"))
    time = np.arange(len(mic0)) * 0.004
    ax.plot(time, mic0, lw=0.8, label="мик. 0")
    ax.plot(time + 0.002, mic1, lw=0.8, label="мик. 1")
    ax.set_title(name)
    ax.set_xlim(0, 10)
    ax.grid()
axes.flat[0].legend()
for ax in axes.flat[len(names):]:
    ax.axis("off")
for ax in axes[-1]:
    ax.set_xlabel("Время, мс")
plt.tight_layout()
plt.savefig(plotsPath + "all-records.png", dpi=110)

plt.show()
