########################################
# Обработка ЛР4 «Скорость звука в газовой среде» (п4.5, п4.6)
# Запуск из корня репозитория команды:  python3 sound/scripts/soundProcessing.py
#
# Измерения трёх видов:
#   воздух без выдоха            — air1 … air4
#   5 прерывистых выдохов        — breath_0.1, breath_0.2
#   выдох после задержки дыхания на 30 с — breath_1.1, breath_1.2
#
# Что делает:
#   1. читает условия опыта из sound/data/conditions.txt
#   2. считает расчётную скорость звука от доли CO2 для влажности аудитории и 100 %,
#      находит прямые «скорость -> доля CO2»
#   3. находит задержки между микрофонами программой (совмещение начальных участков, т4.4)
#   4. для каждого вида считает скорость звука, долю CO2, долю усвоенного O2 и погрешности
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

# Виды измерений: название, записи, выдох ли это (для выдоха влажность 100 %).
# test1 — пробная запись; остальные записи в обработку не входят.
groups = [
    {"name": "Воздух без выдоха", "records": ["air1", "air2", "air3", "air4"], "breath": False},
    {"name": "5 прерывистых выдохов", "records": ["breath_0.1", "breath_0.2"], "breath": True},
    {"name": "Задержка дыхания 30 с", "records": ["breath_1.1", "breath_1.2"], "breath": True},
]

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

# ошибка из-за температуры: насколько меняется расчётная скорость при t ± dT
dcTemp = s.speedOfSound(t + dT, s.h2oFraction(t + dT, rh), 0)[1][0] - speedRoom[0]

# ---------- Шаги 3–4 (п4.6). Задержки, скорости, доли CO2 ----------
for g in groups:
    taus, shifts = [], []
    for name in g["records"]:
        mic0 = np.loadtxt(dataPath + name + "_0.txt")
        mic1 = np.loadtxt(dataPath + name + "_1.txt")
        tau, N, err, start = s.findDelay(mic0, mic1)
        taus.append(tau * 1000)   # мс
        shifts.append(N)
    g["taus"] = np.array(taus)
    g["shifts"] = shifts
    fit = fitWet if g["breath"] else fitRoom

    tau = np.mean(g["taus"]) / 1000                                        # с
    dTau = np.std(g["taus"], ddof=1) / np.sqrt(len(g["taus"])) / 1000      # ошибка среднего, с
    c = L / tau
    dc = c * np.hypot(dTau / tau, dL / L)
    g.update(tau=tau, dTau=dTau, c=c, dc=dc,
             co2=np.polyval(fit, c), dco2=abs(fit[0]) * np.hypot(dc, dcTemp),
             co2Each=np.polyval(fit, L / (g["taus"] / 1000)))
    # доля усвоенного кислорода (т4.3): CO2 в выдохе минус CO2 вдоха, делённое на O2 вдоха
    g["eta"] = (g["co2"] / 100 - 0.0003) / 0.2095
    g["dEta"] = g["dco2"] / 100 / 0.2095

air, cut, hold = groups
lines = [
    "Условия: t = %.2f ± %.2f °C, влажность %.1f %%" % (t, dT, rh),
    "Прямая (влажность аудитории): CO2, %% = %.4f * c + %.2f" % (fitRoom[0], fitRoom[1]),
    "Прямая (влажность 100 %%):     CO2, %% = %.4f * c + %.2f" % (fitWet[0], fitWet[1]),
    "Расчётная скорость в воздухе (0,04 %% CO2): %.2f м/с" % np.interp(0.04, co2, speedRoom),
    "Сдвиг расчётной скорости при изменении температуры на %.2f °C: %.2f м/с" % (dT, dcTemp),
    "",
]
for g in groups:
    lines += [
        "%s, записей %d: tau = %.3f ± %.3f мс (разброс sigma = %.3f мс)" % (
            g["name"], len(g["taus"]), g["tau"] * 1000, g["dTau"] * 1000, np.std(g["taus"], ddof=1)),
        "  c = %.1f ± %.1f м/с,  CO2 = %.1f ± %.1f %%" % (g["c"], g["dc"], g["co2"], g["dco2"])
        + ("  eta = %.2f ± %.2f" % (g["eta"], g["dEta"]) if g["breath"] else ""),
    ]
lines += [
    "",
    "Разность задержек, мкс: прерывистые выдохи − воздух %.0f ± %.0f; задержка дыхания − прерывистые выдохи %.0f ± %.0f" % (
        (cut["tau"] - air["tau"]) * 1e6, np.hypot(cut["dTau"], air["dTau"]) * 1e6,
        (hold["tau"] - cut["tau"]) * 1e6, np.hypot(hold["dTau"], cut["dTau"]) * 1e6),
    "",
    "Задержки по записям:",
]
for g in groups:
    for n, N, x, c2 in zip(g["records"], g["shifts"], g["taus"], g["co2Each"]):
        lines.append("  %-11s N = %d  tau = %.3f мс  CO2 = %5.1f %%" % (n, N, x, c2))

print("\n".join(lines))
with open(dataPath + "results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

plt.rcParams.update({"font.size": 13})
marks, colors = ["o", "s", "D"], ["C2", "C3", "C4"]

# ---------- Шаг 5 (п4.5, п4.6). Итоговый график speed-of-sound.png ----------
plt.figure(figsize=(9, 6))
plt.plot(co2, speedRoom, label="расчёт, влажность %.0f %%" % rh)
plt.plot(co2, speedWet, label="расчёт, влажность 100 %")
for g, m, col in zip(groups, marks, colors):
    plt.errorbar(g["co2"], g["c"], xerr=g["dco2"], yerr=g["dc"], fmt=m, color=col, markersize=10, capsize=4,
                 label="%s: %.1f ± %.1f м/с, %.1f ± %.1f %%" % (g["name"], g["c"], g["dc"], g["co2"], g["dco2"]))
plt.xlabel("Доля CO₂ в сухом воздухе, %")
plt.ylabel("Скорость звука, м/с")
plt.title("Скорость звука и доля CO₂, t = %.1f °C" % t)
plt.xlim(-9, 9)
plt.grid()
plt.legend(fontsize=10.5)
plt.tight_layout()
plt.savefig(plotsPath + "speed-of-sound.png", dpi=150)

# ---------- Дополнительно: задержки по каждой записи ----------
plt.figure(figsize=(9, 5))
for g, m, col in zip(groups, marks, colors):
    plt.plot(g["records"], g["taus"], m, color=col, markersize=9, label=g["name"])
    plt.plot(g["records"], [g["tau"] * 1000] * len(g["records"]), "--", color=col)
plt.axhline(L / np.interp(0.04, co2, speedRoom) * 1000, color="k", ls=":", label="расчёт для воздуха")
plt.xlabel("Запись")
plt.ylabel("Задержка τ, мс")
plt.title("Задержка звука между микрофонами (штрихи — средние)")
plt.grid()
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig(plotsPath + "delays.png", dpi=150)

# ---------- Дополнительно: совмещение сигналов, по примеру на каждый вид ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, g, name in zip(axes, groups, ["air2", "breath_0.2", "breath_1.1"]):
    mic0 = s.removeBackground(np.loadtxt(dataPath + name + "_0.txt"))
    mic1 = s.removeBackground(np.loadtxt(dataPath + name + "_1.txt"))
    tau, N, err, start = s.findDelay(mic0, mic1)
    time = np.arange(len(mic0)) * 0.004
    ax.plot(time, mic0, label="микрофон 0")
    ax.plot(time + 0.002, mic1, label="микрофон 1", alpha=0.6)
    ax.plot(time + 0.002 - N * 0.004, mic1, "--", label="микрофон 1, сдвинутый на N отсчётов")
    ax.axvspan((start - 60) * 0.004, (start + 250) * 0.004, color="grey", alpha=0.15)
    ax.set_xlim(0, 7)
    ax.set_xlabel("Время, мс")
    ax.set_title("%s\n%s: N = %d, τ = %.3f мс" % (g["name"], name, N, tau * 1000))
    ax.grid()
axes[0].set_ylabel("Сигнал без фона, коды АЦП")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig(plotsPath + "signal-alignment.png", dpi=150)

# ---------- Дополнительно: все записи ----------
names = [n for g in groups for n in g["records"]]
fig, axes = plt.subplots(3, 3, figsize=(16, 11))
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
