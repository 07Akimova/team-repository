########################################
# Запись хлопка двумя микрофонами через Raspberry Pi Pico 2  (ЛР4, п4.1, п4.3, п4.4)
#
# Запуск из корня репозитория команды:
#   python3 sound/scripts/soundMeasure.py air1
#   python3 sound/scripts/soundMeasure.py breath1 30     <- второй аргумент: порог, если нужно
#
# Сохраняет sound/data/<имя>_0.txt и <имя>_1.txt (по коду АЦП в строке),
# дописывает строку в sound/data/log.txt и показывает оба сигнала на графике.
########################################

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import soundPico as pico

if len(sys.argv) < 2:
    print("Укажите имя опыта: python3 sound/scripts/soundMeasure.py air1")
    sys.exit(1)

name = sys.argv[1]                                       # air1, breath1, test1 ...
threshold = int(sys.argv[2]) if len(sys.argv) > 2 else 20  # порог запуска, коды АЦП от фона
dataPath = "sound/data/"
os.makedirs(dataPath, exist_ok=True)

if os.path.exists(dataPath + name + "_0.txt"):
    print("Внимание: запись", name, "уже есть и будет перезаписана")

# ---------- Запись ----------
pico.initPico()
try:
    mic0, mic1 = pico.capture(threshold)
finally:
    pico.deinitPico()

mic0 = np.asarray(mic0, dtype=int)
mic1 = np.asarray(mic1, dtype=int)

# ---------- Сохранение ----------
np.savetxt(dataPath + name + "_0.txt", mic0, fmt="%d")
np.savetxt(dataPath + name + "_1.txt", mic1, fmt="%d")
print("Сохранено:", dataPath + name + "_0.txt,", name + "_1.txt,", len(mic0), "отсчётов")

# Короткая проверка записи прямо на месте
clipped = (mic0.min() <= 0 or mic0.max() >= 4095 or mic1.min() <= 0 or mic1.max() >= 4095)
if clipped:
    print("Сигнал упёрся в 0 или 4095: хлопните тише или дальше от трубы")

with open(dataPath + "log.txt", "a", encoding="utf-8") as log:
    log.write("%s  %s  порог=%d  отсчётов=%d%s\n" % (
        time.strftime("%Y-%m-%d %H:%M:%S"), name, threshold, len(mic0),
        "  ОБРЕЗАН" if clipped else ""))

# ---------- График ----------
n = np.arange(len(mic0))
plt.figure(figsize=(10, 5))
plt.plot(n, mic0, label="микрофон 0 (у открытого конца)")
plt.plot(n, mic1, label="микрофон 1")
plt.axvline(512, color="gray", linestyle="--", linewidth=1, label="срабатывание триггера")
plt.xlabel("Номер отсчёта (шаг 4 мкс)")
plt.ylabel("Код АЦП")
plt.title("Запись " + name)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
