#!/usr/bin/env python3
"""
volante.py - Simulador de volante en vivo con ESP32 + MPU6050 (mismo firmware de carrito_esp32.ino)

El dispositivo hace de volante: al girarlo, el volante en pantalla gira y el coche (vista desde arriba) dobla.
Los pedales van por teclado.

Uso:
  python volante.py --port COM5            # volante real por Bluetooth
  python volante.py --sim                  # sin hardware: flechas izquierda/derecha giran el volante

Teclas:  flecha arriba / W = acelerar    flecha abajo / S = frenar
         C = centrar volante (con el volante quieto)      R = reiniciar el coche
         (solo --sim) flecha izquierda / derecha = girar el volante

Montaje: elige con --plane cómo está puesto el módulo en el volante
  xy (por defecto): el eje z del módulo apunta hacia el conductor y el eje y hacia arriba (las 12 en punto)
  xz: el eje y apunta hacia el conductor y z hacia arriba
  yz: el eje x apunta hacia el conductor y z hacia arriba
Si el volante gira al revés, usa --invert. Si "no gira nada", prueba otro --plane.

Dependencias: pip install numpy matplotlib pyserial
"""
import argparse, collections, threading, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon, Rectangle
from matplotlib.widgets import Button


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------- ángulo del volante
class Steering:
    """Filtro complementario: el giroscopio da la rapidez y el acelerómetro (gravedad) corrige la deriva."""
    GYRO_IDX = {"xy": 2, "xz": 1, "yz": 0}

    def __init__(self, plane="xy", invert=False, tau=0.5):
        self.plane, self.sign, self.tau = plane, (-1.0 if invert else 1.0), tau
        self.ang = self.zero = 0.0
        self.bias = np.zeros(3)
        self.last_t = None
        self.hist = collections.deque(maxlen=100)  # ~1 s de gyro para estimar el sesgo
        self.auto_bias = False

    def _acc_angle(self, a):
        ax, ay, az = a
        if self.plane == "xy":
            return np.degrees(np.arctan2(ax, ay)), np.hypot(ax, ay)
        if self.plane == "xz":
            return np.degrees(np.arctan2(-ax, az)), np.hypot(ax, az)
        return np.degrees(np.arctan2(ay, az)), np.hypot(ay, az)

    def update(self, t_us, a, g=None):
        a = np.asarray(a, float)
        th, inplane = self._acc_angle(a)
        if self.last_t is None:
            self.ang = self.zero = th
            self.last_t = t_us
            return
        dt = min(max((t_us - self.last_t) / 1e6, 0.0), 0.1)
        self.last_t = t_us
        tau = self.tau
        if g is not None:
            g = np.asarray(g, float)
            self.hist.append(g)
            if not self.auto_bias and len(self.hist) == self.hist.maxlen:
                if np.std(self.hist, axis=0).max() < 2.0 and np.abs(np.mean(self.hist, axis=0)).max() < 10.0:
                    # quieto al arrancar (sin giro y con sesgo razonable): estima el sesgo del giroscopio
                    self.bias = np.mean(self.hist, axis=0)
                self.auto_bias = True
            self.ang += (g[self.GYRO_IDX[self.plane]] - self.bias[self.GYRO_IDX[self.plane]]) * dt
        else:
            tau = 0.08                                       # sin gyro: sigue casi directo al acelerómetro
        # la gravedad solo sirve si no hay otras aceleraciones fuertes y el módulo no apunta hacia arriba/abajo
        if 0.85 < np.linalg.norm(a) < 1.15 and inplane > 0.3:
            self.ang += min(1.0, dt / (tau + dt)) * wrap(th - self.ang)

    def center(self):
        if len(self.hist) > 10:
            self.bias = np.mean(self.hist, axis=0)
        self.zero = self.ang

    def value(self):
        return self.sign * (self.ang - self.zero)


class SerialReader(threading.Thread):
    def __init__(self, port, baud):
        super().__init__(daemon=True)
        self.port, self.baud = port, baud
        self.q, self.stop, self.error = collections.deque(maxlen=5000), False, None

    def run(self):
        try:
            import serial
            with serial.Serial(self.port, self.baud, timeout=1) as s:
                while not self.stop:
                    p = s.readline().decode(errors="ignore").strip().split(",")
                    if len(p) in (4, 7):
                        try:
                            self.q.append([float(x) for x in p])
                        except ValueError:
                            pass
        except Exception as e:
            self.error = e


# --------------------------------------------------------------------------- coche (modelo de bicicleta)
class Car:
    L = 2.6

    def __init__(self):
        self.reset()

    def reset(self):
        self.x = self.y = self.v = 0.0
        self.h = np.pi / 2

    def step(self, dt, steer, throttle, brake):
        a = 4.0 * throttle - 9.0 * brake - 0.25 * self.v - (0.6 if self.v > 0.2 else 0.0)
        self.v = float(np.clip(self.v + a * dt, 0.0, 40.0))
        delta = np.radians(32.0) * steer
        self.h += self.v / self.L * np.tan(delta) * dt
        self.x += self.v * np.cos(self.h) * dt
        self.y += self.v * np.sin(self.h) * dt


# --------------------------------------------------------------------------- ventana
class App:
    def __init__(self, reader=None, steering=None, lock=450.0):
        for k in list(plt.rcParams):                       # libera teclas (c, r, s, ... tienen atajos por defecto)
            if k.startswith("keymap.") and k != "keymap.quit":
                plt.rcParams[k] = []
        self.reader, self.st, self.lock = reader, steering, lock
        self.wheel, self.keys, self.car = 0.0, set(), Car()
        self.t0 = time.perf_counter()
        self.cones = np.random.default_rng(3).uniform(-200, 200, (4000, 2))

        self.fig, (self.aw, self.ac) = plt.subplots(1, 2, figsize=(12, 6.3), gridspec_kw=dict(width_ratios=[1, 1.25]))
        self.fig.subplots_adjust(bottom=0.14, top=0.9, left=0.02, right=0.98, wspace=0.06)
        self.fig.suptitle("Simulador de volante" + (" (teclado)" if reader is None else ""), y=0.99, fontsize=14)

        a = self.aw
        a.set_xlim(-1.4, 1.4); a.set_ylim(-1.95, 1.4); a.set_aspect("equal"); a.axis("off")
        self.rim, = a.plot([], [], color="0.2", lw=16, solid_capstyle="round")
        self.sph, = a.plot([], [], color="0.2", lw=12, solid_capstyle="round")
        self.spv, = a.plot([], [], color="0.2", lw=12, solid_capstyle="round")
        self.mark, = a.plot([], [], color="C3", lw=16, solid_capstyle="butt")
        self.hub, = a.plot([0], [0], "o", color="0.1", ms=36)
        a.add_patch(Rectangle((-1, -1.55), 2, 0.14, fill=False, ec="0.5"))
        a.plot([0, 0], [-1.58, -1.38], color="0.5", lw=1)
        self.gauge, = a.plot([0, 0], [-1.6, -1.36], color="C3", lw=5)
        self.t_ang = a.text(0, -1.9, "", ha="center", fontsize=18, family="monospace")

        c = self.ac
        c.set_xlim(-22, 22); c.set_ylim(-10, 34); c.set_aspect("equal")
        c.set_xticks([]); c.set_yticks([]); c.set_facecolor("#e4e9df")
        self.sc = c.scatter([], [], s=45, c="darkorange", marker="^")
        w, l = 1.0, 2.3
        c.add_patch(Polygon([(-w, -l), (w, -l), (w, l), (-w, l)], closed=True, fc="C0", ec="k", zorder=5))
        c.add_patch(Polygon([(-0.8, 0.6), (0.8, 0.6), (0.7, 1.6), (-0.7, 1.6)], closed=True, fc="#bfe3ff", ec="k", zorder=6))
        self.t_spd = c.text(0.03, 0.95, "", transform=c.transAxes, family="monospace", fontsize=14, va="top")
        self.t_msg = self.fig.text(0.5, 0.075, "", ha="center", fontsize=10, color="C3")

        self.btn = Button(self.fig.add_axes([0.40, 0.012, 0.2, 0.05]), "Centrar (C)")
        self.btn.on_clicked(lambda _e: self.center())
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("key_release_event", lambda e: self.keys.discard(e.key))
        self.fig.text(0.5, 0.925, "↑/W acelera · ↓/S frena · C centra · R reinicia" + ("" if reader else " · ←/→ giran el volante"),
                      ha="center", fontsize=9, color="0.35")

    def center(self):
        if self.st:
            self.st.center()
        self.wheel = 0.0

    def on_key(self, e):
        self.keys.add(e.key)
        if e.key == "c":
            self.center()
        elif e.key == "r":
            self.car.reset()

    def draw_wheel(self):
        th = np.radians(self.wheel)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        rot = lambda P: R @ np.asarray(P, float).T
        u = np.linspace(0, 2 * np.pi, 120)
        x, y = rot(np.c_[np.cos(u), np.sin(u)])
        self.rim.set_data(x, y)
        x, y = rot([[-1, 0], [0, 0], [1, 0]]); self.sph.set_data(x, y)
        x, y = rot([[0, 0], [0, -1]]); self.spv.set_data(x, y)
        x, y = rot([[0, 0.86], [0, 1.0]]); self.mark.set_data(x, y)
        gx = float(np.clip(self.wheel / self.lock, -1, 1))
        self.gauge.set_data([gx, gx], [-1.6, -1.36])
        self.t_ang.set_text(f"{self.wheel:+7.1f}°")

    def draw_car(self):
        d = self.cones - [self.car.x, self.car.y]
        f = np.array([np.cos(self.car.h), np.sin(self.car.h)])
        r = np.array([np.sin(self.car.h), -np.cos(self.car.h)])
        X, Y = d @ r, d @ f                               # vista desde el coche: arriba = hacia adelante
        m = (np.abs(X) < 40) & (Y > -25) & (Y < 50)
        self.sc.set_offsets(np.c_[X[m], Y[m]])
        self.t_spd.set_text(f"{self.car.v * 3.6:5.1f} km/h")

    def tick(self, _=None):
        now = time.perf_counter()
        dt = min(now - self.t0, 0.1)
        self.t0 = now
        if self.reader is not None:
            while self.reader.q:
                row = self.reader.q.popleft()
                self.st.update(row[0], row[1:4], row[4:7] if len(row) >= 7 else None)
            self.wheel = float(np.clip(self.st.value(), -self.lock, self.lock))
            self.t_msg.set_text(f"Error de puerto: {self.reader.error}" if self.reader.error else "")
        else:                                              # modo teclado: el volante vuelve solo al centro
            k = self.keys
            if "left" in k:
                self.wheel += 260 * dt
            elif "right" in k:
                self.wheel -= 260 * dt
            else:
                self.wheel -= np.sign(self.wheel) * min(abs(self.wheel), 200 * dt)
            self.wheel = float(np.clip(self.wheel, -self.lock, self.lock))
        thr = 1.0 if ({"up", "w"} & self.keys) else 0.0
        brk = 1.0 if ({"down", "s", " "} & self.keys) else 0.0
        self.car.step(dt, self.wheel / self.lock, thr, brk)
        self.draw_wheel()
        self.draw_car()


def main():
    ap = argparse.ArgumentParser(description="Simulador de volante con ESP32 + MPU6050")
    ap.add_argument("--port", help="puerto COM del ESP32 (Bluetooth)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--sim", action="store_true", help="sin hardware: gira el volante con las flechas")
    ap.add_argument("--plane", choices=("xy", "xz", "yz"), default="xy", help="cómo está montado el módulo")
    ap.add_argument("--invert", action="store_true", help="invierte el sentido de giro")
    ap.add_argument("--lock", type=float, default=450.0, help="giro máximo a cada lado en grados (450 = 900° de tope a tope)")
    a = ap.parse_args()
    if not a.port and not a.sim:
        ap.print_help()
        return
    reader = None
    steering = None
    if a.port:
        reader = SerialReader(a.port, a.baud)
        reader.start()
        steering = Steering(a.plane, a.invert)
    app = App(reader, steering, a.lock)
    app.anim = FuncAnimation(app.fig, app.tick, interval=33, cache_frame_data=False)
    plt.show()
    if reader:
        reader.stop = True


if __name__ == "__main__":
    main()
