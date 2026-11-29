#!/usr/bin/env python3
"""
nave.py - Simulador de nave espacial en 3D con ESP32 + MPU6050 (mismo firmware de carrito_esp32.ino)

Tu dispositivo ES la nave: lo inclinas, lo giras y la nave en pantalla hace lo mismo (vista desde atrás).

Uso:
  python nave.py --port COM5               # nave real por Bluetooth (modo directo)
  python nave.py --port COM5 --joystick    # modo joystick: inclinar = girar a esa velocidad (más fácil de volar)
  python nave.py --sim                     # sin hardware, con teclado

Ejes del dispositivo (igual que el carrito): x = hacia donde apunta la nariz, y = izquierda, z = arriba.
Primero pon el dispositivo en su posición "neutra" (nave nivelada, mirando al frente), déjalo QUIETO 1 segundo
y pulsa C (o el botón Centrar). Si algún giro sale al revés: --inv-pitch  --inv-roll  --inv-yaw

Teclas:  W/S = más / menos empuje      ESPACIO = turbo      C = centrar      R = reiniciar la nave
         (solo --sim o --joystick con teclado) flechas ↑↓ = cabeceo, ←→ = alabeo, A/D = giro (yaw)

Nota: el giro en yaw (rumbo) sale solo del giroscopio, por eso se desvía muy despacio con el tiempo;
con C lo vuelves a poner a cero.
Dependencias: pip install numpy matplotlib pyserial
"""
import argparse, collections, threading, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button


# --------------------------------------------------------------------------- matemáticas 3D
def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_x(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def rot_y(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rot_z(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler(R):
    """(alabeo, cabeceo, rumbo) en rad. Cabeceo + = nariz arriba, alabeo + = inclinar a la derecha."""
    return (np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0]))


def from_euler(roll, pitch, yaw):
    return rot_z(yaw) @ rot_y(-pitch) @ rot_x(roll)


def exp_skew(w):
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-9:
        return np.eye(3) + K
    K = K / th
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def orthonormalize(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


# --------------------------------------------------------------------------- orientación del dispositivo
class Attitude:
    """Filtro Mahony: giroscopio + gravedad -> orientación 3D (cuerpo -> mundo)."""

    def __init__(self, kp=0.8):
        self.kp = kp
        self.q = np.array([1.0, 0, 0, 0])
        self.R = np.eye(3)
        self.last, self.bias, self.auto = None, np.zeros(3), False
        self.hist = collections.deque(maxlen=100)
        self.n = 0

    def update(self, t_us, a, g=None):
        a = np.asarray(a, float)
        nrm = np.linalg.norm(a)
        if self.last is None:
            u = a / nrm if nrm > 0.3 else np.array([0, 0, 1.0])
            q = np.array([1 + u[2], u[1], -u[0], 0.0]) if u[2] > -0.999 else np.array([0, 1.0, 0, 0])
            self.q = q / np.linalg.norm(q)
            self.R, self.last = quat_to_R(self.q), t_us
            return
        dt = min(max((t_us - self.last) / 1e6, 0.0), 0.1)
        self.last = t_us
        kp = self.kp
        if g is None:
            w, kp = np.zeros(3), 6.0                          # sin gyro: solo gravedad (no hay yaw)
        else:
            g = np.asarray(g, float)
            self.hist.append(g)
            if not self.auto and len(self.hist) == self.hist.maxlen:
                if np.std(self.hist, axis=0).max() < 2.0 and np.abs(np.mean(self.hist, axis=0)).max() < 10.0:
                    self.bias = np.mean(self.hist, axis=0)      # quieto al arrancar: sesgo del gyro
                self.auto = True
            w = np.radians(g - self.bias)
        q0, q1, q2, q3 = self.q
        up = np.array([2 * (q1 * q3 - q0 * q2), 2 * (q0 * q1 + q2 * q3), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3])
        if 0.8 < nrm < 1.2:
            w = w + kp * np.cross(a / nrm, up)
        dq = 0.5 * np.array([-q1 * w[0] - q2 * w[1] - q3 * w[2],
                             q0 * w[0] + q2 * w[2] - q3 * w[1],
                             q0 * w[1] - q1 * w[2] + q3 * w[0],
                             q0 * w[2] + q1 * w[1] - q2 * w[0]])
        self.q = self.q + dq * dt
        self.q /= np.linalg.norm(self.q)
        self.R = quat_to_R(self.q)
        self.n += 1

    def recalibrate_bias(self):
        if len(self.hist) > 10:
            self.bias = np.mean(self.hist, axis=0)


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


# --------------------------------------------------------------------------- modelo de la nave (x adelante, y izquierda, z arriba)
SHIP = [
    ([(3, 0, 0), (-1.5, 0, .7), (-1.5, .8, 0)], "#a9b6c8"),
    ([(3, 0, 0), (-1.5, .8, 0), (-1.5, 0, -.4)], "#6d7a8c"),
    ([(3, 0, 0), (-1.5, 0, -.4), (-1.5, -.8, 0)], "#6d7a8c"),
    ([(3, 0, 0), (-1.5, -.8, 0), (-1.5, 0, .7)], "#a9b6c8"),
    ([(.8, .5, 0), (-2.0, 3.2, -.1), (-1.5, .8, 0)], "#d9534f"),     # ala izquierda: roja
    ([(.8, -.5, 0), (-2.0, -3.2, -.1), (-1.5, -.8, 0)], "#3fa7e0"),  # ala derecha: azul
    ([(-.6, 0, .6), (-2.2, 0, 1.9), (-2.3, 0, .6)], "#dfe5ec"),      # aleta
    ([(-1.5, 0, .7), (-1.5, .8, 0), (-1.5, 0, -.4), (-1.5, -.8, 0)], "#40434a"),  # tobera
]
LIGHT = np.array([0.4, -0.3, 0.85]) / np.linalg.norm([0.4, -0.3, 0.85])


class App:
    FOV_F = 0.95 / np.tan(np.radians(30))        # escala de proyección (fov vertical 60°)

    def __init__(self, reader=None, mode="direct", inv=(1, 1, 1)):
        for k in list(plt.rcParams):               # libera atajos de teclado de matplotlib
            if k.startswith("keymap.") and k != "keymap.quit":
                plt.rcParams[k] = []
        self.reader, self.mode, self.inv = reader, mode, np.array(inv, float)
        self.att = Attitude() if reader else None
        self.R0 = None
        self.keys = set()
        self.t0 = time.perf_counter()
        self.reset()

        rng = np.random.default_rng(7)
        self.stars = rng.normal(size=(700, 3)); self.stars /= np.linalg.norm(self.stars, axis=1)[:, None]
        self.star_s = rng.uniform(0.4, 2.2, 700) ** 2
        self.L1, self.L2 = 300.0, 700.0
        self.dust = rng.uniform(0, self.L1, (1500, 3))
        self.ast = rng.uniform(0, self.L2, (45, 3))
        self.ast_r = rng.uniform(4, 16, 45)

        self.fig = plt.figure(figsize=(11, 6.15), facecolor="black")
        self.ax = self.fig.add_axes([0, 0, 1, 1], facecolor="#02030a")
        ax = self.ax
        ax.set_xlim(-1.7, 1.7); ax.set_ylim(-0.95, 0.95); ax.set_aspect("equal"); ax.axis("off")
        self.ppu = 6.15 * 72 / 1.9                  # puntos por unidad de pantalla (para tamaños)
        self.sc_stars = ax.scatter([], [], s=1, c="#cfd8ff", zorder=1, linewidths=0)
        self.sc_dust = ax.scatter([], [], s=1, c="#8fa0c8", zorder=2, linewidths=0)
        self.sc_back = ax.scatter([], [], c="#7d756c", edgecolors="#3d3832", linewidths=1.2, zorder=3)
        self.ship_pc = PolyCollection([], zorder=5, edgecolors="#0b0d12", linewidths=0.8)
        ax.add_collection(self.ship_pc)
        self.sc_front = ax.scatter([], [], c="#7d756c", edgecolors="#3d3832", linewidths=1.2, zorder=8)
        ax.plot([-0.03, 0.03], [0, 0], color="#59e08a", lw=1, zorder=9, alpha=.7)
        ax.plot([0, 0], [-0.03, 0.03], color="#59e08a", lw=1, zorder=9, alpha=.7)
        self.hud = ax.text(-1.66, 0.92, "", color="#59e08a", family="monospace", fontsize=12, va="top", zorder=10)
        self.msg = ax.text(0, -0.9, "", color="#ff6b6b", ha="center", fontsize=10, zorder=10)
        ax.text(1.66, 0.92, "W/S empuje · ESPACIO turbo · C centrar · R reiniciar", color="#7a8499", ha="right",
                va="top", fontsize=9, zorder=10)
        self.thr_bar = Rectangle((-1.62, -0.9), 0.05, 0.0, color="#59e08a", zorder=10)
        ax.add_patch(self.thr_bar)
        self.btn = Button(self.fig.add_axes([0.44, 0.012, 0.12, 0.05]), "Centrar (C)", color="#222", hovercolor="#444")
        self.btn.label.set_color("white")
        self.btn.on_clicked(lambda _e: self.center())
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("key_release_event", lambda e: self.keys.discard(e.key))

    # ----- estado
    def reset(self):
        self.pos = np.zeros(3)
        self.R = np.eye(3)
        self.Rc = np.eye(3)
        self.speed, self.throttle = 20.0, 0.35

    def center(self):
        if self.att is not None:
            self.att.recalibrate_bias()
            self.R0 = self.att.R.copy()
        self.R = np.eye(3) if self.mode == "direct" else self.R

    def on_key(self, e):
        self.keys.add(e.key)
        if e.key == "c":
            self.center()
        elif e.key == "r":
            self.reset()

    # ----- control
    def rates_from_keys(self):
        k = self.keys
        ax_ = (1.0 if "right" in k else 0) - (1.0 if "left" in k else 0)       # alabeo derecha +
        pitch = (1.0 if "up" in k else 0) - (1.0 if "down" in k else 0)        # nariz arriba +
        yaw = (1.0 if "a" in k else 0) - (1.0 if "d" in k else 0)              # izquierda +
        return np.array([2.0 * ax_, -1.4 * pitch, 1.0 * yaw])

    def device_rel(self):
        if self.R0 is None:
            return np.eye(3)
        Rr = self.R0.T @ self.att.R
        if not np.all(self.inv == 1):
            r, p, y = euler(Rr)
            Rr = from_euler(r * self.inv[0], p * self.inv[1], y * self.inv[2])
        return Rr

    def control(self, dt):
        if self.att is None:                                   # --sim: solo teclado
            self.R = self.R @ exp_skew(self.rates_from_keys() * dt)
            return
        while self.reader.q:
            row = self.reader.q.popleft()
            self.att.update(row[0], row[1:4], row[4:7] if len(row) >= 7 else None)
        if self.R0 is None and self.att.last is not None:
            self.R0 = self.att.R.copy()
        self.msg.set_text(f"Error de puerto: {self.reader.error}" if self.reader.error else
                          ("Esperando datos del dispositivo..." if self.att.last is None else ""))
        Rr = self.device_rel()
        if self.mode == "direct":
            self.R = Rr
        else:                                                  # joystick: la inclinación manda la velocidad de giro
            r, p, y = euler(Rr)
            cl = lambda v: float(np.clip(v / 0.6, -1, 1))
            w = np.array([2.0 * cl(r), -1.4 * cl(p), 1.0 * cl(y)])
            self.R = self.R @ exp_skew((w + self.rates_from_keys()) * dt)
        self.R = orthonormalize(self.R)

    # ----- cámara y dibujo
    def project(self, P, cam, right, up, fwd):
        rel = P - cam
        zc = rel @ fwd
        zs = np.where(zc > 0.2, zc, np.nan)
        return (rel @ right) / zs * self.FOV_F, (rel @ up) / zs * self.FOV_F, zc

    def tick(self, _=None):
        now = time.perf_counter()
        dt = min(now - self.t0, 0.1)
        self.t0 = now
        self.control(dt)
        k = self.keys
        if "w" in k: self.throttle = min(1.0, self.throttle + 0.6 * dt)
        if "s" in k: self.throttle = max(0.0, self.throttle - 0.6 * dt)
        target = (8 + 52 * self.throttle) * (2.2 if " " in k else 1.0)
        self.speed += (target - self.speed) * min(1.0, 1.5 * dt)
        self.pos = self.pos + self.R[:, 0] * self.speed * dt

        # cámara persecución con retraso suave (se siente la inercia en los giros)
        self.Rc = orthonormalize((1 - min(1, 7 * dt)) * self.Rc + min(1, 7 * dt) * self.R)
        cam = self.pos - self.Rc[:, 0] * 11 + self.Rc[:, 2] * 3.2
        fwd = self.pos + self.Rc[:, 0] * 30 - cam
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, self.Rc[:, 2]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)

        # estrellas lejanas (solo dirección)
        sx, sy, zc = self.project(self.stars, np.zeros(3), right, up, fwd)
        m = np.isfinite(sx) & (np.abs(sx) < 1.8) & (np.abs(sy) < 1.0)
        self.sc_stars.set_offsets(np.c_[sx[m], sy[m]]); self.sc_stars.set_sizes(self.star_s[m])

        # polvo cercano que se repite alrededor de la nave: da la sensación de velocidad
        P = self.pos + (((self.dust - self.pos) + self.L1 / 2) % self.L1 - self.L1 / 2)
        sx, sy, zc = self.project(P, cam, right, up, fwd)
        m = np.isfinite(sx) & (np.abs(sx) < 1.8) & (np.abs(sy) < 1.0) & (zc < 140)
        self.sc_dust.set_offsets(np.c_[sx[m], sy[m]]); self.sc_dust.set_sizes(np.clip(70 / zc[m], 0.8, 5) ** 2)

        # asteroides
        P = self.pos + (((self.ast - self.pos) + self.L2 / 2) % self.L2 - self.L2 / 2)
        sx, sy, zc = self.project(P, cam, right, up, fwd)
        dia = 2 * self.ast_r / np.where(zc > 0, zc, np.nan) * self.FOV_F
        m = np.isfinite(sx) & (np.abs(sx) < 2.2) & (np.abs(sy) < 1.3) & (zc < 400)
        size = np.clip(dia * self.ppu, 1, 900) ** 2
        ship_depth = float((self.pos - cam) @ fwd)
        back, front = m & (zc >= ship_depth), m & (zc < ship_depth)
        self.sc_back.set_offsets(np.c_[sx[back], sy[back]]); self.sc_back.set_sizes(size[back])
        self.sc_front.set_offsets(np.c_[sx[front], sy[front]]); self.sc_front.set_sizes(size[front])

        # nave
        faces = list(SHIP)
        tip = (-2.4 - 2.4 * self.throttle * (1.8 if " " in k else 1), 0, 0)
        base = [(-1.55, 0, .45), (-1.55, .5, 0), (-1.55, 0, -.3), (-1.55, -.5, 0)]
        for i in range(4):
            faces.append(([tip, base[i], base[(i + 1) % 4]], "#ffd54f" if i % 2 else "#ff7043"))
        polys, cols, depth = [], [], []
        for verts, color in faces:
            Pw = self.pos + (self.R @ np.asarray(verts, float).T).T
            x, y, z = self.project(Pw, cam, right, up, fwd)
            if np.isnan(x).any():
                continue
            n = np.cross(Pw[1] - Pw[0], Pw[2] - Pw[0])
            n /= (np.linalg.norm(n) + 1e-9)
            shade = 0.38 + 0.62 * abs(float(n @ LIGHT))
            c = np.array(to_rgb(color))
            cols.append(np.clip(c * (1.0 if color in ("#ffd54f", "#ff7043") else shade), 0, 1))
            polys.append(np.c_[x, y]); depth.append(z.mean())
        order = np.argsort(depth)[::-1]
        self.ship_pc.set_verts([polys[i] for i in order]); self.ship_pc.set_facecolor([cols[i] for i in order])

        r, p, y = np.degrees(euler(self.R))
        self.hud.set_text(f"VEL {self.speed * 3.6:6.0f} km/h\nCABEC {p:+6.1f}°\nALAB  {r:+6.1f}°\nRUMBO {y:+6.1f}°\n"
                          f"MODO  {'joystick' if self.mode == 'joystick' and self.att else ('teclado' if not self.att else 'directo')}")
        self.thr_bar.set_height(0.55 * self.throttle)


def main():
    ap = argparse.ArgumentParser(description="Nave espacial 3D con ESP32 + MPU6050")
    ap.add_argument("--port", help="puerto COM del ESP32 (Bluetooth)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--sim", action="store_true", help="sin hardware: se maneja con el teclado")
    ap.add_argument("--joystick", action="store_true", help="inclinar el dispositivo = girar a esa velocidad")
    ap.add_argument("--inv-pitch", action="store_true")
    ap.add_argument("--inv-roll", action="store_true")
    ap.add_argument("--inv-yaw", action="store_true")
    a = ap.parse_args()
    if not a.port and not a.sim:
        ap.print_help()
        return
    reader = None
    if a.port:
        reader = SerialReader(a.port, a.baud)
        reader.start()
    inv = (-1 if a.inv_roll else 1, -1 if a.inv_pitch else 1, -1 if a.inv_yaw else 1)
    app = App(reader, "joystick" if a.joystick else "direct", inv)
    app.anim = FuncAnimation(app.fig, app.tick, interval=33, cache_frame_data=False)
    plt.show()
    if reader:
        reader.stop = True


if __name__ == "__main__":
    main()
