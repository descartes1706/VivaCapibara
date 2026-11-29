#!/usr/bin/env python3
"""
carrito.py - Grabación, análisis y simulación de un carrito con ESP32 + MMA8452Q (+ MPU6050 opcional)

Uso:
  python carrito.py --sim                    # simula una pista y compara contra la trayectoria real
  python carrito.py --port COM5              # graba en vivo por Bluetooth (puerto COM del ESP32)
  python carrito.py --csv datos.csv          # re-analiza una grabación (t_us,ax,ay,az[,gx,gy,gz])
Opciones: --accel-only (ignora el gyro), --no-end-still (no asumir carrito quieto al final),
          --no-replay (no abrir la reproducción animada), --no-zupt (no congelar la posición en reposo)
En vivo: pulsa "Calibrar" con el carrito QUIETO (3 s). Calibra el giroscopio y pone la posición en cero.
Tras el resumen se abre la REPRODUCCIÓN: play/pausa, barra de tiempo y velocidad x0.25 a x4.

Convención de ejes (cuerpo): x = adelante, y = izquierda, z = arriba. ax,ay,az en g; gx,gy,gz en °/s.
IMPORTANTE: el carrito debe estar QUIETO el primer segundo (calibración) y, de preferencia,
también el último (corrige la deriva de velocidad).

Dependencias: pip install numpy matplotlib pyserial
"""
import argparse, csv, threading, time
import numpy as np
import matplotlib.pyplot as plt

G = 9.80665
FS = 100.0


# --------------------------------------------------------------------------- simulación
def simulate(T=16.0, fs=FS, seed=1):
    """Pista sintética con arranque, curvas, rampa y frenado. Devuelve datos tipo sensor + verdad."""
    rng = np.random.default_rng(seed)
    dt = 1 / fs
    t = np.arange(0, T, dt)
    kp = lambda xs, ys: np.interp(t, xs, ys)

    a_fwd = kp([0, 1, 1.1, 3, 3.1, 11, 11.1, 12.7, 12.8, T], [0, 0, .8, .8, 0, 0, -1, -1, 0, 0])
    psidot = kp([0, 3.5, 3.6, 6, 6.1, 8.5, 8.6, 10.5, 10.6, T], [0, 0, .5, .5, 0, 0, -.4, -.4, 0, 0])
    theta = np.deg2rad(kp([0, 6.5, 7.5, 8.5, 9.5, T], [0, 0, 10, 10, 0, 0]))  # pitch (nariz arriba +)

    v = np.maximum(np.cumsum(a_fwd) * dt, 0)
    dvdt = a_fwd * (v > 0)
    psi = np.cumsum(psidot) * dt
    thdot = np.gradient(theta, dt)
    truth = np.c_[np.cumsum(v * np.cos(theta) * np.cos(psi)) * dt,
                  np.cumsum(v * np.cos(theta) * np.sin(psi)) * dt,
                  np.cumsum(v * np.sin(theta)) * dt]

    # fuerza específica en el cuerpo (lo que mide el acelerómetro), en g
    ax = (dvdt + G * np.sin(theta)) / G
    ay = (v * psidot * np.cos(theta)) / G
    az = (v * thdot + G * np.cos(theta)) / G
    vib = .002 + .012 * np.minimum(v / 1.5, 1)[:, None]          # vibración de ruedas al rodar
    acc = np.c_[ax, ay, az] + [.01, -.008, .012] + rng.normal(0, 1, (len(t), 3)) * vib
    # velocidad angular en el cuerpo (°/s): pitch-down beta = -theta
    gyro = np.rad2deg(np.c_[psidot * np.sin(theta), -thdot, psidot * np.cos(theta)])
    gyro += [.3, -.2, .25] + rng.normal(0, .1, (len(t), 3))
    return t, acc, gyro, truth


# --------------------------------------------------------------------------- análisis
def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def process(t, acc, gyro=None, end_still=True, k0=80, zupt=True):
    """Devuelve dict con pitch, roll, yaw [rad], v [m/s], pos [m] (N,3), alin [m/s²]."""
    t = np.asarray(t, float)
    n = len(t)
    dt = np.clip(np.diff(t, prepend=t[0] - 1 / FS), 1e-3, 0.1)
    k0 = int(min(max(k0, 10), n))  # muestras iniciales con el carrito quieto (calibración)
    if gyro is not None:
        return _process_imu(dt, acc, gyro, k0, end_still, zupt=zupt)
    return _process_accel(dt, acc, k0, end_still, zupt=zupt)


def _roll_mean(x, w=25):
    xp = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")  # repite los bordes para no sesgar el inicio y el final
    return np.convolve(xp, np.ones(w) / w, mode="valid")


def _roll_std(x, w=25):
    m = _roll_mean(x, w)
    return np.sqrt(np.maximum(_roll_mean(x * x, w) - m * m, 0))


def _still_mask(aw, gyro_dps, acc, zupt, a_thr=0.4, w_thr=1.5, vib_thr=0.015):
    """True donde el carrito está quieto: casi sin giro, sin vibración y sin aceleración (ventana de ~0.25 s).
    a_thr [m/s²] es holgado a propósito, porque el sesgo del acelerómetro deja un residuo en aw."""
    n = len(aw)
    if not zupt:
        return np.zeros(n, bool)
    am = _roll_mean(np.linalg.norm(aw, axis=1))
    wm = _roll_mean(np.linalg.norm(gyro_dps, axis=1)) if gyro_dps is not None else np.zeros(n)
    vib = np.sqrt(sum(_roll_std(acc[:, k]) ** 2 for k in range(3)))  # ruido/vibración de las ruedas [g]
    return (am < a_thr) & (wm < w_thr) & (vib < vib_thr)


def _velocity(aw, dt, k0, still, end_still):
    """Integra la aceleración. Cuando el carrito está quieto fuerza v=0: así no hay deriva en reposo."""
    n = len(dt)
    v = np.zeros_like(aw)
    cur = np.zeros(aw.shape[1])
    for i in range(n):
        if i < k0:
            cur[:] = 0
        else:
            cur = cur + aw[i] * dt[i]
            if still[i]:
                cur[:] = 0
        v[i] = cur
    if end_still:  # solo si no se usa ZUPT: supone velocidad 0 al final
        v -= np.linspace(0, 1, n)[:, None] * v[-1]
    return v


def _process_imu(dt, acc, gyro, k0, end_still, zupt=True, kp=0.03):
    n = len(dt)
    w = np.deg2rad(gyro - gyro[:k0].mean(axis=0))      # quita el sesgo del gyro
    a0 = acc[:k0].mean(axis=0)
    g0 = np.linalg.norm(a0)
    u = a0 / g0                                         # "arriba" medido en el cuerpo
    q = np.array([1 + u[2], u[1], -u[0], 0.0])          # rotación mínima de u hacia +z
    q /= np.linalg.norm(q)
    Rs = np.zeros((n, 3, 3))
    for i in range(n):                                  # filtro Mahony
        q0, q1, q2, q3 = q
        up = np.array([2 * (q1 * q3 - q0 * q2), 2 * (q0 * q1 + q2 * q3), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3])
        wc = w[i].copy()
        nrm = np.linalg.norm(acc[i])
        if 0.8 < nrm < 1.2:
            wc += kp * np.cross(acc[i] / nrm, up)
        dq = 0.5 * np.array([-q1 * wc[0] - q2 * wc[1] - q3 * wc[2],
                             q0 * wc[0] + q2 * wc[2] - q3 * wc[1],
                             q0 * wc[1] - q1 * wc[2] + q3 * wc[0],
                             q0 * wc[2] + q1 * wc[1] - q2 * wc[0]])
        q = q + dq * dt[i]
        q /= np.linalg.norm(q)
        Rs[i] = quat_to_R(q)
    aw = (np.einsum('nij,nj->ni', Rs, acc) - [0, 0, g0]) * G   # aceleración lineal en el mundo
    still = _still_mask(aw, gyro - gyro[:k0].mean(axis=0), acc, zupt)
    v = _velocity(aw, dt, k0, still, end_still and not zupt)
    pos = np.cumsum(v * dt[:, None], axis=0)
    return dict(pitch=np.arcsin(np.clip(Rs[:, 2, 0], -1, 1)), roll=np.arctan2(Rs[:, 2, 1], Rs[:, 2, 2]),
                yaw=np.arctan2(Rs[:, 1, 0], Rs[:, 0, 0]), v=np.linalg.norm(v, axis=1), pos=pos, alin=aw, still=still)


def _process_accel(dt, acc, k0, end_still, zupt=True, tau=2.5, v_min=0.2):
    """Solo acelerómetro: modelo 'carrito sobre rieles' (avanza por su eje x). Aproximado."""
    n = len(dt)
    g = acc[:k0].mean(axis=0).copy()
    ge = np.zeros((n, 3))
    for i in range(n):
        g += dt[i] / (tau + dt[i]) * (acc[i] - g)
        ge[i] = g
    alin = (acc - ge) * G
    alin[:k0] = 0
    still = _still_mask(alin, None, acc, zupt)
    v = _velocity(alin[:, :1], dt, k0, still, end_still and not zupt)[:, 0]
    v = np.maximum(v, 0)
    pitch = np.arctan2(ge[:, 0], np.hypot(ge[:, 1], ge[:, 2]))
    roll = np.arctan2(ge[:, 1], ge[:, 2])
    psidot = np.where(v > v_min, alin[:, 1] / np.maximum(v, v_min), 0.0)  # a_lateral = v * dψ/dt
    yaw = np.cumsum(psidot * dt)
    vh = v * np.cos(pitch)
    pos = np.c_[np.cumsum(vh * np.cos(yaw) * dt), np.cumsum(vh * np.sin(yaw) * dt), np.cumsum(v * np.sin(pitch) * dt)]
    return dict(pitch=pitch, roll=roll, yaw=yaw, v=v, pos=pos, alin=alin, still=still)


# --------------------------------------------------------------------------- gráficas / guardado
def show(t, acc, res, truth=None, title="Resultado"):
    fig = plt.figure(figsize=(12, 8))
    fig.suptitle(title)
    a1 = fig.add_subplot(2, 2, 1)
    a1.plot(t, acc, lw=1.8)
    a1.legend(["ax", "ay", "az"]); a1.set_ylabel("g"); a1.set_xlabel("t [s]"); a1.set_title("Aceleración medida")
    a2 = fig.add_subplot(2, 2, 2)
    for k in ("pitch", "roll", "yaw"):
        a2.plot(t, np.rad2deg(res[k]), lw=1.8, label=k)
    a2.legend(); a2.set_ylabel("grados"); a2.set_xlabel("t [s]"); a2.set_title("Inclinación y rumbo")
    a3 = fig.add_subplot(2, 2, 3)
    p = res["pos"]
    a3.plot(p[:, 0], p[:, 1], lw=2, label="estimada")
    if truth is not None:
        a3.plot(truth[:, 0], truth[:, 1], "--", label="real (sim)")
    a3.set_aspect("equal"); a3.legend(); a3.set_xlabel("x [m]"); a3.set_ylabel("y [m]"); a3.set_title("Vista superior")
    a4 = fig.add_subplot(2, 2, 4, projection="3d")
    a4.plot(p[:, 0], p[:, 1], p[:, 2], lw=2, label="estimada")
    if truth is not None:
        a4.plot(truth[:, 0], truth[:, 1], truth[:, 2], "--", label="real (sim)")
    a4.set_xlabel("x"); a4.set_ylabel("y"); a4.set_zlabel("z"); a4.set_title("Trayectoria 3D")
    fig.tight_layout()
    fig.savefig("carrito_resultado.png", dpi=110)
    print("Gráfica guardada en carrito_resultado.png")
    plt.show()


def replay(t, acc, res, truth=None, title="Grabación"):
    """Reproducción animada: el carrito recorre la trayectoria en el tiempo (play/pausa, barra, velocidad)."""
    from matplotlib.widgets import Slider, Button
    from matplotlib.animation import FuncAnimation
    p = res["pos"]
    n = len(t)
    fig = plt.figure(figsize=(13, 7.5))
    fig.suptitle(title + " - reproducción")
    a3 = fig.add_axes([0.02, 0.20, 0.48, 0.72], projection="3d")
    at = fig.add_axes([0.58, 0.57, 0.38, 0.33])
    ax_t = fig.add_axes([0.58, 0.22, 0.38, 0.25])

    # límites con la misma escala en los tres ejes (el eje z se amplía solo si la pista es casi plana)
    lo, hi = p.min(axis=0) - 0.2, p.max(axis=0) + 0.2
    rng = np.maximum(hi - lo, 0.3 * (hi - lo)[:2].max())
    ctr = (lo + hi) / 2
    a3.set_xlim(ctr[0] - rng[0] / 2, ctr[0] + rng[0] / 2)
    a3.set_ylim(ctr[1] - rng[1] / 2, ctr[1] + rng[1] / 2)
    a3.set_zlim(ctr[2] - rng[2] / 2, ctr[2] + rng[2] / 2)
    a3.set_box_aspect(rng)
    a3.set_xlabel("x [m]"); a3.set_ylabel("y [m]"); a3.set_zlabel("z [m]")
    a3.plot(p[:, 0], p[:, 1], p[:, 2], color="0.8", lw=1)
    if truth is not None:
        a3.plot(truth[:, 0], truth[:, 1], truth[:, 2], "--", color="0.6", lw=1, label="real (sim)")
        a3.legend(loc="upper left")
    trail3, = a3.plot([], [], [], color="C0", lw=2.5)
    head3, = a3.plot([], [], [], color="C3", lw=2.5)
    dot3, = a3.plot([], [], [], "o", color="C3", ms=9)

    at.plot(p[:, 0], p[:, 1], color="0.8", lw=1)
    if truth is not None:
        at.plot(truth[:, 0], truth[:, 1], "--", color="0.6", lw=1)
    trail2, = at.plot([], [], color="C0", lw=2.5)
    dot2, = at.plot([], [], "o", color="C3", ms=8)
    at.set_aspect("equal"); at.set_title("Vista superior"); at.set_xlabel("x [m]"); at.set_ylabel("y [m]")
    at.margins(0.1)

    for k, nm in enumerate(("x", "y", "z")):
        ax_t.plot(t, p[:, k], lw=1.6, label=nm)
    ax_t.legend(loc="upper left"); ax_t.set_xlabel("t [s]"); ax_t.set_ylabel("posición [m]")
    ax_t.set_title("Posición vs tiempo")
    cursor = ax_t.axvline(0, color="k", lw=1)

    info = fig.text(0.03, 0.13, "", family="monospace", fontsize=10)
    L = 0.07 * rng[:2].max()
    st = dict(t=0.0, play=True, speed=1.0)
    busy = [False]  # evita que mover la barra desde el código dispare su propio callback

    sl = Slider(fig.add_axes([0.10, 0.05, 0.55, 0.03]), "t [s]", 0, float(t[-1]), valinit=0)
    b_play = Button(fig.add_axes([0.70, 0.04, 0.07, 0.05]), "Pausa")
    b_spd = Button(fig.add_axes([0.79, 0.04, 0.09, 0.05]), "Vel x1")
    speeds = [0.25, 0.5, 1, 2, 4]

    def draw(tt):
        i = int(min(np.searchsorted(t, tt), n - 1))
        x, y, z = p[i]
        trail3.set_data_3d(p[:i + 1, 0], p[:i + 1, 1], p[:i + 1, 2])
        dot3.set_data_3d([x], [y], [z])
        pi, ya = res["pitch"][i], res["yaw"][i]
        d = np.array([np.cos(pi) * np.cos(ya), np.cos(pi) * np.sin(ya), np.sin(pi)]) * L
        head3.set_data_3d([x, x + d[0]], [y, y + d[1]], [z, z + d[2]])
        trail2.set_data(p[:i + 1, 0], p[:i + 1, 1])
        dot2.set_data([x], [y])
        cursor.set_xdata([t[i], t[i]])
        info.set_text(f"t={t[i]:6.2f} s  v={res['v'][i]:5.2f} m/s  pitch={np.rad2deg(pi):6.1f}°  "
                      f"roll={np.rad2deg(res['roll'][i]):6.1f}°  yaw={np.rad2deg(ya):6.1f}°  "
                      f"pos=({x:5.2f}, {y:5.2f}, {z:5.2f}) m  |a|={np.linalg.norm(acc[i]):.2f} g")
        busy[0] = True
        sl.set_val(tt)
        busy[0] = False

    def step(_):
        if st["play"]:
            st["t"] += 0.04 * st["speed"]
            if st["t"] >= t[-1]:
                st["t"], st["play"] = float(t[-1]), False
                b_play.label.set_text("Reiniciar")
        draw(st["t"])

    def on_slider(v):
        if busy[0] or not sl.drag_active:  # solo reacciona cuando el usuario mueve la barra
            return
        st["t"], st["play"] = float(v), False
        b_play.label.set_text("Play")
        draw(st["t"])

    def on_play(_):
        if st["t"] >= t[-1] - 1e-6:
            st["t"] = 0.0
        st["play"] = not st["play"]
        b_play.label.set_text("Pausa" if st["play"] else "Play")

    def on_speed(_):
        st["speed"] = speeds[(speeds.index(st["speed"]) + 1) % len(speeds)] if st["speed"] in speeds else 1
        b_spd.label.set_text(f"Vel x{st['speed']:g}")

    sl.on_changed(on_slider); b_play.on_clicked(on_play); b_spd.on_clicked(on_speed)
    fig._anim = FuncAnimation(fig, step, interval=40, cache_frame_data=False)
    fig._widgets = (sl, b_play, b_spd)
    draw(0.0)
    plt.show()
    return fig


def save_results(path, t, acc, res):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "ax_g", "ay_g", "az_g", "pitch_deg", "roll_deg", "yaw_deg", "v_ms", "x_m", "y_m", "z_m"])
        for i in range(len(t)):
            w.writerow([f"{t[i]:.4f}", *[f"{x:.4f}" for x in acc[i]],
                        f"{np.rad2deg(res['pitch'][i]):.3f}", f"{np.rad2deg(res['roll'][i]):.3f}",
                        f"{np.rad2deg(res['yaw'][i]):.3f}", f"{res['v'][i]:.4f}",
                        *[f"{x:.4f}" for x in res['pos'][i]]])
    print("Resultados guardados en", path)


def load_csv(path, accel_only=False):
    d = np.genfromtxt(path, delimiter=",", skip_header=1)
    t = (d[:, 0] - d[0, 0]) / 1e6
    acc = d[:, 1:4]
    gyro = d[:, 4:7] if d.shape[1] >= 7 and not accel_only else None
    return t, acc, gyro


# --------------------------------------------------------------------------- Bluetooth en vivo
class Reader(threading.Thread):
    def __init__(self, port, baud, path):
        super().__init__(daemon=True)
        self.port, self.baud, self.path = port, baud, path
        self.rows, self.stop, self.error = [], False, None

    def run(self):
        try:
            import serial
            with serial.Serial(self.port, self.baud, timeout=1) as s, open(self.path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t_us", "ax", "ay", "az", "gx", "gy", "gz"])
                while not self.stop:
                    p = s.readline().decode(errors="ignore").strip().split(",")
                    if len(p) not in (4, 7):
                        continue
                    try:
                        vals = [float(x) for x in p]
                    except ValueError:
                        continue
                    w.writerow(vals)
                    self.rows.append(vals)
                    if len(self.rows) % 100 == 0:
                        f.flush()
        except Exception as e:  # puerto ocupado, no emparejado, etc.
            self.error = e


def live(port, baud, out, accel_only, end_still, do_replay=True, zupt=True):
    from matplotlib.widgets import Button
    rd = Reader(port, baud, out)
    rd.start()
    plt.ion()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.2))
    fig.subplots_adjust(bottom=0.24)
    lines = [a1.plot([], [], lw=1.5, label=l)[0] for l in ("ax", "ay", "az")]
    a1.legend(); a1.set_xlabel("t [s]"); a1.set_ylabel("g")
    path, = a2.plot([], [], lw=2)
    a2.set_aspect("equal"); a2.set_xlabel("x [m]"); a2.set_ylabel("y [m]")
    status = fig.text(0.03, 0.13, "Sin calibrar: deja el carrito QUIETO y pulsa Calibrar", fontsize=11)
    cal = dict(state="none", i0=0, i1=0)

    def start_cal(_):
        cal.update(state="running", i0=len(rd.rows))
        status.set_text("Calibrando 3 s... no muevas el carrito")

    btn = Button(fig.add_axes([0.38, 0.03, 0.24, 0.08]), "Calibrar (3 s)")
    btn.on_clicked(start_cal)
    fig._btn = btn
    print("Grabando... pulsa Calibrar con el carrito quieto; cierra la ventana para terminar. CSV:", out)

    while plt.fignum_exists(fig.number) and rd.error is None:
        d = np.array(list(rd.rows)) if len(rd.rows) > 50 else None
        if d is not None:
            gy_all = d[:, 4:7] if d.shape[1] >= 7 and not accel_only else None
            t_all = (d[:, 0] - d[0, 0]) / 1e6
            if cal["state"] == "running" and cal["i0"] < len(d) - 1 and t_all[-1] - t_all[cal["i0"]] >= 3.0:
                seg = slice(cal["i0"], len(d))
                moved = d[seg, 1:4].std(axis=0).max() > 0.02 or (gy_all is not None and gy_all[seg].std(axis=0).max() > 3)
                if moved:
                    cal["state"] = "none"
                    status.set_text("Calibración fallida: el carrito se movió. Déjalo quieto y vuelve a pulsar Calibrar")
                else:
                    cal.update(state="done", i1=len(d))
                    gb = gy_all[seg].mean(axis=0) if gy_all is not None else np.zeros(3)
                    status.set_text(f"Calibrado. Posición en cero. Sesgo gyro = {gb[0]:.2f}, {gb[1]:.2f}, {gb[2]:.2f} °/s")
            s0 = cal["i0"] if cal["state"] == "done" else 0
            k0 = cal["i1"] - cal["i0"] if cal["state"] == "done" else 80
            dd = d[s0:]
            t = (dd[:, 0] - dd[0, 0]) / 1e6
            gyro = dd[:, 4:7] if dd.shape[1] >= 7 and not accel_only else None
            res = process(t, dd[:, 1:4], gyro, False, k0, zupt)
            m = t > t[-1] - 10
            for k, ln in enumerate(lines):
                ln.set_data(t[m], dd[m, 1 + k])
            path.set_data(res["pos"][:, 0], res["pos"][:, 1])
            for a in (a1, a2):
                a.relim(); a.autoscale_view()
        plt.pause(0.5)
    rd.stop = True
    if rd.error:
        print("Error de puerto serie:", rd.error)
    time.sleep(0.3)
    if len(rd.rows) > 50:
        d = np.array(rd.rows)
        s0 = cal["i0"] if cal["state"] == "done" else 0
        k0 = cal["i1"] - cal["i0"] if cal["state"] == "done" else 80
        d = d[s0:]
        t = (d[:, 0] - d[0, 0]) / 1e6
        acc = d[:, 1:4]
        gyro = d[:, 4:7] if d.shape[1] >= 7 and not accel_only else None
        res = process(t, acc, gyro, end_still, k0, zupt)
        save_results(out.replace(".csv", "_resultado.csv"), t, acc, res)
        plt.close("all"); plt.ioff()
        show(t, acc, res, title="Grabación " + out)
        if do_replay:
            replay(t, acc, res, title="Grabación " + out)


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv")
    ap.add_argument("--out", default=time.strftime("carrito_%Y%m%d_%H%M%S.csv"))
    ap.add_argument("--accel-only", action="store_true")
    ap.add_argument("--no-end-still", action="store_true")
    ap.add_argument("--no-zupt", action="store_true", help="no congelar la posición cuando el carrito está quieto")
    ap.add_argument("--cal-seconds", type=float, default=0.8, help="segundos iniciales quietos para calibrar (sim/csv)")
    ap.add_argument("--no-replay", action="store_true", help="no abrir la reproducción animada")
    a = ap.parse_args()
    es = not a.no_end_still
    kw = dict(end_still=es, k0=int(a.cal_seconds * FS), zupt=not a.no_zupt)

    if a.sim:
        t, acc, gyro, truth = simulate()
        for name, g in (("con gyro (MPU6050)", gyro), ("solo MMA8452", None)):
            res = process(t, acc, g, **kw)
            err = np.linalg.norm(res["pos"][-1] - truth[-1])
            print(f"{name}: error de posición final = {err:.2f} m (recorrido real ≈ {np.linalg.norm(np.diff(truth, axis=0), axis=1).sum():.1f} m)")
        res = process(t, acc, None if a.accel_only else gyro, **kw)
        ttl = "Simulación (" + ("solo acelerómetro" if a.accel_only else "con gyro") + ")"
        show(t, acc, res, truth, ttl)
        if not a.no_replay:
            replay(t, acc, res, truth, ttl)
    elif a.csv:
        t, acc, gyro = load_csv(a.csv, a.accel_only)
        res = process(t, acc, gyro, **kw)
        save_results(a.csv.replace(".csv", "_resultado.csv"), t, acc, res)
        show(t, acc, res, title=a.csv)
        if not a.no_replay:
            replay(t, acc, res, title=a.csv)
    elif a.port:
        live(a.port, a.baud, a.out, a.accel_only, es, not a.no_replay, not a.no_zupt)
    else:
        ap.print_help()
