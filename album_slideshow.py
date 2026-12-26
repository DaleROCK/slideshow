
import os, sys, math, random, subprocess, threading, time, glob
import numpy as np, cv2
from PIL import Image, ImageOps, ImageDraw, ImageFilter
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except Exception:
    pass

EXT = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp", ".tif", ".tiff")
RES = {"1280x720": (1280, 720), "1920x1080": (1920, 1080), "3840x2160": (3840, 2160)}

def base_dir():
    if getattr(sys, "frozen", False):
        d = os.path.dirname(sys.executable)
        for _ in range(3):
            d = os.path.dirname(d)
        return d
    return os.path.dirname(os.path.abspath(__file__))

def smooth(u):
    u = min(1.0, max(0.0, u))
    return 0.35 * u + 0.65 * (u * u * (3 - 2 * u))

def make_bg(W, H, style, rng):
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(0, 1, W)[None, :]
    if style == "light":
        base = np.array([226, 224, 218], np.float32)
        img = np.ones((H, W, 3), np.float32) * base
    elif style == "dark":
        img = np.ones((H, W, 3), np.float32) * np.array([24, 26, 32], np.float32)
        img *= (0.8 + 0.4 * (1 - y))[..., None]
    else:
        n = np.random.RandomState(rng.randint(0, 9999)).rand(1, W).astype(np.float32)
        n = cv2.GaussianBlur(np.repeat(n, 1, 0), (0, 0), 3)
        st = np.random.RandomState(5).rand(H, 1).astype(np.float32)
        st = cv2.GaussianBlur(st, (0, 0), 6)
        t = (st - st.min()) / (st.max() - st.min() + 1e-6)
        t = np.repeat(t, W, 1)
        img = np.stack([70 + 60 * t, 42 + 38 * t, 24 + 22 * t], -1)
    vig = 1 - 0.45 * (((x - .5) ** 2 + (y - .5) ** 2) * 2)
    img = img * vig[..., None]
    return np.clip(img, 0, 255).astype(np.float32)

class Geo:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.pw = int(W * 0.84)
        self.ph = int(self.pw * 2 / 3)
        self.b = max(6, int(self.pw * 0.012))
        self.m = int(self.pw * 0.07)
        self.sp = int(self.pw * 0.03)
        self.pageW = self.pw + 2 * self.m
        self.pageH = 3 * self.ph + 4 * self.m
        self.pad = int(self.pw * 0.05)
        self.cw = 2 * self.pageW + 2 * self.pad
        self.ch = self.pageH + 2 * self.pad
        self.zf = W * 0.9 / (self.pw + 2 * self.b)
        self.zo = min(W * 0.9 / (2 * self.pageW), H * 0.9 / self.pageH)
    def slot(self, i):
        col, row = i // 3, i % 3
        return (self.pad + col * self.pageW + self.m, self.pad + self.m + row * (self.ph + self.m))
    def center(self, i):
        x, y = self.slot(i)
        return (x + self.pw / 2, y + self.ph / 2)

def load_tile(path, g):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    im = ImageOps.fit(im, (g.pw, g.ph), Image.LANCZOS)
    w, h = g.pw + 2 * g.b + 2 * g.sp, g.ph + 2 * g.b + 2 * g.sp
    t = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sh = Image.new("L", (w, h), 0)
    ImageDraw.Draw(sh).rectangle([g.sp + 4, g.sp + 8, w - g.sp + 4, h - g.sp + 8], fill=150)
    sh = sh.filter(ImageFilter.GaussianBlur(g.sp / 2.2))
    t.paste((0, 0, 0, 255), (0, 0), sh)
    ImageDraw.Draw(t).rectangle([g.sp, g.sp, w - g.sp - 1, h - g.sp - 1], fill=(250, 250, 247, 255))
    t.alpha_composite(im.convert("RGBA"), (g.sp + g.b, g.sp + g.b))
    return t

def premult_levels(rgba, zmin):
    a = np.asarray(rgba, np.float32)
    a[..., :3] *= a[..., 3:4] / 255.0
    lv, s = [], 1.0
    cur = a
    while True:
        lv.append((s, cur))
        if s / 2 < zmin / 1.6 or min(cur.shape[:2]) < 64:
            break
        s /= 2
        cur = cv2.resize(cur, (max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return lv

class Layer:
    def __init__(self, rgba, origin, zmin):
        self.o = origin
        self.lv = premult_levels(rgba, zmin)
    def draw(self, out, cam, gain):
        if gain <= 0.003:
            return
        cx, cy, z = cam
        H, W = out.shape[:2]
        s, arr = self.lv[-1]
        for ss, aa in self.lv:
            if ss >= z:
                s, arr = ss, aa
        else:
            pass
        cand = [(ss, aa) for ss, aa in self.lv if ss >= z]
        s, arr = cand[-1] if cand else self.lv[0]
        k = z / s
        M = np.float32([[k, 0, (self.o[0] - cx) * z + W / 2], [0, k, (self.o[1] - cy) * z + H / 2]])
        w = cv2.warpAffine(arr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = (w[..., 3:4] / 255.0) * gain
        out *= (1 - a)
        out += w[..., :3] * gain

def build_spread(paths, shared, g, origin, zmin, cache):
    c = Image.new("RGBA", (g.cw, g.ch), (0, 0, 0, 0))
    sh = Image.new("L", (g.cw, g.ch), 0)
    d = ImageDraw.Draw(sh)
    for col in range(2):
        x0 = g.pad + col * g.pageW
        d.rectangle([x0 + 6, g.pad + 12, x0 + g.pageW + 6, g.pad + g.pageH + 12], fill=190)
    sh = sh.filter(ImageFilter.GaussianBlur(g.pad / 3))
    c.paste((0, 0, 0, 255), (0, 0), sh)
    d = ImageDraw.Draw(c)
    for col in range(2):
        x0 = g.pad + col * g.pageW
        d.rectangle([x0, g.pad, x0 + g.pageW - 1, g.pad + g.pageH - 1], fill=(240, 233, 218, 255))
    gut = np.zeros((g.ch, g.cw), np.float32)
    gx = g.pad + g.pageW
    xs = np.arange(g.cw)
    prof = np.exp(-((xs - gx) / (g.pageW * 0.12)) ** 2) * 90
    ov = np.zeros((g.ch, g.cw, 4), np.uint8)
    ov[g.pad:g.pad + g.pageH, :, 3] = prof[None, :].astype(np.uint8)
    ov[:, :g.pad, 3] = 0
    ov[:, g.cw - g.pad:, 3] = 0
    c.alpha_composite(Image.fromarray(ov))
    for i, p in enumerate(paths):
        t = cache(p)
        x, y = g.slot(i)
        c.alpha_composite(t, (x - g.b - g.sp, y - g.b - g.sp))
    return Layer(c, origin, zmin)

def plan(paths, g, hold, move, rng, shuffle, use_shared_all=True):
    P = list(paths)
    if shuffle:
        rng.shuffle(P)
    ptr = [0]
    def take(n):
        out = []
        for _ in range(n):
            if ptr[0] >= len(P):
                ptr[0] = 0
                if shuffle:
                    rng.shuffle(P)
            out.append(P[ptr[0]]); ptr[0] += 1
        return out
    n = len(P)
    ns = 1 + int(math.ceil(max(0, n - 6) / 5.0))
    spreads = []
    shared_slot = None
    for k in range(ns):
        sd = {"origin": (0.0, 0.0), "paths": [None] * 6, "shared": None, "order": []}
        if k == 0:
            sd["paths"] = take(6)
            order = list(range(6))
        else:
            prev = spreads[-1]
            s = prev["next_shared"]
            m = rng.choice([i for i in range(6) if i != s])
            px, py = prev["origin"]
            ax, ay = g.slot(s)
            bx, by = g.slot(m)
            sd["origin"] = (px + ax - bx, py + ay - by)
            sd["shared"] = m
            newp = take(5)
            j = 0
            for i in range(6):
                if i == m:
                    sd["paths"][i] = prev["paths"][s]
                else:
                    sd["paths"][i] = newp[j]; j += 1
            order = [i for i in range(6) if i != m]
        rng.shuffle(order)
        sd["order"] = order
        sd["next_shared"] = order[-1]
        spreads.append(sd)
    segs = []
    t = 0.0
    def wpos(k, i):
        cx, cy = g.center(i)
        o = spreads[k]["origin"]
        return (o[0] + cx, o[1] + cy)
    def ovpos(k):
        o = spreads[k]["origin"]
        return (o[0] + g.cw / 2, o[1] + g.ch / 2)
    cur = (*ovpos(0), g.zo)
    segs.append(dict(t0=0, t1=1.0, kind="hold", a=cur, b=cur, k=0, dip=0, drift=0))
    t = 1.0
    for k, sd in enumerate(spreads):
        if k > 0:
            prev_state = segs[-1]["b"]
            tgt = (*ovpos(k), g.zo)
            segs.append(dict(t0=t, t1=t + move * 1.3, kind="trans", a=prev_state, b=tgt, k=k - 1, dip=0, drift=0))
            t += move * 1.3
            cur = tgt
        for idx, i in enumerate(sd["order"]):
            x, y = wpos(k, i)
            tgt = (x, y, g.zf)
            segs.append(dict(t0=t, t1=t + move, kind="move", a=segs[-1]["b"], b=tgt, k=k, dip=0.0 if idx == 0 and k == 0 else 0.22, drift=0))
            t += move
            segs.append(dict(t0=t, t1=t + hold, kind="hold", a=tgt, b=tgt, k=k, dip=0, drift=0.05))
            t += hold
    k = len(spreads) - 1
    tgt = (*ovpos(k), g.zo)
    segs.append(dict(t0=t, t1=t + move * 1.3, kind="move", a=segs[-1]["b"], b=tgt, k=k, dip=0, drift=0))
    t += move * 1.3
    segs.append(dict(t0=t, t1=t + 1.5, kind="hold", a=tgt, b=tgt, k=k, dip=0, drift=0))
    t += 1.5
    return spreads, segs, t

def cam_at(seg, t):
    u = (t - seg["t0"]) / max(1e-6, seg["t1"] - seg["t0"])
    u = min(1, max(0, u))
    if seg["kind"] == "hold":
        x, y, z = seg["a"]
        return (x, y, z * (1 + seg["drift"] * u))
    e = smooth(u)
    ax, ay, az = seg["a"]; bx, by, bz = seg["b"]
    lz = math.log(az) + (math.log(bz) - math.log(az)) * e - seg["dip"] * math.sin(math.pi * e)
    return (ax + (bx - ax) * e, ay + (by - ay) * e, math.exp(lz))

def render(folder, outdir, res, fps, hold, move, bgstyle, shuffle, seed, music, progress, log):
    paths = sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(EXT))
    if len(paths) < 2:
        raise RuntimeError("В папке нужно минимум 2 фото")
    W, H = RES[res]
    rng = random.Random(seed if seed else None)
    g = Geo(W, H)
    spreads, segs, total = plan(paths, g, hold, move, rng, shuffle)
    nframes = int(total * fps)
    log("Фото: %d, разворотов: %d, длина: %.1f с, кадров: %d" % (len(paths), len(spreads), total, nframes))
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ff = "ffmpeg"
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "slideshow_%s.mp4" % time.strftime("%Y%m%d_%H%M%S"))
    cmd = [ff, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H), "-r", str(fps), "-i", "-"]
    if music:
        cmd += ["-i", music, "-map", "0:v", "-map", "1:a", "-shortest", "-c:a", "aac", "-b:a", "192k",
                "-af", "afade=t=out:st=%.2f:d=2" % max(0, total - 2)]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    bg = make_bg(W, H, bgstyle, rng)
    tiles = {}
    def cache(p):
        if p not in tiles:
            tiles[p] = load_tile(p, g)
        return tiles[p]
    layers = {}
    zmin = g.zo
    def get_layer(k):
        if k not in layers:
            sd = spreads[k]
            layers[k] = build_spread(sd["paths"], sd["shared"], g, sd["origin"], zmin, cache)
            for old in [x for x in layers if x < k - 1]:
                del layers[old]
        return layers[k]
    si = 0
    for f in range(nframes):
        t = f / fps
        while si < len(segs) - 1 and t >= segs[si]["t1"]:
            si += 1
        seg = segs[si]
        cam = cam_at(seg, t)
        frame = bg.copy()
        k = seg["k"]
        if seg["kind"] == "trans":
            u = (t - seg["t0"]) / (seg["t1"] - seg["t0"])
            a = smooth(min(1, u * 1.5))
            A, B = get_layer(k), get_layer(k + 1)
            A.draw(frame, cam, 1 - a)
            B.draw(frame, cam, a)
            s = spreads[k]["next_shared"]
            ax, ay = g.slot(s)
            o = spreads[k]["origin"]
            tl = Layer(cache(spreads[k]["paths"][s]), (o[0] + ax - g.b - g.sp, o[1] + ay - g.b - g.sp), zmin)
            tl.draw(frame, cam, 1.0)
        else:
            get_layer(k).draw(frame, cam, 1.0)
        proc.stdin.write(np.clip(frame, 0, 255).astype(np.uint8)[..., ::-1].tobytes())
        if f % 5 == 0:
            progress(f / nframes)
    proc.stdin.close(); proc.wait()
    progress(1.0)
    log("Готово: " + out)
    return out

def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    r = tk.Tk(); r.title("Photo Album Zoom Slideshow")
    B = base_dir()
    for n in ("Фото", "Результат"):
        try: os.makedirs(os.path.join(B, n), exist_ok=True)
        except Exception: pass
    v = dict(folder=tk.StringVar(value=os.path.join(B, "Фото")), out=tk.StringVar(value=os.path.join(B, "Результат")),
             res=tk.StringVar(value="1920x1080"), fps=tk.StringVar(value="30"),
             hold=tk.DoubleVar(value=1.5), move=tk.DoubleVar(value=1.6), bg=tk.StringVar(value="wood"),
             shuffle=tk.BooleanVar(value=True), seed=tk.StringVar(value=""), music=tk.StringVar())
    def row(i, label, w):
        ttk.Label(r, text=label).grid(row=i, column=0, sticky="w", padx=8, pady=4); w.grid(row=i, column=1, sticky="we", padx=8)
    def pick(var, d=True):
        p = filedialog.askdirectory() if d else filedialog.askopenfilename()
        if p: var.set(p)
    f1 = ttk.Frame(r); ttk.Entry(f1, textvariable=v["folder"], width=40).pack(side="left"); ttk.Button(f1, text="Выбрать", command=lambda: pick(v["folder"])).pack(side="left")
    row(0, "Папка с фото", f1)
    f2 = ttk.Frame(r); ttk.Entry(f2, textvariable=v["out"], width=40).pack(side="left"); ttk.Button(f2, text="Выбрать", command=lambda: pick(v["out"])).pack(side="left")
    row(1, "Куда сохранить", f2)
    row(2, "Разрешение", ttk.Combobox(r, textvariable=v["res"], values=list(RES), state="readonly"))
    row(3, "FPS", ttk.Combobox(r, textvariable=v["fps"], values=["24", "30", "60"], state="readonly"))
    row(4, "Пауза на фото, сек", ttk.Spinbox(r, from_=0.2, to=10, increment=0.1, textvariable=v["hold"]))
    row(5, "Переезд между фото, сек", ttk.Spinbox(r, from_=0.5, to=6, increment=0.1, textvariable=v["move"]))
    row(6, "Фон", ttk.Combobox(r, textvariable=v["bg"], values=["wood", "dark", "light"], state="readonly"))
    row(7, "Случайный порядок", ttk.Checkbutton(r, variable=v["shuffle"]))
    row(8, "Seed (пусто = каждый раз новый)", ttk.Entry(r, textvariable=v["seed"]))
    f3 = ttk.Frame(r); ttk.Entry(f3, textvariable=v["music"], width=40).pack(side="left"); ttk.Button(f3, text="Файл", command=lambda: pick(v["music"], False)).pack(side="left")
    row(9, "Музыка (необязательно)", f3)
    pb = ttk.Progressbar(r, maximum=1.0); pb.grid(row=10, column=0, columnspan=2, sticky="we", padx=8, pady=6)
    st = tk.StringVar(value="Готов"); ttk.Label(r, textvariable=st).grid(row=11, column=0, columnspan=2, padx=8)
    btn = ttk.Button(r, text="Генерировать")
    btn.grid(row=12, column=0, columnspan=2, pady=10)
    def work():
        try:
            seed = int(v["seed"].get()) if v["seed"].get().strip() else None
            render(v["folder"].get(), v["out"].get(), v["res"].get(), int(v["fps"].get()), float(v["hold"].get()), float(v["move"].get()),
                   v["bg"].get(), v["shuffle"].get(), seed, v["music"].get() or None,
                   lambda x: r.after(0, pb.configure, {"value": x}), lambda s: r.after(0, st.set, s))
        except Exception as e:
            r.after(0, messagebox.showerror, "Ошибка", str(e)); r.after(0, st.set, "Ошибка")
        finally:
            r.after(0, btn.state, ["!disabled"])
    def go():
        if not v["folder"].get(): messagebox.showwarning("", "Выбери папку с фото"); return
        btn.state(["disabled"]); st.set("Генерация..."); threading.Thread(target=work, daemon=True).start()
    btn.configure(command=go)
    r.mainloop()

if __name__ == "__main__":
    gui()
