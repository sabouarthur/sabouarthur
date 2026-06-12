from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import os
import socket
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import qrcode
import requests
import tkinter as tk
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont, ImageGrab, ImageOps, ImageTk

try:
    import numpy as np
except ImportError:
    np = None

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    from rembg import new_session, remove as rembg_remove
except ImportError:
    new_session = None
    rembg_remove = None

try:
    from ants_image_enhance import enhance_image_advanced
except ImportError:
    enhance_image_advanced = None

load_dotenv()

API_KEY  = os.getenv("EPHOTO_API_KEY", "").strip()
API_BASE = "https://api.ephoto.io/v1"

APP_DIR        = Path(__file__).parent.resolve()
ANTS_GUIDE     = APP_DIR / "ants_guide.jpg"
TEMPLATE_PATH  = APP_DIR / "ANTS Template Ephoto V3 RVB Cadre.jpg"
BG_MODEL_NAME  = "birefnet-general-lite"
BG_MODEL_PATH  = APP_DIR / f"{BG_MODEL_NAME}.onnx"

PHOTO_W = 480
PHOTO_H = 620
PHONE_PORT = 8766
SETTINGS_PATH = APP_DIR / "settings.json"

CFG_DEFAULTS = {
    "api_key":           "",
    "api_base":          "https://api.ephoto.io/v1",
    "phone_port":        8766,
    "bg_gray_r":         210,
    "bg_gray_g":         210,
    "bg_gray_b":         210,
    "clahe_intensity":   0.30,
    "matte_amount":      1.625,
    "bg_model":          "birefnet-general-lite",
    "guide_face_height": 0.75,
    "guide_face_aspect": 0.74,
    "guide_eye_top":     0.385,
    "guide_eye_bot":     0.475,
    "ai_zoom_max":       2.5,
    "auto_zoom_max":     2.15,
    "ai_head_top":       0.28,
    "ai_head_bot":       0.12,
    "ai_head_side":      0.18,
    "ai_head_h_ratio":   0.94,
    "ai_head_w_ratio":   0.92,
    "config_pin":        "1234",
    # Sources de capture activées
    "source_webcam":     1,
    "source_file":       1,
    "source_phone":      1,
    # Décompte webcam (secondes, 0 = désactivé)
    "webcam_countdown":  3,
    # Zones du layout (coordonnées dans l'image template)
    "sig_x1":  1258, "sig_y1":  274, "sig_x2":  1578, "sig_y2":  387,
    "qr_x1":    997, "qr_y1":   213, "qr_x2":   1233, "qr_y2":   387,
    "code_x1":  976, "code_y1": 507, "code_x2": 1790, "code_y2": 600,
}


@contextlib.contextmanager
def suppress_native_stderr():
    stderr_fd = 2
    saved = devnull = None
    try:
        saved   = os.dup(stderr_fd)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, stderr_fd)
        yield
    finally:
        if saved   is not None: os.dup2(saved, stderr_fd); os.close(saved)
        if devnull is not None: os.close(devnull)

GUIDE_FACE_HEIGHT_RATIO     = 0.75
GUIDE_FACE_ASPECT_RATIO     = 0.74
GUIDE_EYE_BAND_TOP_RATIO    = 0.385
GUIDE_EYE_BAND_BOTTOM_RATIO = 0.475
GUIDE_FACE_CENTER_Y_OFFSET  = 8
AUTO_FACE_TARGET_RATIO      = 0.70
AI_HEAD_GUIDE_HEIGHT_RATIO  = 0.94
AI_HEAD_GUIDE_WIDTH_RATIO   = 0.92
AI_HEAD_TOP_MARGIN_RATIO    = 0.28
AI_HEAD_BOTTOM_MARGIN_RATIO = 0.12
AI_HEAD_SIDE_MARGIN_RATIO   = 0.18
AUTO_ZOOM_MAX               = 2.15
AI_ZOOM_MAX                 = 2.5

FACE_OUTLINE_POINTS = (
    (0.50, 0.00), (0.30, 0.02), (0.18, 0.12), (0.11, 0.29),
    (0.09, 0.46), (0.13, 0.62), (0.20, 0.75), (0.31, 0.84),
    (0.41, 0.90), (0.47, 0.92), (0.53, 0.92), (0.59, 0.90),
    (0.69, 0.84), (0.80, 0.75), (0.87, 0.62), (0.91, 0.46),
    (0.89, 0.29), (0.82, 0.12), (0.70, 0.02), (0.50, 0.00),
)

STEP_LABELS = ["1 · Prise de vue", "2 · Validation", "3 · Signature", "4 · Envoi ANTS"]

C = {
    "bg":      "#f0f4f8",
    "header":  "#1e3a8a",
    "panel":   "#ffffff",
    "accent":  "#1f8f3a",
    "danger":  "#c0392b",
    "text":    "#1a1a2e",
    "muted":   "#6b7280",
    "border":  "#d1d5db",
    "step_on": "#ffffff",
    "step_off":"#4b6cb7",
}


# ──────────────────────────────────────────────
#  Tiny HTTP server — phone capture
# ──────────────────────────────────────────────

def _get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _make_phone_html(guide_b64: Optional[str]) -> str:
    guide_html = ""
    if guide_b64:
        guide_html = (
            f'<img src="data:image/jpeg;base64,{guide_b64}" '
            f'style="width:100%;max-width:480px;border-radius:8px;margin-bottom:16px"/>'
        )
    return f"""<!DOCTYPE html>
<html lang="fr"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"/>
<title>ePhoto ANTS</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:sans-serif;background:#0f172a;color:#f1f5f9;
       display:flex;flex-direction:column;align-items:center;
       min-height:100vh;padding:20px;}}
  h2{{font-size:1.3rem;margin-bottom:12px;color:#93c5fd}}
  .guide{{width:100%;max-width:480px;margin-bottom:16px}}
  label{{display:flex;align-items:center;justify-content:center;
         width:100%;max-width:480px;padding:16px;border-radius:12px;
         background:#1e3a8a;font-size:1.1rem;font-weight:600;
         cursor:pointer;margin-bottom:12px;gap:10px}}
  input[type=file]{{display:none}}
  #preview{{width:100%;max-width:480px;border-radius:8px;margin-bottom:14px;display:none}}
  button{{width:100%;max-width:480px;padding:16px;border:none;border-radius:12px;
          font-size:1.1rem;font-weight:700;cursor:pointer;margin-bottom:10px}}
  #btnSend{{background:#1f8f3a;color:#fff;display:none}}
  #btnRetry{{background:#c0392b;color:#fff;display:none}}
  #msg{{font-size:0.95rem;color:#94a3b8;margin-top:8px;text-align:center}}
</style></head><body>
<h2>Photo d'identité ANTS</h2>
{guide_html}
<label id="lblCapture">📷 Prendre / choisir une photo
  <input type="file" id="fileInput" accept="image/*" capture="user"/>
</label>
<img id="preview"/>
<button id="btnSend">Envoyer cette photo ✓</button>
<button id="btnRetry">Reprendre une autre photo</button>
<p id="msg">Prenez une photo conforme aux normes ANTS.</p>
<script>
const inp=document.getElementById('fileInput');
const prev=document.getElementById('preview');
const btnS=document.getElementById('btnSend');
const btnR=document.getElementById('btnRetry');
const msg=document.getElementById('msg');
let chosen=null;
inp.addEventListener('change',function(){{
  const f=this.files[0]; if(!f) return;
  chosen=f;
  const url=URL.createObjectURL(f);
  prev.src=url; prev.style.display='block';
  btnS.style.display='block'; btnR.style.display='block';
  msg.textContent='Vérifiez la photo, puis envoyez.';
}});
btnR.addEventListener('click',function(){{inp.click();}});
btnS.addEventListener('click',function(){{
  if(!chosen)return;
  msg.textContent='Envoi en cours…';
  btnS.disabled=true; btnR.disabled=true;
  const r=new FileReader();
  r.onload=function(e){{
    const b64=e.target.result.split(',')[1];
    fetch('/upload',{{method:'POST',
      headers:{{'Content-Type':'application/json'}},
      body:JSON.stringify({{image:b64}})
    }}).then(r=>r.json()).then(d=>{{
      if(d.ok){{msg.textContent='✓ Photo reçue ! Revenez sur le poste.';
               btnS.style.display='none'; btnR.style.display='none';}}
      else{{msg.textContent='Erreur : '+d.error; btnS.disabled=false; btnR.disabled=false;}}
    }}).catch(()=>{{msg.textContent='Échec réseau.'; btnS.disabled=false; btnR.disabled=false;}});
  }};
  r.readAsDataURL(chosen);
}});
</script></body></html>"""


class _UploadHandler(BaseHTTPRequestHandler):
    callback = None  # set by the app

    def do_GET(self):
        html = _make_phone_html(_UploadHandler.guide_b64).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def do_POST(self):
        if self.path != "/upload":
            self.send_response(404); self.end_headers(); return
        length = int(self.headers.get("Content-Length", 0))
        body   = self.rfile.read(length)
        try:
            data  = json.loads(body)
            b64   = data["image"]
            img   = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            img   = ImageOps.exif_transpose(img)
            if _UploadHandler.callback:
                _UploadHandler.callback(img)
            resp = json.dumps({"ok": True}).encode()
        except Exception as exc:
            resp = json.dumps({"ok": False, "error": str(exc)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, *_):
        pass


# ──────────────────────────────────────────────
#  Main client application
# ──────────────────────────────────────────────

class EPhotoClientApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ePhoto ANTS – Client")
        self.root.configure(bg=C["bg"])
        self.root.geometry("900x700")
        self.root.minsize(700, 550)

        # State
        self._step       = 0
        self._photo_src  = None   # PIL source après rembg (pleine résolution)
        self._photo_orig = None   # capture brute avant rembg
        self._photo_img  = None   # PIL RGB 480×620 exportable (résultat des réglages)
        self._sig_last_x = None
        self._sig_last_y = None
        self._sig_img    = None   # PIL capturée à la validation step 2
        self._request_id   = None
        self._capture_date: Optional[datetime] = None
        self._phone_server: Optional[ThreadingHTTPServer] = None
        self._qr_canvas_ref = None
        self._layout_preview_ref = None
        self._bg_session   = None  # rembg session cache
        self._drag_origin  = None
        self._photo_display_scale = 1.0
        self._photo_display_ox    = 0
        self._photo_display_oy    = 0

        # Réglages photo
        self.zoom      = tk.DoubleVar(value=1.0)
        self.offset_x  = tk.IntVar(value=0)
        self.offset_y  = tk.IntVar(value=0)
        self.rotation  = tk.DoubleVar(value=0.0)

        # Guide base64 (loaded once)
        self._guide_b64: Optional[str] = None
        if ANTS_GUIDE.exists():
            with open(ANTS_GUIDE, "rb") as fh:
                self._guide_b64 = base64.b64encode(fh.read()).decode()
        _UploadHandler.guide_b64 = self._guide_b64

        self._cfg = self._load_cfg()
        self._build_skeleton()
        self._show_step(0)
        self._start_phone_server()
        self.root.after(800, self._preload_bg_model)
        # Passage secret : Ctrl+Alt+S
        self.root.bind("<Control-Alt-s>", lambda _e: self._ask_pin())

    # ── skeleton ──────────────────────────────

    def _build_skeleton(self):
        # Header
        self._header = tk.Frame(self.root, bg=C["header"], height=64)
        self._header.pack(fill="x")
        self._header.pack_propagate(False)

        self._step_labels_frame = tk.Frame(self._header, bg=C["header"])
        self._step_labels_frame.pack(expand=True, fill="both", pady=8)

        self._step_widgets = []
        for i, label in enumerate(STEP_LABELS):
            col = tk.Frame(self._step_labels_frame, bg=C["header"])
            col.pack(side="left", expand=True)

            circle = tk.Canvas(col, width=28, height=28, bg=C["header"],
                               highlightthickness=0)
            circle.pack()
            circle.create_oval(2, 2, 26, 26, fill=C["step_off"], outline="")
            circle.create_text(14, 14, text=str(i + 1), fill="white",
                               font=("Arial", 10, "bold"))

            lbl = tk.Label(col, text=label, bg=C["header"], fg="#93c5fd",
                           font=("Arial", 9))
            lbl.pack()

            self._step_widgets.append((circle, lbl))

        # Content area (swapped per step)
        self._content = tk.Frame(self.root, bg=C["bg"])
        self._content.pack(fill="both", expand=True)

        # Footer
        self._footer = tk.Frame(self.root, bg=C["header"], height=52)
        self._footer.pack(fill="x")
        self._footer.pack_propagate(False)

        self._btn_back = tk.Button(
            self._footer, text="← Retour",
            font=("Arial", 11), bg=C["header"], fg="#93c5fd",
            relief="flat", bd=0, activebackground=C["header"],
            command=self._go_back
        )
        self._btn_back.pack(side="left", padx=16, pady=8)

        self._footer_msg = tk.Label(
            self._footer, text="", bg=C["header"], fg="#cbd5e1",
            font=("Arial", 10)
        )
        self._footer_msg.pack(side="left", expand=True)

        # Passage secret — engrenage discret en bas à droite
        secret = tk.Label(self._footer, text="⚙", bg=C["header"], fg="#253d7a",
                          font=("Arial", 14), cursor="hand2")
        secret.pack(side="right", padx=10)
        secret.bind("<Button-1>", lambda _e: self._ask_pin())

    def _update_header(self):
        for i, (circle, lbl) in enumerate(self._step_widgets):
            active = (i == self._step)
            bg     = C["header"]
            circle.delete("all")
            if active:
                circle.create_oval(2, 2, 26, 26, fill="white", outline="")
                circle.create_text(14, 14, text=str(i + 1),
                                   fill=C["header"], font=("Arial", 10, "bold"))
                lbl.config(fg="white", font=("Arial", 9, "bold"))
            else:
                circle.create_oval(2, 2, 26, 26, fill=C["step_off"], outline="")
                circle.create_text(14, 14, text=str(i + 1),
                                   fill="white", font=("Arial", 10))
                lbl.config(fg="#93c5fd", font=("Arial", 9))

    # ── step routing ──────────────────────────

    def _clear_content(self):
        for w in self._content.winfo_children():
            w.destroy()

    def _show_step(self, n: int):
        self._step = n
        self._clear_content()
        self._update_header()
        self._btn_back.config(state="normal" if n > 0 else "disabled")
        self._footer_msg.config(text="")
        {
            0: self._build_step0,
            1: self._build_step1,
            2: self._build_step2,
            3: self._build_step3,
        }[n]()

    def _go_back(self):
        if self._step > 0:
            self._show_step(self._step - 1)

    # ── step 0 : prise de vue ─────────────────

    def _build_step0(self):
        pane = tk.Frame(self._content, bg=C["bg"])
        pane.pack(fill="both", expand=True, padx=20, pady=16)

        # Left: ANTS guide
        left = tk.Frame(pane, bg=C["panel"], bd=0,
                        highlightthickness=1, highlightbackground=C["border"])
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        tk.Label(left, text="Consignes photo ANTS",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 13, "bold")).pack(pady=(12, 6))

        if ANTS_GUIDE.exists():
            try:
                self._guide_img_orig = Image.open(ANTS_GUIDE).convert("RGB")
                self._guide_canvas = tk.Canvas(left, bg=C["panel"],
                                               highlightthickness=0)
                self._guide_canvas.pack(fill="both", expand=True,
                                        padx=8, pady=(0, 4))
                self._guide_canvas.bind(
                    "<Configure>",
                    lambda _e: self.root.after(30, self._resize_guide_canvas)
                )
            except Exception:
                self._guide_text_fallback(left)
        else:
            self._guide_text_fallback(left)

        # Right: capture buttons
        right = tk.Frame(pane, bg=C["panel"], width=280, bd=0,
                         highlightthickness=1, highlightbackground=C["border"])
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="Choisir la source",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 13, "bold")).pack(pady=(20, 10), padx=16)

        any_source = False

        if self._cfg.get("source_webcam", 1):
            ico_cam = self._make_icon("camera")
            btn_cam = tk.Button(
                right, image=ico_cam,
                text=" Webcam", compound="left",
                font=("Arial", 12, "bold"), bg=C["accent"], fg="white",
                relief="flat", padx=10, pady=10,
                command=self._capture_webcam
            )
            btn_cam.image = ico_cam
            btn_cam.pack(fill="x", padx=16, pady=(0, 10))
            any_source = True

        if self._cfg.get("source_file", 1):
            ico_file = self._make_icon("file")
            btn_file = tk.Button(
                right, image=ico_file,
                text=" Fichier", compound="left",
                font=("Arial", 12, "bold"), bg="#3b5bdb", fg="white",
                relief="flat", padx=10, pady=10,
                command=self._capture_file
            )
            btn_file.image = ico_file
            btn_file.pack(fill="x", padx=16, pady=(0, 10))
            any_source = True

        if self._cfg.get("source_phone", 1):
            ico_phone = self._make_icon("phone")
            btn_phone = tk.Button(
                right, image=ico_phone,
                text=" Téléphone", compound="left",
                font=("Arial", 12, "bold"), bg="#7c3aed", fg="white",
                relief="flat", padx=10, pady=10,
                command=self._show_phone_qr
            )
            btn_phone.image = ico_phone
            btn_phone.pack(fill="x", padx=16, pady=(0, 10))
            any_source = True

        if not any_source:
            tk.Label(right,
                     text="Aucune source activée.\nActivez-en une dans\nles réglages (⚙).",
                     bg=C["panel"], fg=C["muted"],
                     font=("Arial", 10), justify="center").pack(pady=20)

        self._qr_frame = tk.Frame(right, bg=C["panel"])
        self._qr_frame.pack(fill="both", expand=True, padx=12, pady=8)

        if self._phone_server and self._cfg.get("source_phone", 1):
            self._render_qr_in(self._qr_frame)

    def _guide_text_fallback(self, parent):
        rules = [
            "Fond blanc uni",
            "Visage centré, dégagé",
            "Regard caméra, bouche fermée",
            "Bonne luminosité, pas de reflets",
            "Pas de chapeau ni lunettes",
            "Photo récente (< 6 mois)",
        ]
        for r in rules:
            tk.Label(parent, text=f"• {r}", bg=C["panel"], fg=C["text"],
                     font=("Arial", 10), anchor="w").pack(anchor="w", padx=16, pady=2)

    def _resize_guide_canvas(self):
        if not hasattr(self, "_guide_canvas") or not self._guide_canvas.winfo_exists():
            return
        if not hasattr(self, "_guide_img_orig") or self._guide_img_orig is None:
            return
        cw = max(10, self._guide_canvas.winfo_width())
        ch = max(10, self._guide_canvas.winfo_height())
        scale = min(cw / self._guide_img_orig.width, ch / self._guide_img_orig.height)
        dw = max(1, int(self._guide_img_orig.width  * scale))
        dh = max(1, int(self._guide_img_orig.height * scale))
        disp = self._guide_img_orig.resize((dw, dh), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(disp)
        self._guide_canvas.image = tk_img
        self._guide_canvas.delete("all")
        ox = (cw - dw) // 2
        oy = (ch - dh) // 2
        self._guide_canvas.create_image(ox, oy, anchor="nw", image=tk_img)

    def _fullscreen_guide(self):
        if not ANTS_GUIDE.exists():
            return
        win = tk.Toplevel(self.root)
        win.title("Consignes ANTS")
        win.configure(bg="black")
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        win.geometry(f"{sw}x{sh}+0+0")
        guide = Image.open(ANTS_GUIDE).convert("RGB")
        guide.thumbnail((sw - 40, sh - 80), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(guide)
        lbl = tk.Label(win, image=tk_img, bg="black")
        lbl.image = tk_img
        lbl.pack(expand=True)
        tk.Button(win, text="Fermer", font=("Arial", 12),
                  command=win.destroy).pack(pady=8)

    def _capture_file(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Choisir une photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return
        img = Image.open(path).convert("RGB")
        img = ImageOps.exif_transpose(img)
        self._set_photo(img)

    def _capture_webcam(self):
        try:
            import cv2 as _cv2
        except ImportError:
            from tkinter import messagebox
            messagebox.showerror("Erreur", "opencv-python n'est pas installé.")
            return

        # Détection des caméras disponibles (0-4)
        available = []
        for idx in range(5):
            c = _cv2.VideoCapture(idx)
            if c.isOpened():
                available.append(idx)
                c.release()
        if not available:
            from tkinter import messagebox
            messagebox.showerror("Erreur", "Aucune webcam détectée.")
            return

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()

        win = tk.Toplevel(self.root)
        win.title("Webcam")
        win.configure(bg="black")
        win.geometry(f"{sw}x{sh}+0+0")
        win.state("zoomed")
        win.grab_set()

        # ── Barre du haut : sélecteur caméra ──
        top_bar = tk.Frame(win, bg="#0f172a", height=48)
        top_bar.pack(fill="x")
        top_bar.pack_propagate(False)

        tk.Label(top_bar, text="Caméra :", bg="#0f172a", fg="#93c5fd",
                 font=("Arial", 11)).pack(side="left", padx=(16, 6), pady=10)

        cam_var = tk.IntVar(value=available[0])
        for idx in available:
            tk.Radiobutton(
                top_bar, text=f"Caméra {idx}",
                variable=cam_var, value=idx,
                bg="#0f172a", fg="white", selectcolor="#1e3a8a",
                activebackground="#0f172a", activeforeground="white",
                font=("Arial", 10), indicatoron=True
            ).pack(side="left", padx=6)

        tk.Label(top_bar, text="Espace = capturer  •  Échap = annuler",
                 bg="#0f172a", fg="#475569",
                 font=("Arial", 9)).pack(side="right", padx=16)

        # ── Canvas plein écran ─────────────────
        canvas = tk.Canvas(win, bg="black", highlightthickness=0)
        canvas.pack(fill="both", expand=True)

        # ── Barre du bas : boutons ─────────────
        bot_bar = tk.Frame(win, bg="#0f172a", height=70)
        bot_bar.pack(fill="x")
        bot_bar.pack_propagate(False)

        captured   = [None]
        cap_holder = [None]
        running    = [True]
        countdown  = [0]      # 0 = inactif, 1/2/3 = décompte en cours

        def _open_cam(idx):
            if cap_holder[0] is not None:
                cap_holder[0].release()
            c = _cv2.VideoCapture(idx)
            if not c.isOpened():
                return
            cap_holder[0] = c

        def _real_capture():
            c = cap_holder[0]
            if c is None:
                return
            ok, frame = c.read()
            if ok:
                captured[0] = Image.fromarray(
                    _cv2.cvtColor(frame, _cv2.COLOR_BGR2RGB)
                )
            running[0] = False
            if cap_holder[0]: cap_holder[0].release()
            win.grab_release()
            win.destroy()

        def _tick(n):
            if not running[0] or not win.winfo_exists():
                return
            if n <= 0:
                countdown[0] = 0
                capture_btn.config(state="normal", text="📸  Capturer")
                _real_capture()
                return
            countdown[0] = n
            capture_btn.config(text=f"📸  {n}…")
            win.after(1000, lambda: _tick(n - 1))

        def _start_countdown():
            if countdown[0] > 0:
                return
            _tick(3)

        def _cancel():
            running[0] = False
            if cap_holder[0]: cap_holder[0].release()
            win.grab_release()
            win.destroy()

        tk.Button(bot_bar, text="✕  Annuler",
                  font=("Arial", 12), bg="#c0392b", fg="white",
                  relief="flat", padx=20, pady=12,
                  command=_cancel).pack(side="right", padx=(8, 20), pady=10)
        capture_btn = tk.Button(bot_bar, text="📸  Capturer",
                  font=("Arial", 14, "bold"), bg=C["accent"], fg="white",
                  relief="flat", padx=30, pady=12,
                  command=_start_countdown)
        capture_btn.pack(side="right", padx=(0, 8), pady=10)

        # ── Guide overlay ANTS sur le flux live ─
        def _draw_guides_on_canvas(cw, ch):
            # Calcule la zone image (letterbox)
            cam = cap_holder[0]
            if cam is None:
                return
            fw = int(cam.get(_cv2.CAP_PROP_FRAME_WIDTH)  or 640)
            fh = int(cam.get(_cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            scale = min(cw / max(1, fw), ch / max(1, fh))
            iw = int(fw * scale); ih = int(fh * scale)
            ox = (cw - iw) // 2;  oy = (ch - ih) // 2

            # Reprojection coords photo 480×620 → canvas
            ratio_x = iw / PHOTO_W; ratio_y = ih / PHOTO_H
            s = min(ratio_x, ratio_y)
            pw = int(PHOTO_W * s); ph = int(PHOTO_H * s)
            px = ox + (iw - pw) // 2; py = oy + (ih - ph) // 2

            def sx(v): return px + int(v * s)
            def sy(v): return py + int(v * s)

            # Rectangle cadrage
            gx1 = sx(58); gy1 = sy(38); gx2 = sx(PHOTO_W-58); gy2 = sy(PHOTO_H-56)
            canvas.create_rectangle(gx1, gy1, gx2, gy2, outline="#707070", width=1,
                                    tags="guide")

            # Croix centrale
            cx2 = sx(PHOTO_W//2); cy2 = sy(PHOTO_H//2)
            canvas.create_line(cx2, py, cx2, py+ph, fill="#ffd400", width=1,
                               dash=(4,4), tags="guide")
            canvas.create_line(px, cy2, px+pw, cy2, fill="#ffd400", width=1,
                               dash=(4,4), tags="guide")

            # Ovale visage
            fh_g = int(PHOTO_H * GUIDE_FACE_HEIGHT_RATIO)
            fw_g = min(int(fh_g * GUIDE_FACE_ASPECT_RATIO), PHOTO_W-60)
            fx1 = PHOTO_W//2 - fw_g//2
            fy1 = PHOTO_H//2 - fh_g//2 + GUIDE_FACE_CENTER_Y_OFFSET
            pts = []
            for ppx, ppy in FACE_OUTLINE_POINTS:
                pts.extend([sx(fx1 + ppx*fw_g), sy(fy1 + ppy*fh_g)])
            canvas.create_line(*pts, smooth=True, splinesteps=18,
                               fill="red", width=max(1, int(2*s)), tags="guide")

            # Bande yeux
            et = sy(int(PHOTO_H * GUIDE_EYE_BAND_TOP_RATIO))
            eb = sy(int(PHOTO_H * GUIDE_EYE_BAND_BOTTOM_RATIO))
            canvas.create_line(gx1, et, gx2, et, fill="#1e90ff", width=1, tags="guide")
            canvas.create_line(gx1, eb, gx2, eb, fill="#1e90ff", width=1, tags="guide")

            # Texte
            canvas.create_text(px + 8, py + ph - 10, anchor="sw",
                               text="Alignez les yeux sur la bande bleue",
                               fill="white", font=("Arial", max(8, int(10*s)), "bold"),
                               tags="guide")

        _open_cam(available[0])

        def _on_cam_change(*_):
            _open_cam(cam_var.get())

        cam_var.trace_add("write", _on_cam_change)

        def _update():
            if not running[0] or not win.winfo_exists():
                return
            c = cap_holder[0]
            if c and c.isOpened():
                ok, frame = c.read()
                if ok:
                    frame_rgb = _cv2.cvtColor(frame, _cv2.COLOR_BGR2RGB)
                    pil = Image.fromarray(frame_rgb)
                    cw = max(1, canvas.winfo_width())
                    ch = max(1, canvas.winfo_height())
                    # Mise à l'échelle en conservant le ratio
                    scale = min(cw / pil.width, ch / pil.height)
                    dw = max(1, int(pil.width  * scale))
                    dh = max(1, int(pil.height * scale))
                    pil = pil.resize((dw, dh), Image.NEAREST)
                    tk_img = ImageTk.PhotoImage(pil)
                    canvas.image = tk_img
                    canvas.delete("all")
                    canvas.create_image((cw-dw)//2, (ch-dh)//2,
                                        anchor="nw", image=tk_img)
                    _draw_guides_on_canvas(cw, ch)

                    # Overlay décompte
                    n = countdown[0]
                    if n > 0:
                        r = min(cw, ch) // 7
                        cx_o = cw // 2; cy_o = ch // 2
                        # Cercle de fond
                        colors = {3: "#e74c3c", 2: "#e67e22", 1: "#27ae60"}
                        col = colors.get(n, "#1a1a2e")
                        canvas.create_oval(cx_o-r, cy_o-r, cx_o+r, cy_o+r,
                                           fill=col, outline="white", width=4)
                        canvas.create_text(cx_o, cy_o, text=str(n),
                                           fill="white",
                                           font=("Arial", r, "bold"))
            win.after(33, _update)

        def on_key(event):
            if event.keysym == "space":
                _start_countdown()
            elif event.keysym == "Escape":
                _cancel()

        win.bind("<Key>", on_key)
        win.focus_set()
        _update()
        win.wait_window()

        if captured[0] is not None:
            self._set_photo(captured[0])

    def _show_phone_qr(self):
        for w in self._qr_frame.winfo_children():
            w.destroy()
        self._render_qr_in(self._qr_frame)

    def _render_qr_in(self, parent):
        ip  = _get_local_ip()
        url = f"http://{ip}:{PHONE_PORT}"
        qr  = qrcode.QRCode(version=None,
                             error_correction=qrcode.constants.ERROR_CORRECT_M,
                             box_size=5, border=2)
        qr.add_data(url)
        qr.make(fit=True)
        qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        qr_img = qr_img.resize((160, 160), Image.NEAREST)
        tk_qr  = ImageTk.PhotoImage(qr_img)
        lbl = tk.Label(parent, image=tk_qr, bg=C["panel"])
        lbl.image = tk_qr
        lbl.pack(pady=(4, 4))
        tk.Label(parent, text=url, bg=C["panel"], fg=C["muted"],
                 font=("Arial", 8), wraplength=240).pack()
        tk.Label(parent, text="Scannez avec votre téléphone",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 9, "italic")).pack()

    # ── step 1 : validation photo ─────────────

    def _build_step1(self):
        if self._photo_src is None:
            self._show_step(0)
            return

        outer = tk.Frame(self._content, bg=C["bg"])
        outer.pack(fill="both", expand=True, padx=20, pady=16)

        # ── Left: photo canvas ─────────────────
        photo_frame = tk.Frame(outer, bg=C["panel"],
                               highlightthickness=1, highlightbackground=C["border"])
        photo_frame.pack(side="left", fill="both", expand=True, padx=(0, 14))

        tk.Label(photo_frame, text="Cadrage de la photo",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 13, "bold")).pack(pady=(10, 4))
        tk.Label(photo_frame,
                 text="Glisser pour repositionner  •  molette pour zoomer",
                 bg=C["panel"], fg=C["muted"], font=("Arial", 8)).pack()

        self._step1_canvas = tk.Canvas(photo_frame, bg="#c8d0db", highlightthickness=0,
                                       cursor="fleur")
        self._step1_canvas.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        self._step1_canvas.bind("<Configure>",       lambda e: self.root.after(40, self._render_step1_photo))
        self._step1_canvas.bind("<ButtonPress-1>",   self._drag_start)
        self._step1_canvas.bind("<B1-Motion>",        self._drag_move)
        self._step1_canvas.bind("<ButtonRelease-1>", self._drag_stop)
        self._step1_canvas.bind("<MouseWheel>",       self._mousewheel)
        self._render_step1_photo()

        # ── Right: sliders + actions ───────────
        right = tk.Frame(outer, bg=C["panel"], width=270,
                         highlightthickness=1, highlightbackground=C["border"])
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="Réglages",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 13, "bold")).pack(pady=(16, 8), padx=14, anchor="w")

        def _slider(label, var, frm, to, res):
            tk.Label(right, text=label, bg=C["panel"], fg=C["muted"],
                     font=("Arial", 9)).pack(anchor="w", padx=14)
            tk.Scale(right, variable=var, from_=frm, to=to, resolution=res,
                     orient="horizontal", length=240, bg=C["panel"],
                     highlightthickness=0, troughcolor="#e5e7eb",
                     command=lambda _e: self._render_step1_photo()
                     ).pack(padx=14, pady=(0, 4))

        _slider("Zoom",        self.zoom,     0.5,  2.5, 0.05)
        _slider("Horizontal",  self.offset_x, -300, 300, 1)
        _slider("Vertical",    self.offset_y, -300, 300, 1)
        _slider("Rotation",    self.rotation, -15,  15,  0.1)

        tk.Button(right, text="Réinitialiser",
                  font=("Arial", 9), bg="#e5e7eb", fg=C["text"],
                  relief="flat", padx=8, pady=4,
                  command=lambda: [self._reset_adjustments(),
                                   self._render_step1_photo()]
                  ).pack(padx=14, pady=(0, 8), anchor="w")

        tk.Frame(right, bg=C["border"], height=1).pack(fill="x", padx=14, pady=8)

        tk.Button(
            right, text="✓  Valider la photo",
            font=("Arial", 12, "bold"), bg=C["accent"], fg="white",
            relief="flat", padx=10, pady=12,
            command=lambda: self._show_step(2)
        ).pack(fill="x", padx=14, pady=(0, 10))

        tk.Button(
            right, text="↺  Reprendre",
            font=("Arial", 12, "bold"), bg=C["danger"], fg="white",
            relief="flat", padx=10, pady=12,
            command=self._restart_photo
        ).pack(fill="x", padx=14)

    def _render_step1_photo(self):
        if self._photo_src is None:
            return
        if not hasattr(self, "_step1_canvas") or not self._step1_canvas.winfo_exists():
            return

        img = self._photo_src.copy()
        ratio = max(PHOTO_W / img.width, PHOTO_H / img.height) * self.zoom.get()
        img = img.resize((max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
                         Image.LANCZOS)

        if abs(self.rotation.get()) > 0.01:
            img = img.rotate(self.rotation.get(), resample=Image.BICUBIC,
                             expand=True, fillcolor=(210, 210, 210))

        x = max(0, (img.width  - PHOTO_W) // 2 + self.offset_x.get())
        y = max(0, (img.height - PHOTO_H) // 2 + self.offset_y.get())
        if x + PHOTO_W > img.width:  x = max(0, img.width  - PHOTO_W)
        if y + PHOTO_H > img.height: y = max(0, img.height - PHOTO_H)

        cropped = img.crop((x, y, x + PHOTO_W, y + PHOTO_H))
        self._photo_img = cropped  # mise à jour du 480×620 exportable

        cw = max(100, self._step1_canvas.winfo_width())
        ch = max(100, self._step1_canvas.winfo_height())
        scale = min(cw / PHOTO_W, ch / PHOTO_H)
        dw = max(1, int(PHOTO_W * scale))
        dh = max(1, int(PHOTO_H * scale))
        self._photo_display_scale = scale
        self._photo_display_ox    = (cw - dw) // 2
        self._photo_display_oy    = (ch - dh) // 2

        disp = cropped.resize((dw, dh), Image.LANCZOS)

        # Bande œil semi-transparente composée directement dans l'image PIL
        et = int(PHOTO_H * GUIDE_EYE_BAND_TOP_RATIO    * scale)
        eb = int(PHOTO_H * GUIDE_EYE_BAND_BOTTOM_RATIO * scale)
        bx1 = int(58           * scale)
        bx2 = int((PHOTO_W - 58) * scale)
        band = Image.new("RGBA", (dw, dh), (0, 0, 0, 0))
        ImageDraw.Draw(band).rectangle([bx1, et, bx2, eb], fill=(100, 180, 240, 80))
        disp = Image.alpha_composite(disp.convert("RGBA"), band).convert("RGB")

        tk_img = ImageTk.PhotoImage(disp)
        self._step1_canvas.image = tk_img
        self._step1_canvas.delete("all")
        self._step1_canvas.create_image(self._photo_display_ox, self._photo_display_oy,
                                        anchor="nw", image=tk_img)
        self._draw_face_guides()

    # ── drag / zoom ───────────────────────────

    def _drag_start(self, event):
        self._drag_origin = (event.x, event.y)

    def _drag_move(self, event):
        if self._drag_origin is None:
            return
        dx = event.x - self._drag_origin[0]
        dy = event.y - self._drag_origin[1]
        self._drag_origin = (event.x, event.y)
        s = max(0.01, self._photo_display_scale)
        self.offset_x.set(self.offset_x.get() - int(dx / s))
        self.offset_y.set(self.offset_y.get() - int(dy / s))
        self._render_step1_photo()

    def _drag_stop(self, _event=None):
        self._drag_origin = None

    def _mousewheel(self, event):
        if self._photo_src is None:
            return
        step = 0.05 if event.delta > 0 else -0.05
        self.zoom.set(round(min(2.5, max(0.5, self.zoom.get() + step)), 2))
        self._render_step1_photo()

    # ── guides visuels ────────────────────────

    def _get_face_guide_bounds(self):
        cx     = PHOTO_W // 2
        cy     = PHOTO_H // 2
        fh     = int(PHOTO_H * GUIDE_FACE_HEIGHT_RATIO)
        fw     = min(int(fh * GUIDE_FACE_ASPECT_RATIO), PHOTO_W - 60)
        x1     = cx - fw // 2
        y1     = cy - fh // 2 + GUIDE_FACE_CENTER_Y_OFFSET
        return x1, y1, x1 + fw, y1 + fh

    def _draw_face_outline_on_canvas(self, canvas, x1, y1, x2, y2,
                                     pad_x=0, pad_y=0, **opts):
        if "outline" in opts and "fill" not in opts:
            opts["fill"] = opts.pop("outline")
        x1 += pad_x; y1 += pad_y; x2 -= pad_x; y2 -= pad_y
        w = x2 - x1; h = y2 - y1
        pts = []
        for px, py in FACE_OUTLINE_POINTS:
            pts.extend((x1 + px * w, y1 + py * h))
        canvas.create_line(*pts, smooth=True, splinesteps=18, **opts)

    # ── IA détection + auto-centrage ──────────

    def _detect_face_ai(self, img):
        if mp is None or np is None or img is None:
            return None
        img_rgb = np.array(img)
        with suppress_native_stderr():
            face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1,
                refine_landmarks=True, min_detection_confidence=0.5
            )
            try:
                result = face_mesh.process(img_rgb)
            finally:
                face_mesh.close()
        if not result.multi_face_landmarks:
            return None
        lm    = result.multi_face_landmarks[0].landmark
        iw, ih = img.size

        def pt(i): return (lm[i].x * iw, lm[i].y * ih)

        left_eye  = [pt(i) for i in (33, 133, 159, 145)]
        right_eye = [pt(i) for i in (362, 263, 386, 374)]
        eyes = sorted([
            (sum(p[0] for p in left_eye)  / len(left_eye),
             sum(p[1] for p in left_eye)  / len(left_eye)),
            (sum(p[0] for p in right_eye) / len(right_eye),
             sum(p[1] for p in right_eye) / len(right_eye)),
        ], key=lambda p: p[0])

        forehead    = pt(10);  chin  = pt(152)
        left_cheek  = pt(234); right_cheek = pt(454)
        fit_points  = [forehead, chin, left_cheek, right_cheek,
                       pt(127), pt(356), pt(172), pt(397)]
        all_pts = [(lm[i].x * iw, lm[i].y * ih) for i in range(len(lm))]
        min_x = min(p[0] for p in all_pts); max_x = max(p[0] for p in all_pts)
        min_y = min(p[1] for p in all_pts); max_y = max(p[1] for p in all_pts)
        face_x = int(max(0, min_x)); face_y = int(max(0, min_y))
        face_w = int(min(iw - face_x, max_x - min_x))
        face_h = int(min(ih - face_y, max_y - min_y))
        return {
            "face": (face_x, face_y, max(1, face_w), max(1, face_h)),
            "eyes": eyes, "forehead": forehead, "chin": chin,
            "fit_points": fit_points,
            "landmark_face_height": max(1, chin[1] - forehead[1]),
            "source": "MediaPipe FaceMesh",
        }

    def _detect_face_opencv(self, img):
        if cv2 is None or np is None or img is None:
            return None
        arr  = np.array(img.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        for scale in (1.1, 1.05, 1.2):
            try:
                rects = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                ).detectMultiScale(gray, scaleFactor=scale, minNeighbors=4,
                                   minSize=(60, 60))
                if len(rects):
                    x, y, w, h = max(rects, key=lambda r: r[2] * r[3])
                    return {"face": (x, y, w, h), "eyes": [], "fit_points": None,
                            "landmark_face_height": h, "source": "OpenCV Haar"}
            except Exception:
                pass
        return None

    def _detect_face(self, img):
        d = self._detect_face_ai(img)
        return d if d else self._detect_face_opencv(img)

    def _transform_point(self, point, scale, rotation_deg, scaled_w, scaled_h):
        x, y = point[0] * scale, point[1] * scale
        if abs(rotation_deg) <= 0.01:
            return x, y, scaled_w, scaled_h
        angle   = math.radians(rotation_deg)
        cos_a   = math.cos(angle); sin_a = math.sin(angle)
        new_w   = abs(scaled_w * cos_a) + abs(scaled_h * sin_a)
        new_h   = abs(scaled_w * sin_a) + abs(scaled_h * cos_a)
        cx, cy  = scaled_w / 2, scaled_h / 2
        rx = cos_a * (x - cx) - sin_a * (y - cy) + new_w / 2
        ry = sin_a * (x - cx) + cos_a * (y - cy) + new_h / 2
        return rx, ry, new_w, new_h

    def _transform_points(self, pts, scale, rot, sw, sh):
        return [self._transform_point(p, scale, rot, sw, sh)[:2] for p in pts]

    def _points_bbox(self, pts):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)

    def _expand_head_bbox(self, bbox):
        x1, y1, x2, y2 = bbox
        w = x2 - x1; h = y2 - y1
        side = self._cfg.get("ai_head_side", AI_HEAD_SIDE_MARGIN_RATIO)
        top  = self._cfg.get("ai_head_top",  AI_HEAD_TOP_MARGIN_RATIO)
        bot  = self._cfg.get("ai_head_bot",  AI_HEAD_BOTTOM_MARGIN_RATIO)
        return (x1 - w * side, y1 - h * top, x2 + w * side, y2 + h * bot)

    def _auto_align(self, on_done=None):
        """Détection visage + centrage automatique. Tourne en thread, sans dialog modal."""
        if self._photo_src is None:
            if on_done: self.root.after(0, on_done)
            return
        if mp is None and cv2 is None:
            if on_done: self.root.after(0, on_done)
            return

        try:
            img_snap = self._photo_src.copy()
            fx1, fy1, fx2, fy2 = self._get_face_guide_bounds()
            guide_w = fx2 - fx1
            guide_h = fy2 - fy1
        except Exception:
            if on_done: self.root.after(0, on_done)
            return

        def _work():
            result = error = None
            try:
                detected = self._detect_face(img_snap)
                if not detected:
                    raise RuntimeError("Aucun visage détecté.")

                face_x, face_y, face_w, face_h = detected["face"]
                eyes = detected["eyes"]

                rotation = 0.0; eyes_center = None
                if len(eyes) >= 2:
                    le, re = eyes[0], eyes[1]
                    dx = re[0] - le[0]; dy = re[1] - le[1]
                    if abs(dx) > 1:
                        angle = math.degrees(math.atan2(dy, dx))
                        if abs(angle) <= 12.0:
                            rotation = max(-12.0, min(12.0, angle))
                    eyes_center = ((le[0] + re[0]) / 2, (le[1] + re[1]) / 2)

                base_ratio = max(PHOTO_W / img_snap.width, PHOTO_H / img_snap.height)
                sw = img_snap.width  * base_ratio
                sh = img_snap.height * base_ratio

                ai_h_r    = self._cfg.get("ai_head_h_ratio", AI_HEAD_GUIDE_HEIGHT_RATIO)
                ai_w_r    = self._cfg.get("ai_head_w_ratio", AI_HEAD_GUIDE_WIDTH_RATIO)
                ai_zmax   = self._cfg.get("ai_zoom_max",     AI_ZOOM_MAX)
                auto_zmax = self._cfg.get("auto_zoom_max",   AUTO_ZOOM_MAX)
                if detected.get("fit_points"):
                    fp_base = self._transform_points(detected["fit_points"], base_ratio, rotation, sw, sh)
                    hx1, hy1, hx2, hy2 = self._expand_head_bbox(self._points_bbox(fp_base))
                    hw = max(1, hx2 - hx1); hh = max(1, hy2 - hy1)
                    zoom = min((guide_h * ai_h_r) / hh, (guide_w * ai_w_r) / hw)
                    zoom = max(0.5, min(ai_zmax, zoom))
                else:
                    target = self._cfg.get("ai_head_h_ratio", AUTO_FACE_TARGET_RATIO)
                    zoom   = (guide_h * target) / max(1, face_h * base_ratio)
                    zoom   = max(0.5, min(auto_zmax, zoom))

                scaled_w = img_snap.width  * base_ratio * zoom
                scaled_h = img_snap.height * base_ratio * zoom
                _, _, rw, rh = self._transform_point((0, 0), base_ratio * zoom, rotation, scaled_w, scaled_h)
                crop_x = max(0, (rw - PHOTO_W) / 2)
                crop_y = max(0, (rh - PHOTO_H) / 2)

                tfc_x = (fx1 + fx2) / 2; tfc_y = (fy1 + fy2) / 2
                tey   = (PHOTO_H * GUIDE_EYE_BAND_TOP_RATIO + PHOTO_H * GUIDE_EYE_BAND_BOTTOM_RATIO) / 2

                if detected.get("fit_points"):
                    fp_z = self._transform_points(detected["fit_points"], base_ratio * zoom, rotation, scaled_w, scaled_h)
                    hx1, hy1, hx2, hy2 = self._expand_head_bbox(self._points_bbox(fp_z))
                    hcx = (hx1 + hx2) / 2; hcy = (hy1 + hy2) / 2
                    src_cx = hcx; src_cy = hcy
                    if eyes_center:
                        te = self._transform_point(eyes_center, base_ratio * zoom, rotation, scaled_w, scaled_h)
                        eye_off  = te[1] - tey  - crop_y
                        head_off = hcy   - tfc_y - crop_y
                        oy_cand  = int(round(eye_off * 0.6 + head_off * 0.4))
                        top_disp = hy1 - crop_y - oy_cand
                        bot_disp = hy2 - crop_y - oy_cand
                        margin = 8
                        if top_disp < fy1 + margin: oy_cand += int(round(top_disp - (fy1 + margin)))
                        if bot_disp > fy2 - margin: oy_cand += int(round(bot_disp - (fy2 - margin)))
                        src_cy = tfc_y + crop_y + oy_cand
                elif eyes_center:
                    te = self._transform_point(eyes_center, base_ratio * zoom, rotation, scaled_w, scaled_h)
                    src_cx = te[0]; src_cy = te[1]; tfc_y = tey
                else:
                    tf = self._transform_point(
                        (face_x + face_w / 2, face_y + face_h / 2),
                        base_ratio * zoom, rotation, scaled_w, scaled_h)
                    src_cx = tf[0]; src_cy = tf[1]

                off_x = int(round((src_cx - tfc_x) - crop_x))
                off_y = int(round((src_cy - tfc_y) - crop_y))
                result = (zoom, rotation, off_x, off_y)
            except Exception as exc:
                error = exc

            self.root.after(0, lambda: self._finish_auto_align(result, error, on_done))

        threading.Thread(target=_work, daemon=True).start()

    def _finish_auto_align(self, result, error, on_done):
        if error is not None:
            if on_done: on_done()
            return
        zoom, rotation, off_x, off_y = result
        self.rotation.set(round(rotation, 1))
        self.zoom.set(round(zoom, 2))
        self.offset_x.set(max(-300, min(300, off_x)))
        self.offset_y.set(max(-300, min(300, off_y)))
        self._render_step1_photo()
        if on_done:
            on_done()

    def _draw_face_guides(self):
        if not hasattr(self, "_step1_canvas") or not self._step1_canvas.winfo_exists():
            return
        c  = self._step1_canvas
        s  = self._photo_display_scale
        ox = self._photo_display_ox
        oy = self._photo_display_oy

        def sx(v): return ox + int(v * s)
        def sy(v): return oy + int(v * s)

        gx1 = sx(58); gy1 = sy(38)
        gx2 = sx(PHOTO_W - 58); gy2 = sy(PHOTO_H - 56)
        c.create_rectangle(gx1, gy1, gx2, gy2, outline="#707070", width=1)

        cx = sx(PHOTO_W // 2); cy = sy(PHOTO_H // 2)
        c.create_line(cx, oy, cx, oy + int(PHOTO_H * s), fill="#ffd400", width=1, dash=(4, 4))
        c.create_line(ox, cy, ox + int(PHOTO_W * s), cy, fill="#ffd400", width=1, dash=(4, 4))

        fx1, fy1, fx2, fy2 = self._get_face_guide_bounds()
        self._draw_face_outline_on_canvas(c, sx(fx1), sy(fy1), sx(fx2), sy(fy2),
                                          outline="red", width=max(1, int(3 * s)))
        self._draw_face_outline_on_canvas(c, sx(fx1), sy(fy1), sx(fx2), sy(fy2),
                                          pad_x=int(16 * s), pad_y=int(24 * s),
                                          outline="red", width=1, dash=(5, 3))

        et = sy(int(PHOTO_H * GUIDE_EYE_BAND_TOP_RATIO))
        eb = sy(int(PHOTO_H * GUIDE_EYE_BAND_BOTTOM_RATIO))
        c.create_line(gx1, et, gx2, et, fill="#1e90ff", width=1)
        c.create_line(gx1, eb, gx2, eb, fill="#1e90ff", width=1)
        c.create_line(gx1, (et + eb) // 2, gx2, (et + eb) // 2,
                      fill="#87ceeb", width=1, dash=(2, 3))

        c.create_text(ox + 10, oy + int(PHOTO_H * s) - 12, anchor="sw",
                      text="Aligner les yeux dans la bande bleue et centrer le visage",
                      fill="#ffffff", font=("Arial", max(8, int(10 * s)), "bold"))

    def _restart_photo(self):
        self._photo_img  = None
        self._photo_src  = None
        self._photo_orig = None
        self._reset_adjustments()
        self._show_step(0)

    # ── rembg ─────────────────────────────────

    def _preload_bg_model(self):
        if new_session is None or not BG_MODEL_PATH.exists():
            return
        if self._bg_session is not None:
            return

        def _load():
            try:
                os.environ["U2NET_HOME"] = str(APP_DIR)
                with suppress_native_stderr():
                    sess = new_session(BG_MODEL_NAME)
                self.root.after(0, lambda: setattr(self, "_bg_session", sess))
            except Exception:
                pass

        threading.Thread(target=_load, daemon=True).start()

    def _show_progress(self, title: str, msg: str):
        win = tk.Toplevel(self.root)
        win.title(title)
        win.resizable(False, False)
        win.grab_set()
        win.configure(bg=C["panel"])
        win.geometry("320x110")
        win.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width()  - 320) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - 110) // 2
        win.geometry(f"+{x}+{y}")
        msg_var = tk.StringVar(value=msg)
        tk.Label(win, textvariable=msg_var, bg=C["panel"], fg=C["text"],
                 font=("Arial", 10), wraplength=290).pack(pady=(16, 8))
        import tkinter.ttk as ttk
        bar = ttk.Progressbar(win, mode="indeterminate", length=280)
        bar.pack(padx=20)
        bar.start(12)
        return win, msg_var, bar

    def _close_progress(self, win, bar):
        if win is None:
            return
        try:
            bar.stop()
            win.grab_release()
            win.destroy()
        except Exception:
            pass
        self.root.update_idletasks()

    def _refine_alpha_mask(self, alpha_img, blur_radius=0.4, expand_px=0, smooth=True):
        try:
            if cv2 is None or np is None:
                return alpha_img
            alpha = np.array(alpha_img).astype(np.uint8)
            if expand_px != 0:
                kernel = np.ones((3, 3), np.uint8)
                if expand_px > 0:
                    alpha = cv2.dilate(alpha, kernel, iterations=abs(expand_px))
                else:
                    alpha = cv2.erode(alpha, kernel, iterations=abs(expand_px))
            if smooth:
                alpha = cv2.GaussianBlur(alpha, (0, 0), blur_radius)
            return Image.fromarray(alpha, mode="L")
        except Exception:
            return alpha_img

    def _edge_matte_to_bg(self, rgba_img, bg_rgb, amount=1.5):
        arr      = np.array(rgba_img).astype(np.float32)
        rgb      = arr[..., :3]
        alpha    = arr[..., 3]
        bg       = np.array(bg_rgb, dtype=np.float32)
        weight   = np.clip(amount * (1.0 - alpha / 255.0), 0, 1)[..., None]
        rgb_out  = rgb * (1 - weight) + bg[None, None, :] * weight
        out      = np.dstack([rgb_out, alpha]).astype(np.uint8)
        return Image.fromarray(out, mode="RGBA")

    def _remove_bg(self, on_done=None):
        src = self._photo_src or self._photo_orig
        if src is None:
            return
        if new_session is None or rembg_remove is None:
            if on_done:
                on_done()
            return
        if not BG_MODEL_PATH.exists():
            if on_done:
                on_done()
            return

        source_snapshot  = src.copy()
        session_snapshot = self._bg_session

        progress_win, msg_var, bar = self._show_progress(
            "Suppression du fond", "Préparation…"
        )

        def _set_msg(m):
            self.root.after(0, lambda: msg_var.set(m))

        def _work():
            result = new_sess = error = None
            try:
                clahe_i = self._cfg.get("clahe_intensity", 0.30)
                _set_msg("Amélioration CLAHE…")
                if enhance_image_advanced is not None:
                    enhanced = enhance_image_advanced(
                        source_snapshot, method="clahe", intensity=clahe_i
                    ).convert("RGB")
                else:
                    enhanced = source_snapshot

                model_name = self._cfg.get("bg_model", BG_MODEL_NAME)
                os.environ["U2NET_HOME"] = str(APP_DIR)
                _set_msg("Chargement modèle…" if session_snapshot is None else "Détourage…")
                with suppress_native_stderr():
                    sess     = session_snapshot or new_session(model_name)
                    new_sess = sess
                    _set_msg("Détourage du sujet…")
                    cutout   = rembg_remove(enhanced, session=sess)

                _set_msg("Raffinage du masque…")
                cutout = cutout.convert("RGBA")
                alpha  = self._refine_alpha_mask(
                    cutout.getchannel("A"), blur_radius=0.4, expand_px=0, smooth=True
                )
                cutout.putalpha(alpha)

                gray_rgb     = (self._cfg.get("bg_gray_r", 210),
                                self._cfg.get("bg_gray_g", 210),
                                self._cfg.get("bg_gray_b", 210))
                matte_amount = self._cfg.get("matte_amount", 1.625)
                mated        = self._edge_matte_to_bg(cutout, gray_rgb, amount=matte_amount)
                gray_bg      = Image.new("RGBA", mated.size, (*gray_rgb, 255))
                result       = Image.alpha_composite(gray_bg, mated).convert("RGB")
            except Exception as exc:
                error = exc

            self.root.after(0, lambda: self._finish_rembg(
                progress_win, bar, result, new_sess, error, on_done
            ))

        threading.Thread(target=_work, daemon=True).start()

    def _finish_rembg(self, progress_win, bar, result, new_sess, error, on_done=None):
        self._close_progress(progress_win, bar)
        self.root.update()  # laisser Tk libérer le grab avant d'ouvrir un nouveau dialog
        if error is not None:
            from tkinter import messagebox
            messagebox.showerror("Erreur fond", str(error))
            if on_done:
                self.root.after(100, on_done)
            return
        if new_sess is not None:
            self._bg_session = new_sess
        self._photo_src = result
        self._reset_adjustments()
        if on_done:
            self.root.after(100, on_done)  # délai pour que Tk digère la fermeture du dialog
        else:
            self._render_step1_photo()

    # ── step 2 : signature ────────────────────

    def _build_step2(self):
        outer = tk.Frame(self._content, bg=C["bg"])
        outer.pack(fill="both", expand=True)

        header_lbl = tk.Label(outer,
                              text="Signez dans la zone ci-dessous",
                              bg=C["bg"], fg=C["text"],
                              font=("Arial", 14, "bold"))
        header_lbl.pack(pady=(12, 4))

        tk.Label(outer,
                 text="Utilisez votre doigt ou la souris  ·  Maintenez le bouton enfoncé",
                 bg=C["bg"], fg=C["muted"],
                 font=("Arial", 10)).pack(pady=(0, 6))

        self._sig_canvas = tk.Canvas(outer, bg="white",
                                     highlightthickness=2,
                                     highlightbackground=C["border"],
                                     cursor="pencil")
        self._sig_canvas.pack(fill="both", expand=True, padx=20, pady=(0, 8))

        self._sig_canvas.bind("<B1-Motion>",       self._sig_draw)
        self._sig_canvas.bind("<ButtonRelease-1>", self._sig_reset)

        btn_row = tk.Frame(outer, bg=C["bg"])
        btn_row.pack(fill="x", padx=20, pady=(0, 10))

        tk.Button(btn_row, text="Effacer",
                  font=("Arial", 11), bg="#e5e7eb", fg=C["text"],
                  relief="flat", padx=16, pady=8,
                  command=self._sig_clear).pack(side="left")

        tk.Button(btn_row, text="Valider la signature →",
                  font=("Arial", 12, "bold"), bg=C["accent"], fg="white",
                  relief="flat", padx=20, pady=8,
                  command=self._validate_signature).pack(side="right")

    def _sig_draw(self, event):
        if self._sig_last_x is not None:
            self._sig_canvas.create_line(
                self._sig_last_x, self._sig_last_y,
                event.x, event.y,
                width=4, fill="black", capstyle=tk.ROUND, smooth=True
            )
        self._sig_last_x = event.x
        self._sig_last_y = event.y

    def _sig_reset(self, _event=None):
        self._sig_last_x = None
        self._sig_last_y = None

    def _sig_clear(self):
        self._sig_canvas.delete("all")

    def _validate_signature(self):
        try:
            self._sig_img = self._get_signature_pil()
        except Exception:
            self._sig_img = None
        self._show_step(3)
        self.root.after(200, self._refresh_layout_preview)

    def _get_signature_pil(self) -> Image.Image:
        inset = 2
        x  = self._sig_canvas.winfo_rootx() + inset
        y  = self._sig_canvas.winfo_rooty() + inset
        x1 = x + self._sig_canvas.winfo_width()  - inset
        y1 = y + self._sig_canvas.winfo_height() - inset
        img  = ImageGrab.grab((x, y, x1, y1)).convert("RGB")
        gray = img.convert("L")
        bbox = gray.point(lambda p: 255 if p < 245 else 0).getbbox()
        if bbox:
            img = img.crop(bbox)
        return img

    # ── step 3 : envoi ────────────────────────

    def _build_step3(self):
        outer = tk.Frame(self._content, bg=C["bg"])
        outer.pack(fill="both", expand=True, padx=20, pady=16)

        # Left: layout preview
        preview_frame = tk.Frame(outer, bg=C["panel"],
                                 highlightthickness=1, highlightbackground=C["border"])
        preview_frame.pack(side="left", fill="both", expand=True, padx=(0, 14))

        tk.Label(preview_frame, text="Aperçu du document",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 13, "bold")).pack(pady=(12, 6))

        self._layout_canvas = tk.Canvas(preview_frame, bg="#e5e7eb",
                                        highlightthickness=0)
        self._layout_canvas.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self._layout_canvas.bind("<Configure>",
                                 lambda _e: self.root.after(60, self._refresh_layout_preview))

        # Right: action panel
        right = tk.Frame(outer, bg=C["panel"], width=260,
                         highlightthickness=1, highlightbackground=C["border"])
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="Demander le numéro ANTS",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 13, "bold")).pack(pady=(24, 6), padx=12)

        tk.Label(right,
                 text="Vérifiez l'aperçu,\npuis envoyez votre dossier.",
                 bg=C["panel"], fg=C["muted"],
                 font=("Arial", 10), justify="center").pack(padx=12, pady=(0, 16))

        self._send_btn = tk.Button(
            right, text="n° ANTS →",
            font=("Arial", 13, "bold"), bg=C["accent"], fg="white",
            relief="flat", padx=10, pady=14,
            command=self._send_to_ants
        )
        self._send_btn.pack(fill="x", padx=16, pady=(0, 10))

        self._print_btn = tk.Button(
            right, text="🖨  Imprimer",
            font=("Arial", 11, "bold"), bg="#1e3a8a", fg="white",
            relief="flat", padx=10, pady=10,
            command=self._print_layout
        )
        self._print_btn.pack(fill="x", padx=16, pady=(0, 10))

        tk.Button(
            right, text="↺  Recommencer",
            font=("Arial", 11), bg="#e5e7eb", fg=C["text"],
            relief="flat", padx=10, pady=10,
            command=self._full_restart
        ).pack(fill="x", padx=16)

        self._status_text = tk.Text(right, font=("Arial", 9),
                                    bg="#f8fafc", fg=C["text"],
                                    relief="flat", bd=0, wrap="word",
                                    state="disabled")
        self._status_text.pack(fill="both", expand=True, padx=12, pady=12)

    def _print_layout(self):
        try:
            layout = self._build_partial_layout()
        except Exception as exc:
            from tkinter import messagebox
            messagebox.showerror("Impression", f"Impossible de générer le layout :\n{exc}")
            return

        out = Path("exports")
        out.mkdir(exist_ok=True)
        tmp = out / f"print_{int(time.time())}.jpg"
        layout.save(tmp, "JPEG", quality=95)

        try:
            os.startfile(str(tmp), "print")
            self._log(f"Impression lancée : {tmp.name}")
        except Exception as exc:
            # Fallback : ouvrir le fichier avec la visionneuse par défaut
            try:
                os.startfile(str(tmp))
                self._log(f"Fichier ouvert pour impression : {tmp.name}")
            except Exception:
                from tkinter import messagebox
                messagebox.showerror("Impression", str(exc))

    def _log(self, msg: str):
        if not hasattr(self, "_status_text") or not self._status_text.winfo_exists():
            return
        self._status_text.config(state="normal")
        self._status_text.insert("end", msg + "\n")
        self._status_text.see("end")
        self._status_text.config(state="disabled")
        self.root.update_idletasks()

    def _refresh_layout_preview(self):
        if not hasattr(self, "_layout_canvas") or not self._layout_canvas.winfo_exists():
            return
        try:
            layout = self._build_partial_layout()
        except Exception:
            return
        cw = max(100, self._layout_canvas.winfo_width())
        ch = max(100, self._layout_canvas.winfo_height())
        scale = min(cw / layout.width, ch / layout.height)
        dw = max(1, int(layout.width  * scale))
        dh = max(1, int(layout.height * scale))
        disp = layout.resize((dw, dh), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(disp)
        ox = (cw - dw) // 2
        oy = (ch - dh) // 2
        self._layout_canvas.delete("all")
        self._layout_canvas.image = tk_img
        self._layout_canvas.create_image(ox, oy, anchor="nw", image=tk_img)

    def _build_partial_layout(self) -> Image.Image:
        if not TEMPLATE_PATH.exists():
            # Fallback: white canvas with photo
            layout = Image.new("RGB", (1800, 1250), "white")
        else:
            layout = Image.open(TEMPLATE_PATH).convert("RGB")

        draw = ImageDraw.Draw(layout)

        if self._photo_img is not None:
            photo_boxes = [
                (96,  53, 510,  588),
                (530, 53, 953,  588),
                (96,  623, 510, 1159),
                (530, 623, 953, 1159),
            ]
            for box in photo_boxes:
                x1, y1, x2, y2 = box
                cell = self._fit_image(self._photo_img, x2 - x1, y2 - y1)
                layout.paste(cell, (x1, y1))

        qr_box   = (self._cfg.get("qr_x1",   997), self._cfg.get("qr_y1",   213),
                    self._cfg.get("qr_x2",  1233), self._cfg.get("qr_y2",   387))
        code_box = (self._cfg.get("code_x1",  976), self._cfg.get("code_y1", 507),
                    self._cfg.get("code_x2", 1790), self._cfg.get("code_y2", 600))
        sig_box  = (self._cfg.get("sig_x1", 1258), self._cfg.get("sig_y1",  274),
                    self._cfg.get("sig_x2", 1578), self._cfg.get("sig_y2",  387))

        if self._request_id:
            size = min(qr_box[2] - qr_box[0], qr_box[3] - qr_box[1]) - 12
            qr_img = self._make_qr(self._request_id, size)
            qx = qr_box[0] + ((qr_box[2] - qr_box[0]) - qr_img.width)  // 2
            qy = qr_box[1] + ((qr_box[3] - qr_box[1]) - qr_img.height) // 2
            layout.paste(qr_img, (qx, qy))

        # Zone code/date
        bw = code_box[2] - code_box[0]
        bh = code_box[3] - code_box[1]
        date_str = (self._capture_date or datetime.now()).strftime("%d / %m / %Y")

        if self._request_id:
            f_date = self._get_font(18)
            f_code = self._get_font(24, bold=True)
            tb_date = draw.textbbox((0, 0), date_str,         font=f_date)
            tb_code = draw.textbbox((0, 0), self._request_id, font=f_code)
            dh_date = tb_date[3] - tb_date[1]
            dh_code = tb_code[3] - tb_code[1]
            y0 = code_box[1] + (bh - dh_date - 6 - dh_code) // 2
            draw.text((code_box[0] + (bw - (tb_date[2] - tb_date[0])) // 2, y0),
                      date_str, font=f_date, fill="#666666")
            draw.text((code_box[0] + (bw - (tb_code[2] - tb_code[0])) // 2, y0 + dh_date + 6),
                      self._request_id, font=f_code, fill="#111111")
        else:
            f_date = self._get_font(26, bold=True)
            tb = draw.textbbox((0, 0), date_str, font=f_date)
            draw.text((code_box[0] + (bw - (tb[2] - tb[0])) // 2,
                       code_box[1] + (bh - (tb[3] - tb[1])) // 2),
                      date_str, font=f_date, fill="#222222")

        # Signature
        if self._sig_img is not None:
            sig_fit = self._fit_image(
                self._sig_img,
                max(1, sig_box[2] - sig_box[0] - 6),
                max(1, sig_box[3] - sig_box[1] - 10)
            )
            sx = sig_box[0] + ((sig_box[2] - sig_box[0]) - sig_fit.width)  // 2
            sy = sig_box[1] + ((sig_box[3] - sig_box[1]) - sig_fit.height) // 2
            layout.paste(sig_fit, (sx, sy))

        return layout

    def _send_to_ants(self):
        if self._photo_img is None:
            self._log("Erreur : aucune photo.")
            return
        if not API_KEY:
            self._log("Erreur : EPHOTO_API_KEY manquant dans .env")
            from tkinter import messagebox
            messagebox.showerror("Clé API manquante",
                                 "Ajoutez EPHOTO_API_KEY dans le fichier .env")
            return

        self._send_btn.config(state="disabled")
        thread = threading.Thread(target=self._do_send, daemon=True)
        thread.start()

    def _do_send(self):
        try:
            out = Path("exports")
            out.mkdir(exist_ok=True)
            ts = int(time.time())

            photo_path = out / f"client_photo_{ts}.jpg"
            sig_path   = out / f"client_sig_{ts}.jpg"

            self._photo_img.save(photo_path, "JPEG", quality=95)
            self.root.after(0, lambda: self._log("Photo sauvegardée."))

            # Signature — cadre blanc 521×134 (ratio 4:1 ANTS obligatoire)
            sig_raw = self._sig_img if self._sig_img is not None else Image.new("RGB", (521, 134), "white")
            sig_img = self._fit_image(sig_raw, 521, 134)
            sig_img.save(sig_path, "JPEG", quality=95)
            self.root.after(0, lambda: self._log("Signature sauvegardée."))

            # POST create
            self.root.after(0, lambda: self._log("Création de la demande ePhoto…"))
            headers = {
                "Authorization":  f"Bearer {API_KEY}",
                "Content-Type":   "application/json",
                "Idempotency-Key": str(uuid.uuid4()),
            }
            payload = {"metadata": {"clientRef": f"client-{ts}", "source": "ephoto-client-v1"}}
            resp = requests.post(f"{API_BASE}/ephotos", json=payload,
                                 headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            req_id   = data.get("ephotoRequestId")
            uploads  = data.get("uploads", {})
            photo_url = uploads.get("photo",     {}).get("putUrl")
            sig_url   = uploads.get("signature", {}).get("putUrl")

            if not req_id or not photo_url or not sig_url:
                raise RuntimeError(f"Réponse API inattendue : {data}")

            self._request_id = req_id
            self.root.after(0, lambda: self._log(f"Demande créée : {req_id}"))

            # Upload photo
            self.root.after(0, lambda: self._log("Upload photo…"))
            self._upload(photo_url, photo_path)
            self.root.after(0, lambda: self._log("Photo envoyée."))

            # Upload signature
            self.root.after(0, lambda: self._log("Upload signature…"))
            self._upload(sig_url, sig_path)
            self.root.after(0, lambda: self._log("Signature envoyée."))

            # Save layout
            layout = self._build_partial_layout()
            layout_path = out / f"client_layout_{ts}.jpg"
            layout.save(layout_path, "JPEG", quality=95)

            self.root.after(0, lambda: self._log(f"Layout exporté : {layout_path.name}"))
            self.root.after(0, lambda: self._on_send_success(req_id, layout_path))

        except Exception as exc:
            err = str(exc)
            self.root.after(0, lambda: self._log(f"ERREUR : {err}"))
            self.root.after(0, lambda: self._send_btn.config(state="normal"))

    def _upload(self, url: str, path: Path):
        data = path.read_bytes()
        r = requests.put(url, data=data,
                         headers={"Content-Type": "image/jpeg",
                                  "Content-Length": str(len(data))},
                         timeout=60)
        if not r.ok:
            raise RuntimeError(f"Upload refusé ({r.status_code}): {r.text[:300]}")

    def _on_send_success(self, req_id: str, layout_path: Path):
        self._refresh_layout_preview()
        self._log(f"✓ Envoi terminé !")
        self._log(f"Identifiant : {req_id}")
        from tkinter import messagebox
        messagebox.showinfo(
            "Envoi réussi",
            f"Votre dossier a été transmis à l'ANTS.\n\nIdentifiant : {req_id}\n\nLayout : {layout_path.name}"
        )

    # ── phone server ──────────────────────────

    def _start_phone_server(self):
        _UploadHandler.callback = self._on_phone_photo
        try:
            server = ThreadingHTTPServer(("0.0.0.0", PHONE_PORT), _UploadHandler)
            self._phone_server = server
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
        except Exception as exc:
            self._phone_server = None

    def _on_phone_photo(self, img: Image.Image):
        self.root.after(0, lambda: self._set_photo(img))

    def _set_photo(self, img: Image.Image):
        self._photo_orig    = img.convert("RGB")
        self._photo_orig    = ImageOps.exif_transpose(self._photo_orig)
        self._photo_src     = self._photo_orig.copy()
        self._capture_date  = datetime.now()
        self._reset_adjustments()
        self.root.after(0, self._show_capture_confirm)

    def _show_capture_confirm(self):
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()

        win = tk.Toplevel(self.root)
        win.title("Confirmer la photo")
        win.configure(bg=C["panel"])
        win.resizable(True, True)
        win.grab_set()
        win.geometry(f"{sw}x{sh}+0+0")
        win.state("zoomed")  # plein écran Windows

        def confirm():
            win.grab_release()
            win.destroy()
            self._auto_remove_bg()

        def retry():
            win.grab_release()
            win.destroy()
            self._photo_img  = None
            self._photo_orig = None
            self._show_step(0)

        # Barre du bas fixe
        bar = tk.Frame(win, bg=C["header"], height=70)
        bar.pack(side="bottom", fill="x")
        bar.pack_propagate(False)
        tk.Label(bar, text="Utiliser cette photo ?",
                 bg=C["header"], fg="white",
                 font=("Arial", 13, "bold")).pack(side="left", padx=24)
        tk.Button(bar, text="↺  Reprendre",
                  font=("Arial", 12, "bold"), bg=C["danger"], fg="white",
                  relief="flat", padx=20, pady=10,
                  command=retry).pack(side="right", padx=(8, 20), pady=12)
        tk.Button(bar, text="✓  Oui, continuer",
                  font=("Arial", 12, "bold"), bg=C["accent"], fg="white",
                  relief="flat", padx=20, pady=10,
                  command=confirm).pack(side="right", padx=(0, 8), pady=12)

        # Canvas image — remplit tout l'espace restant
        canvas = tk.Canvas(win, bg="#1a1a2e", highlightthickness=0)
        canvas.pack(fill="both", expand=True)

        orig = (self._photo_src or self._photo_orig).copy()

        def _draw(_event=None):
            cw = max(1, canvas.winfo_width())
            ch = max(1, canvas.winfo_height())
            scale = min(cw / orig.width, ch / orig.height)
            dw = max(1, int(orig.width  * scale))
            dh = max(1, int(orig.height * scale))
            disp = orig.resize((dw, dh), Image.LANCZOS)
            tk_img = ImageTk.PhotoImage(disp)
            canvas.image = tk_img
            canvas.delete("all")
            canvas.create_image((cw - dw) // 2, (ch - dh) // 2,
                                 anchor="nw", image=tk_img)

        canvas.bind("<Configure>", lambda e: win.after(30, _draw))

    def _auto_remove_bg(self):
        def _after_rembg():
            # 1. Afficher step 1 immédiatement (rembg est terminé)
            self._show_step(1)
            # 2. Lancer l'auto-centrage en arrière-plan : met à jour sliders + re-render quand c'est prêt
            self.root.after(200, self._auto_align)

        if new_session is None or rembg_remove is None or not BG_MODEL_PATH.exists():
            self._photo_src = self._photo_orig.copy() if self._photo_orig else None
            self._reset_adjustments()
            self._show_step(1)
            self.root.after(200, self._auto_align)
            return
        self._remove_bg(on_done=_after_rembg)

    # ── restart ───────────────────────────────

    # ── config ────────────────────────────────

    def _load_cfg(self) -> dict:
        try:
            if SETTINGS_PATH.exists():
                data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
                merged = dict(CFG_DEFAULTS)
                merged.update(data)
                return merged
        except Exception:
            pass
        return dict(CFG_DEFAULTS)

    def _save_cfg(self):
        try:
            SETTINGS_PATH.write_text(
                json.dumps(self._cfg, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
        except Exception as exc:
            from tkinter import messagebox
            messagebox.showerror("Sauvegarde config", str(exc))

    def _ask_pin(self):
        win = tk.Toplevel(self.root)
        win.title("Code configuration")
        win.configure(bg=C["panel"])
        win.resizable(False, False)
        win.grab_set()
        win.update_idletasks()
        w, h = 300, 420
        x = self.root.winfo_rootx() + (self.root.winfo_width()  - w) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2
        win.geometry(f"{w}x{h}+{x}+{y}")

        tk.Label(win, text="⚙  Configuration",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 13, "bold")).pack(pady=(20, 4))
        tk.Label(win, text="Saisir le code d'accès",
                 bg=C["panel"], fg=C["muted"],
                 font=("Arial", 10)).pack(pady=(0, 12))

        # Affichage masqué du code saisi
        entered = []
        dots_var = tk.StringVar(value="")
        dots_lbl = tk.Label(win, textvariable=dots_var,
                            bg="#f0f4f8", fg=C["text"],
                            font=("Arial", 28), width=8,
                            relief="solid", bd=1)
        dots_lbl.pack(pady=(0, 6))

        error_var = tk.StringVar(value="")
        tk.Label(win, textvariable=error_var,
                 bg=C["panel"], fg=C["danger"],
                 font=("Arial", 9)).pack(pady=(0, 8))

        def _refresh():
            dots_var.set("●" * len(entered) + "○" * (4 - len(entered)))

        def _press(digit):
            if len(entered) >= 4:
                return
            entered.append(str(digit))
            _refresh()
            if len(entered) == 4:
                win.after(120, _validate)

        def _delete():
            if entered:
                entered.pop()
                _refresh()
                error_var.set("")

        def _validate():
            code = "".join(entered)
            expected = str(self._cfg.get("config_pin", "1234"))
            if code == expected:
                win.grab_release()
                win.destroy()
                self._open_settings()
            else:
                error_var.set("Code incorrect — réessayez")
                entered.clear()
                _refresh()

        # Pavé numérique
        pad = tk.Frame(win, bg=C["panel"])
        pad.pack()

        BTN_W, BTN_H = 5, 1
        PAD_FONT = ("Arial", 18, "bold")

        def _btn(parent, text, cmd, row, col, fg=C["text"], bg="#f0f4f8"):
            tk.Button(parent, text=text, font=PAD_FONT,
                      bg=bg, fg=fg, relief="flat", bd=0,
                      width=BTN_W, height=BTN_H,
                      activebackground="#dde3ea",
                      command=cmd
                      ).grid(row=row, column=col, padx=3, pady=3,
                             ipadx=4, ipady=8)

        for i, digit in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 9]):
            _btn(pad, str(digit), lambda d=digit: _press(d),
                 row=i // 3, col=i % 3)

        _btn(pad, "⌫",   _delete,         row=3, col=0, fg=C["danger"])
        _btn(pad, "0",   lambda: _press(0), row=3, col=1)
        _btn(pad, "✕",
             lambda: [win.grab_release(), win.destroy()],
             row=3, col=2, fg=C["muted"])

        _refresh()

        # Raccourci clavier depuis le pavé numérique physique
        def _on_key(event):
            if event.char.isdigit():
                _press(int(event.char))
            elif event.keysym in ("BackSpace", "Delete"):
                _delete()
            elif event.keysym == "Escape":
                win.grab_release(); win.destroy()
        win.bind("<Key>", _on_key)
        win.focus_set()

    def _open_settings(self):
        import tkinter.ttk as ttk

        win = tk.Toplevel(self.root)
        win.title("⚙  Configuration")
        win.configure(bg=C["panel"])
        win.resizable(True, True)
        win.geometry("780x620")
        win.grab_set()
        win.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width()  - 780) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - 620) // 2
        win.geometry(f"780x620+{x}+{y}")

        # ── variables Tk ──────────────────────
        v = {}
        for k, default in CFG_DEFAULTS.items():
            val = self._cfg.get(k, default)
            if isinstance(default, float):
                v[k] = tk.DoubleVar(value=val)
            elif isinstance(default, int):
                v[k] = tk.IntVar(value=val)
            else:
                v[k] = tk.StringVar(value=str(val))

        # ── notebook ──────────────────────────
        nb = ttk.Notebook(win)
        nb.pack(fill="both", expand=True, padx=12, pady=(12, 4))

        style = ttk.Style()
        style.configure("TNotebook.Tab", font=("Arial", 10, "bold"), padding=[10, 6])

        def _tab(label):
            f = tk.Frame(nb, bg=C["panel"])
            nb.add(f, text=label)
            return f

        def _row(parent, row, label, widget_fn):
            tk.Label(parent, text=label, bg=C["panel"], fg=C["text"],
                     font=("Arial", 10), anchor="w", width=28
                     ).grid(row=row, column=0, sticky="w", padx=(14, 6), pady=5)
            widget_fn(parent, row)

        def _entry(key):
            def _make(parent, row):
                e = tk.Entry(parent, textvariable=v[key], width=32,
                             font=("Arial", 10), relief="solid", bd=1)
                e.grid(row=row, column=1, sticky="ew", padx=(0, 14), pady=5)
            return _make

        def _slider(key, frm, to, res):
            def _make(parent, row):
                frm2 = tk.Frame(parent, bg=C["panel"])
                frm2.grid(row=row, column=1, sticky="ew", padx=(0, 14), pady=5)
                s = tk.Scale(frm2, variable=v[key], from_=frm, to=to, resolution=res,
                             orient="horizontal", length=240, bg=C["panel"],
                             highlightthickness=0, troughcolor="#e5e7eb")
                s.pack(side="left")
                lbl = tk.Label(frm2, textvariable=v[key], bg=C["panel"],
                               fg=C["muted"], font=("Arial", 9), width=6)
                lbl.pack(side="left", padx=4)
            return _make

        def _color_row(parent, row, label, rk, gk, bk):
            tk.Label(parent, text=label, bg=C["panel"], fg=C["text"],
                     font=("Arial", 10), anchor="w", width=28
                     ).grid(row=row, column=0, sticky="w", padx=(14, 6), pady=5)
            frm2 = tk.Frame(parent, bg=C["panel"])
            frm2.grid(row=row, column=1, sticky="ew", padx=(0, 14), pady=5)
            for lbl_txt, vk in (("R", rk), ("G", gk), ("B", bk)):
                tk.Label(frm2, text=lbl_txt, bg=C["panel"], fg=C["muted"],
                         font=("Arial", 9)).pack(side="left")
                tk.Spinbox(frm2, textvariable=v[vk], from_=0, to=255, width=4,
                           font=("Arial", 10)).pack(side="left", padx=(0, 8))

        # ── onglet API ────────────────────────
        t_api = _tab("🔑  API")
        t_api.columnconfigure(1, weight=1)
        _row(t_api, 0, "Clé API (EPHOTO_API_KEY)", _entry("api_key"))
        _row(t_api, 1, "URL de base",               _entry("api_base"))
        _row(t_api, 2, "Port téléphone",             _slider("phone_port", 1024, 65535, 1))
        tk.Label(t_api, text="⚠ La clé est aussi chargée depuis le fichier .env au démarrage.",
                 bg=C["panel"], fg=C["muted"], font=("Arial", 8),
                 wraplength=560, justify="left").grid(
                 row=3, column=0, columnspan=2, padx=14, pady=(0, 8), sticky="w")

        # Code PIN
        tk.Frame(t_api, bg=C["border"], height=1).grid(
            row=4, column=0, columnspan=2, sticky="ew", padx=14, pady=6)
        tk.Label(t_api, text="🔒  Code d'accès aux réglages",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 10, "bold")).grid(
                 row=5, column=0, columnspan=2, sticky="w", padx=14, pady=(0,4))
        tk.Label(t_api, text="Code PIN (4 chiffres)", bg=C["panel"], fg=C["text"],
                 font=("Arial", 10), anchor="w", width=28
                 ).grid(row=6, column=0, sticky="w", padx=(14, 6), pady=5)
        pin_frame = tk.Frame(t_api, bg=C["panel"])
        pin_frame.grid(row=6, column=1, sticky="w", padx=(0, 14))
        pin_entry = tk.Entry(pin_frame, textvariable=v["config_pin"],
                             width=8, font=("Arial", 14), show="●",
                             relief="solid", bd=1, justify="center")
        pin_entry.pack(side="left")
        show_var = tk.BooleanVar(value=False)
        def _toggle_show():
            pin_entry.config(show="" if show_var.get() else "●")
        tk.Checkbutton(pin_frame, text="Afficher", variable=show_var,
                       bg=C["panel"], fg=C["muted"], font=("Arial", 9),
                       command=_toggle_show).pack(side="left", padx=6)
        tk.Label(t_api, text="Code par défaut : 1234",
                 bg=C["panel"], fg=C["muted"], font=("Arial", 8)).grid(
                 row=7, column=1, sticky="w", padx=(0, 14))

        # ── onglet Détourage ──────────────────
        t_bg = _tab("🎨  Détourage")
        t_bg.columnconfigure(1, weight=1)
        models = ["birefnet-general-lite", "birefnet-general", "u2net", "u2net_human_seg", "isnet-general-use"]
        tk.Label(t_bg, text="Modèle rembg", bg=C["panel"], fg=C["text"],
                 font=("Arial", 10), anchor="w", width=28
                 ).grid(row=0, column=0, sticky="w", padx=(14, 6), pady=5)
        ttk.Combobox(t_bg, textvariable=v["bg_model"], values=models, width=30,
                     font=("Arial", 10), state="readonly"
                     ).grid(row=0, column=1, sticky="ew", padx=(0, 14), pady=5)
        _color_row(t_bg, 1, "Couleur fond (RVB)", "bg_gray_r", "bg_gray_g", "bg_gray_b")
        _row(t_bg, 2, "Intensité CLAHE (0–1)",  _slider("clahe_intensity", 0.0, 1.0, 0.01))
        _row(t_bg, 3, "Fondu bord (matte)",       _slider("matte_amount",   0.0, 4.0, 0.05))

        # ── onglet Centrage IA ────────────────
        t_ai = _tab("🤖  Centrage IA")
        t_ai.columnconfigure(1, weight=1)
        _row(t_ai, 0, "Zoom max IA (fit_points)",  _slider("ai_zoom_max",    0.5, 4.0, 0.05))
        _row(t_ai, 1, "Zoom max fallback",          _slider("auto_zoom_max",  0.5, 4.0, 0.05))
        _row(t_ai, 2, "Marge haut tête (%)",        _slider("ai_head_top",    0.0, 0.6, 0.01))
        _row(t_ai, 3, "Marge bas tête (%)",         _slider("ai_head_bot",    0.0, 0.4, 0.01))
        _row(t_ai, 4, "Marge côtés tête (%)",       _slider("ai_head_side",   0.0, 0.5, 0.01))
        _row(t_ai, 5, "Ratio hauteur guide tête",   _slider("ai_head_h_ratio",0.5, 1.0, 0.01))
        _row(t_ai, 6, "Ratio largeur guide tête",   _slider("ai_head_w_ratio",0.5, 1.0, 0.01))

        # ── onglet Guides visuels ─────────────
        t_g = _tab("📐  Guides visuels")
        t_g.columnconfigure(1, weight=1)
        _row(t_g, 0, "Hauteur ovale visage (%H)", _slider("guide_face_height", 0.4, 1.0, 0.01))
        _row(t_g, 1, "Ratio largeur ovale",        _slider("guide_face_aspect", 0.4, 1.2, 0.01))
        _row(t_g, 2, "Bande yeux — haut (%H)",     _slider("guide_eye_top",     0.2, 0.6, 0.005))
        _row(t_g, 3, "Bande yeux — bas (%H)",      _slider("guide_eye_bot",     0.3, 0.7, 0.005))

        # ── onglet Sources ────────────────────
        t_src = _tab("📷  Sources")
        t_src.columnconfigure(1, weight=1)

        tk.Label(t_src, text="Sources d'acquisition disponibles",
                 bg=C["panel"], fg=C["text"], font=("Arial", 11, "bold")
                 ).grid(row=0, column=0, columnspan=2, sticky="w", padx=14, pady=(14, 6))

        tk.Frame(t_src, bg=C["border"], height=1).grid(
            row=1, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 10))

        src_rows = [
            ("source_webcam", "📷  Webcam",
             "Permet la prise de vue via la caméra connectée au poste."),
            ("source_file",   "🖼  Fichier image",
             "Permet d'ouvrir un fichier photo depuis le disque."),
            ("source_phone",  "📱  Téléphone (Wi-Fi)",
             "Permet la réception de photo depuis l'application mobile."),
        ]
        for i, (key, label, hint) in enumerate(src_rows):
            row_base = 2 + i * 3
            cb = tk.Checkbutton(t_src, text=label, variable=v[key],
                                bg=C["panel"], fg=C["text"],
                                activebackground=C["panel"],
                                font=("Arial", 11, "bold"),
                                selectcolor=C["panel"])
            cb.grid(row=row_base, column=0, columnspan=2, sticky="w",
                    padx=14, pady=(8, 0))
            tk.Label(t_src, text=hint, bg=C["panel"], fg=C["muted"],
                     font=("Arial", 9), anchor="w"
                     ).grid(row=row_base + 1, column=0, columnspan=2,
                            sticky="w", padx=32, pady=(0, 2))
            tk.Frame(t_src, bg=C["border"], height=1).grid(
                row=row_base + 2, column=0, columnspan=2,
                sticky="ew", padx=14)

        # Décompte webcam
        row_cntd = 2 + len(src_rows) * 3
        tk.Label(t_src, text="⏱  Décompte webcam (secondes)",
                 bg=C["panel"], fg=C["text"], font=("Arial", 11, "bold")
                 ).grid(row=row_cntd, column=0, columnspan=2, sticky="w",
                        padx=14, pady=(16, 4))
        tk.Label(t_src,
                 text="Durée du compte à rebours avant la capture automatique (0 = immédiat).",
                 bg=C["panel"], fg=C["muted"], font=("Arial", 9)
                 ).grid(row=row_cntd + 1, column=0, columnspan=2,
                        sticky="w", padx=32, pady=(0, 6))
        _row(t_src, row_cntd + 2, "Secondes (0–10)",
             _slider("webcam_countdown", 0, 10, 1))

        # ── onglet Zones layout ───────────────
        t_z = _tab("📍  Zones layout")
        t_z.columnconfigure(0, weight=1)
        t_z.columnconfigure(1, weight=1)

        # Panneau gauche : spinboxes
        left_z = tk.Frame(t_z, bg=C["panel"])
        left_z.grid(row=0, column=0, sticky="nsew", padx=(10, 4), pady=8)

        # Aperçu droite
        right_z = tk.Frame(t_z, bg="#1a1a2e")
        right_z.grid(row=0, column=1, sticky="nsew", padx=(4, 10), pady=8)
        preview_c = tk.Canvas(right_z, bg="#1a1a2e", highlightthickness=0,
                              width=260, height=360)
        preview_c.pack(fill="both", expand=True)

        # Couleurs des zones dans l'aperçu
        ZONE_COLORS = {
            "sig":  "#3b82f6",   # bleu
            "qr":   "#f59e0b",   # orange
            "code": "#10b981",   # vert
        }
        ZONE_LABELS = {
            "sig":  "Signature",
            "qr":   "QR Code",
            "code": "Code / Date",
        }

        def _spin_group(parent, row_start, zone, label, color):
            """Groupe x1/y1/x2/y2 pour une zone."""
            hdr = tk.Frame(parent, bg=color, height=3)
            hdr.grid(row=row_start, column=0, columnspan=6, sticky="ew",
                     pady=(10 if row_start > 0 else 2, 0))
            tk.Label(parent, text=label, bg=C["panel"], fg=color,
                     font=("Arial", 10, "bold")
                     ).grid(row=row_start+1, column=0, columnspan=6,
                            sticky="w", pady=(2, 4))
            coords = [("x1", f"{zone}_x1"), ("y1", f"{zone}_y1"),
                      ("x2", f"{zone}_x2"), ("y2", f"{zone}_y2")]
            for col, (lbl, key) in enumerate(coords):
                tk.Label(parent, text=lbl, bg=C["panel"], fg=C["muted"],
                         font=("Arial", 8)).grid(row=row_start+2, column=col*2,
                                                  sticky="e", padx=(6, 1))
                sp = tk.Spinbox(parent, textvariable=v[key], from_=0, to=3000,
                                width=5, font=("Arial", 9),
                                command=lambda: _refresh_preview())
                sp.grid(row=row_start+2, column=col*2+1, sticky="w", padx=(0, 4))
                sp.bind("<KeyRelease>", lambda _e: win.after(80, _refresh_preview))

        _spin_group(left_z, 0,  "sig",  "🖊  Signature",    ZONE_COLORS["sig"])
        _spin_group(left_z, 3,  "qr",   "🔲  QR Code",      ZONE_COLORS["qr"])
        _spin_group(left_z, 6,  "code", "📅  Code / Date",  ZONE_COLORS["code"])

        tk.Label(left_z,
                 text="Coordonnées dans l'image template originale\n(en pixels, avant mise à l'échelle)",
                 bg=C["panel"], fg=C["muted"], font=("Arial", 8),
                 justify="left"
                 ).grid(row=9, column=0, columnspan=6, sticky="w",
                        padx=6, pady=(12, 0))

        # ── Aperçu interactif ─────────────────
        # cache = None  ou  (tk_img, tscale, tox, toy, cw, ch)
        _pcache     = [None]
        _drag_state = [None]   # {zone, mode, mx0, my0, box0}
        H = 7                  # taille poignée (pixels canvas)

        # ── helpers coordonnées ───────────────
        def _scale():
            c = _pcache[0]; return c[1] if c else 1.0

        def _t2c(tx, ty):
            c = _pcache[0]
            if c is None:
                return 0, 0
            _, tscale, tox, toy, _, _ = c
            return int(tx * tscale) + tox, int(ty * tscale) + toy

        def _zone_canvas_box(zone):
            cx1, cy1 = _t2c(v[f"{zone}_x1"].get(), v[f"{zone}_y1"].get())
            cx2, cy2 = _t2c(v[f"{zone}_x2"].get(), v[f"{zone}_y2"].get())
            return cx1, cy1, cx2, cy2

        # ── hit-test ──────────────────────────
        def _hit(mx, my):
            for zone in ZONE_COLORS:
                cx1, cy1, cx2, cy2 = _zone_canvas_box(zone)
                # coins
                for mode, hx, hy in (("nw",cx1,cy1),("ne",cx2,cy1),
                                      ("sw",cx1,cy2),("se",cx2,cy2)):
                    if abs(mx-hx)<=H and abs(my-hy)<=H:
                        return zone, mode
                # bords
                in_x = cx1-H <= mx <= cx2+H
                in_y = cy1-H <= my <= cy2+H
                if in_x and in_y:
                    if abs(mx-cx1)<=H: return zone, "w"
                    if abs(mx-cx2)<=H: return zone, "e"
                    if abs(my-cy1)<=H: return zone, "n"
                    if abs(my-cy2)<=H: return zone, "s"
                    if cx1<=mx<=cx2 and cy1<=my<=cy2:
                        return zone, "move"
            return None, None

        # ── dessin ────────────────────────────
        def _refresh_preview(*_):
            if not preview_c.winfo_exists():
                return
            cw = preview_c.winfo_width()
            ch = preview_c.winfo_height()
            if cw < 10 or ch < 10:
                win.after(120, _refresh_preview)
                return

            cached = _pcache[0]
            if cached is None or cached[4] != cw or cached[5] != ch:
                if TEMPLATE_PATH.exists():
                    try:
                        tmpl = Image.open(TEMPLATE_PATH).convert("RGB")
                    except Exception:
                        tmpl = Image.new("RGB", (1800, 1250), "#f0f0f0")
                else:
                    tmpl = Image.new("RGB", (1800, 1250), "#f0f0f0")
                tscale = min(cw / tmpl.width, ch / tmpl.height)
                tw = max(1, int(tmpl.width  * tscale))
                th = max(1, int(tmpl.height * tscale))
                tox = (cw - tw) // 2;  toy = (ch - th) // 2
                tk_img = ImageTk.PhotoImage(tmpl.resize((tw, th), Image.LANCZOS))
                _pcache[0] = (tk_img, tscale, tox, toy, cw, ch)
            else:
                tk_img = cached[0]

            preview_c.delete("all")
            preview_c.image = tk_img
            preview_c.create_image(_pcache[0][2], _pcache[0][3],
                                   anchor="nw", image=tk_img)

            active_zone = _drag_state[0]["zone"] if _drag_state[0] else None
            for zone, color in ZONE_COLORS.items():
                try:
                    cx1, cy1, cx2, cy2 = _zone_canvas_box(zone)
                    lw = 3 if zone == active_zone else 2
                    preview_c.create_rectangle(cx1, cy1, cx2, cy2,
                                               outline=color, width=lw)
                    # label
                    font_sz = max(6, int(_scale() * 18))
                    preview_c.create_text(cx1+3, cy1+2, anchor="nw",
                                          text=ZONE_LABELS[zone], fill=color,
                                          font=("Arial", font_sz, "bold"))
                    # poignées aux 4 coins
                    for hx, hy in ((cx1,cy1),(cx2,cy1),(cx1,cy2),(cx2,cy2)):
                        preview_c.create_rectangle(hx-H, hy-H, hx+H, hy+H,
                                                   fill=color, outline="white",
                                                   width=1)
                except Exception:
                    pass

        # ── souris ────────────────────────────
        _CURSORS = {
            "move":"fleur", "nw":"size_nw_se", "se":"size_nw_se",
            "ne":"size_ne_sw", "sw":"size_ne_sw",
            "n":"sb_v_double_arrow", "s":"sb_v_double_arrow",
            "e":"sb_h_double_arrow", "w":"sb_h_double_arrow",
        }

        def _on_press(event):
            zone, mode = _hit(event.x, event.y)
            if zone is None:
                _drag_state[0] = None; return
            _drag_state[0] = {
                "zone": zone, "mode": mode,
                "mx0": event.x, "my0": event.y,
                "box0": (v[f"{zone}_x1"].get(), v[f"{zone}_y1"].get(),
                         v[f"{zone}_x2"].get(), v[f"{zone}_y2"].get()),
            }

        def _on_drag(event):
            st = _drag_state[0]
            if st is None: return
            zone = st["zone"]; mode = st["mode"]
            ts = _scale()
            dx = (event.x - st["mx0"]) / ts
            dy = (event.y - st["my0"]) / ts
            x1, y1, x2, y2 = st["box0"]
            if mode == "move":
                w = x2-x1; h = y2-y1
                nx1 = max(0, x1+dx); ny1 = max(0, y1+dy)
                v[f"{zone}_x1"].set(int(nx1));   v[f"{zone}_y1"].set(int(ny1))
                v[f"{zone}_x2"].set(int(nx1+w)); v[f"{zone}_y2"].set(int(ny1+h))
            else:
                nx1,ny1,nx2,ny2 = x1,y1,x2,y2
                if "w" in mode: nx1 = min(x1+dx, x2-10)
                if "e" in mode: nx2 = max(x2+dx, x1+10)
                if "n" in mode: ny1 = min(y1+dy, y2-10)
                if "s" in mode: ny2 = max(y2+dy, y1+10)
                v[f"{zone}_x1"].set(int(max(0,nx1))); v[f"{zone}_y1"].set(int(max(0,ny1)))
                v[f"{zone}_x2"].set(int(max(0,nx2))); v[f"{zone}_y2"].set(int(max(0,ny2)))
            _refresh_preview()

        def _on_release(_event):
            _drag_state[0] = None
            _refresh_preview()

        def _on_motion(event):
            _, mode = _hit(event.x, event.y)
            preview_c.config(cursor=_CURSORS.get(mode, ""))

        def _invalidate_and_refresh(_e=None):
            _pcache[0] = None
            _refresh_preview()

        preview_c.bind("<ButtonPress-1>",   _on_press)
        preview_c.bind("<B1-Motion>",       _on_drag)
        preview_c.bind("<ButtonRelease-1>", _on_release)
        preview_c.bind("<Motion>",          _on_motion)
        preview_c.bind("<Configure>", lambda _e: win.after(60, _invalidate_and_refresh))
        t_z.bind("<Configure>",       lambda _e: win.after(60, _invalidate_and_refresh))

        # ── boutons bas ───────────────────────
        bar2 = tk.Frame(win, bg=C["panel"])
        bar2.pack(fill="x", padx=12, pady=(4, 12))

        def _reset_defaults():
            for k, default in CFG_DEFAULTS.items():
                try:
                    v[k].set(default)
                except Exception:
                    pass

        def _apply():
            for k in CFG_DEFAULTS:
                try:
                    self._cfg[k] = v[k].get()
                except Exception:
                    pass
            # Appliquer clé API immédiatement
            global API_KEY, API_BASE
            if self._cfg["api_key"]:
                API_KEY = self._cfg["api_key"]
            API_BASE = self._cfg["api_base"]
            self._save_cfg()
            # Invalider la session rembg si le modèle a changé
            self._bg_session = None
            win.grab_release()
            win.destroy()
            # Rafraîchir les guides si on est en step 1
            if self._step == 1:
                self._render_step1_photo()

        tk.Button(bar2, text="↺  Réinitialiser",
                  font=("Arial", 10), bg="#e5e7eb", fg=C["text"],
                  relief="flat", padx=12, pady=6,
                  command=_reset_defaults).pack(side="left")
        tk.Button(bar2, text="✕  Annuler",
                  font=("Arial", 10), bg="#e5e7eb", fg=C["text"],
                  relief="flat", padx=12, pady=6,
                  command=lambda: [win.grab_release(), win.destroy()]
                  ).pack(side="right", padx=(8, 0))
        tk.Button(bar2, text="✓  Appliquer",
                  font=("Arial", 11, "bold"), bg=C["accent"], fg="white",
                  relief="flat", padx=16, pady=6,
                  command=_apply).pack(side="right")

    def _reset_adjustments(self):
        self.zoom.set(1.0)
        self.offset_x.set(0)
        self.offset_y.set(0)
        self.rotation.set(0.0)

    def _full_restart(self):
        self._photo_img  = None
        self._photo_src  = None
        self._photo_orig = None
        self._sig_img    = None
        self._request_id = None
        self._reset_adjustments()
        self._show_step(0)

    # ── helpers ───────────────────────────────

    def _fit_image(self, image: Image.Image, width: int, height: int) -> Image.Image:
        img   = image.copy()
        ratio = min(width / img.width, height / img.height)
        rw    = max(1, int(img.width  * ratio))
        rh    = max(1, int(img.height * ratio))
        img   = img.resize((rw, rh), Image.LANCZOS)
        frame = Image.new("RGB", (width, height), "white")
        frame.paste(img, ((width - rw) // 2, (height - rh) // 2))
        return frame

    def _make_qr(self, payload: str, size: int = 180) -> Image.Image:
        qr = qrcode.QRCode(version=None,
                           error_correction=qrcode.constants.ERROR_CORRECT_M,
                           box_size=10, border=2)
        qr.add_data(payload)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        if img.size != (size, size):
            img = img.resize((size, size), Image.NEAREST)
        return img

    def _get_font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        candidates = [
            "arialbd.ttf" if bold else "arial.ttf",
            "seguisb.ttf" if bold else "segoeui.ttf",
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        ]
        for name in candidates:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    def _make_icon(self, key: str, size=(40, 36)) -> ImageTk.PhotoImage:
        w, h = size
        img  = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d    = ImageDraw.Draw(img)
        if key == "camera":
            d.rectangle([4, 8, w - 4, h - 6], outline="white", width=2)
            d.ellipse([w // 2 - 7, h // 2 - 7, w // 2 + 7, h // 2 + 7],
                      outline="white", width=2)
            d.rectangle([w - 14, 4, w - 6, 10], fill="white")
        elif key == "phone":
            d.rounded_rectangle([8, 2, w - 8, h - 2], radius=4,
                                 outline="white", width=2)
            d.ellipse([w // 2 - 2, h - 8, w // 2 + 2, h - 4], fill="white")
        elif key == "file":
            d.rectangle([6, 2, w - 10, h - 2], outline="white", width=2)
            d.polygon([(w - 10, 2), (w - 4, 8), (w - 10, 8)], fill="white")
            for y in range(10, h - 6, 5):
                d.line([(10, y), (w - 14, y)], fill="white", width=1)
        return ImageTk.PhotoImage(img)


# ──────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    app  = EPhotoClientApp(root)
    root.mainloop()
