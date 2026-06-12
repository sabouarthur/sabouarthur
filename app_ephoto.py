import os
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import base64
import json
import math
import socket
import threading
import textwrap
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

import qrcode
import requests
import tkinter as tk
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps, ImageTk
from tkinter import colorchooser, filedialog, messagebox, ttk

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    from rembg import new_session, remove
except ImportError:
    new_session = None
    remove = None

try:
    from ants_image_enhance import enhance_image_advanced
except ImportError:
    enhance_image_advanced = None

load_dotenv()

API_KEY = os.getenv("EPHOTO_API_KEY", "").strip()
API_BASE = "https://api.ephoto.io/v1"
APP_DIR = Path(__file__).resolve().parent
BG_MODEL_NAME = "birefnet-general-lite"
BG_MODEL_PATH = APP_DIR / "birefnet-general-lite.onnx"
SETTINGS_FILE = APP_DIR / "settings.json"
ANTS_GUIDE_PATH = APP_DIR / "ants_guide.jpg"
PHONE_SHARE_PORT = 8765

PHOTO_FRAME_WIDTH = 480
PHOTO_FRAME_HEIGHT = 620
SIGNATURE_EXPORT_WIDTH = 521
SIGNATURE_EXPORT_HEIGHT = 134
LAYOUT_WIDTH = 1200
LAYOUT_HEIGHT = 820
GUIDE_FACE_HEIGHT_RATIO = 0.75
GUIDE_FACE_ASPECT_RATIO = 0.74
GUIDE_EYE_BAND_TOP_RATIO = 0.385
GUIDE_EYE_BAND_BOTTOM_RATIO = 0.475
GUIDE_FACE_CENTER_Y_OFFSET = 8
AUTO_FACE_TARGET_RATIO = 0.70
AI_HEAD_GUIDE_HEIGHT_RATIO = 0.94
AI_HEAD_GUIDE_WIDTH_RATIO = 0.92
AI_HEAD_TOP_MARGIN_RATIO = 0.28
AI_HEAD_BOTTOM_MARGIN_RATIO = 0.12
AI_HEAD_SIDE_MARGIN_RATIO = 0.18
AUTO_ZOOM_MAX = 2.15
AI_ZOOM_MAX = 2.5
FACE_OUTLINE_POINTS = (
    (0.50, 0.00),
    (0.30, 0.02),
    (0.18, 0.12),
    (0.11, 0.29),
    (0.09, 0.46),
    (0.13, 0.62),
    (0.20, 0.75),
    (0.31, 0.84),
    (0.41, 0.90),
    (0.47, 0.92),
    (0.53, 0.92),
    (0.59, 0.90),
    (0.69, 0.84),
    (0.80, 0.75),
    (0.87, 0.62),
    (0.91, 0.46),
    (0.89, 0.29),
    (0.82, 0.12),
    (0.70, 0.02),
    (0.50, 0.00),
)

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
    "source_webcam":     1,
    "source_file":       1,
    "source_phone":      1,
    "webcam_countdown":  3,
    "sig_x1":  1258, "sig_y1":  274, "sig_x2":  1578, "sig_y2":  387,
    "qr_x1":    997, "qr_y1":   213, "qr_x2":   1233, "qr_y2":   387,
    "code_x1":  976, "code_y1": 507, "code_x2": 1790, "code_y2": 600,
    # Seuils validation ANTS
    "val_smile_thr":   0.020,   # ratio sourire (plus haut = moins sensible)
    "val_mouth_thr":   0.04,    # ouverture max bouche fermée
    "val_ear_thr":     0.14,    # EAR min yeux ouverts
    "val_frontal_thr": 0.11,    # tolérance symétrie visage
    "val_roll_thr":    5.0,     # degrés inclinaison max
    "val_sharp_thr":   55.0,    # variance Laplacien min (netteté)
    # Hotfolder
    "hotfolder_input":  "",
    "hotfolder_output": "",
    "hotfolder_auto":   1,
}


@contextmanager
def suppress_native_stderr():
    stderr_fd = 2
    saved_stderr_fd = None
    devnull_fd = None
    try:
        saved_stderr_fd = os.dup(stderr_fd)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, stderr_fd)
        yield
    finally:
        if saved_stderr_fd is not None:
            os.dup2(saved_stderr_fd, stderr_fd)
            os.close(saved_stderr_fd)
        if devnull_fd is not None:
            os.close(devnull_fd)


class EPhotoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ePhoto ANTS - V1")
        self.root.state("zoomed")

        self.photo_path = None
        self.overlay_path = None
        self.source_img = None
        self.original_img = None
        self.preview_img = None
        self.overlay_img = None
        self.last_request_id = None
        self.last_layout_path = None
        self.capture_date = None
        self.layout_zones = {
            "sig":  (1258, 274, 1578, 387),
            "qr":   (997,  213, 1233, 387),
            "code": (976,  507, 1790, 600),
        }
        self.phone_share_server = None
        self.phone_share_thread = None
        self.bg_session = None
        self.cutout_rgba = None
        self.mask_alpha = None
        self.bg_removed = False
        self._adjust_after_id = None
        self.photo_validated = False
        self.video_devices = []
        self.selected_video_device = tk.IntVar(value=-1)
        self.camera_capture = None
        self.camera_window = None
        self.camera_preview_label = None
        self.camera_countdown_label = None
        self.camera_last_frame = None
        self.camera_preview_image = None
        self.camera_countdown_active = False

        self.kiosk_mode = tk.BooleanVar(value=False)
        self.active_workflow = tk.StringVar(value="standard")
        self.current_step = 0
        self._right_outer = None
        self._right_sep = None
        self._step_contents = []
        self._step_circles = []
        self._step_labels_w = []
        self._nav_prev_btn = None
        self._nav_next_btn = None

        self.zoom = tk.DoubleVar(value=1.0)
        self.offset_x = tk.IntVar(value=0)
        self.offset_y = tk.IntVar(value=0)
        self.rotation = tk.DoubleVar(value=0.0)
        self.bg_aggressiveness = tk.IntVar(value=45)
        self.auto_process_after_select = tk.BooleanVar(value=True)
        self.use_clahe = tk.BooleanVar(value=True)
        self.clahe_intensity = tk.IntVar(value=30)
        self.use_retinex = tk.BooleanVar(value=False)
        self.retinex_intensity = tk.IntVar(value=50)
        self.show_guides = tk.BooleanVar(value=True)
        self.exposure = tk.IntVar(value=0)
        self.brightness = tk.IntVar(value=0)
        self.contrast = tk.IntVar(value=0)
        self.saturation = tk.IntVar(value=0)
        self.sharpness = tk.IntVar(value=0)
        self.shadows = tk.IntVar(value=0)
        self.temperature = tk.IntVar(value=0)

        self._sig_preview_label = None
        self._step3_layout_canvas = None
        self._step3_layout_img_ref = None
        self._step3_photo_canvas = None
        self._step3_photo_img_ref = None
        self._layout_main_canvas = None
        self._layout_main_img_ref = None
        self._photo_hint_label = None
        self._photo_display_scale = 1.0
        self._photo_display_ox = 0
        self._photo_display_oy = 0
        self._rule_icon_refs = []
        self._btn_icon_refs = []
        self._settings_password_hash = None
        self._cfg = dict(CFG_DEFAULTS)
        self.last_x = None
        self.last_y = None
        self.signature_strokes = []
        self.current_signature_stroke = None
        self.drag_origin = None
        self.split_compare = False
        self._split_x_ratio = 0.5
        self._split_dragging = False

        # Hotfolder
        self._hotfolder_stop = threading.Event()
        self._hotfolder_thread = None
        self._hotfolder_current_file = None
        self._hf_active = False
        self._hf_status_var = tk.StringVar(value="Inactif")
        self._hf_toggle_btn = None
        self._hf_dot = None

        self.build_ui()
        self.load_settings()
        self._rebuild_right_panel()
        self._toggle_kiosk()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        template_path = APP_DIR / "ANTS Template Ephoto V3 RVB Cadre.jpg"
        if not template_path.exists():
            messagebox.showwarning(
                "Template manquant",
                f"Fichier template introuvable :\n{template_path}\n\nLa generation du layout sera impossible."
            )
        self.root.after(200, self.preload_background_model)
        self.root.after(900, self.detect_video_devices)
        self.root.after(600, self._show_ants_guide_popup)

    def _on_close(self):
        self._stop_hotfolder()
        self.save_settings()
        self.root.destroy()

    def save_settings(self):
        # Sync UI slider values back into CFG before saving
        self._cfg["clahe_intensity"] = self.clahe_intensity.get() / 100.0
        self._cfg["matte_amount"] = 0.5 + (self.bg_aggressiveness.get() / 100.0) * 2.5
        # UI variables
        data = {
            "active_workflow":           self.active_workflow.get(),
            "kiosk_mode":                self.kiosk_mode.get(),
            "settings_password_hash":    self._settings_password_hash,
            "zoom":                      self.zoom.get(),
            "offset_x":                  self.offset_x.get(),
            "offset_y":                  self.offset_y.get(),
            "rotation":                  self.rotation.get(),
            "use_clahe":                 self.use_clahe.get(),
            "use_retinex":               self.use_retinex.get(),
            "retinex_intensity":         self.retinex_intensity.get(),
            "show_guides":               self.show_guides.get(),
            "auto_process_after_select": self.auto_process_after_select.get(),
            "exposure":                  self.exposure.get(),
            "brightness":                self.brightness.get(),
            "contrast":                  self.contrast.get(),
            "saturation":                self.saturation.get(),
            "sharpness":                 self.sharpness.get(),
            "shadows":                   self.shadows.get(),
            "temperature":               self.temperature.get(),
            "selected_video_device":     self.selected_video_device.get(),
            "layout_zones": {
                k: list(v) for k, v in self.layout_zones.items()
            },
        }
        # All CFG keys — includes clahe_intensity (float 0–1) and matte_amount (float 0–4)
        # which are the canonical persistent values for the bg_aggressiveness and clahe_intensity sliders
        data.update(self._cfg)
        try:
            SETTINGS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            self.log("Reglages sauvegardes.")
        except Exception as exc:
            self.log(f"Erreur sauvegarde reglages : {exc}")

    def load_settings(self):
        if not SETTINGS_FILE.exists():
            return
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            self.active_workflow.set(data.get("active_workflow", "standard"))
            self.kiosk_mode.set(data.get("kiosk_mode", False))
            self._settings_password_hash = data.get("settings_password_hash", None)
            self.zoom.set(data.get("zoom", 1.0))
            self.offset_x.set(data.get("offset_x", 0))
            self.offset_y.set(data.get("offset_y", 0))
            self.rotation.set(data.get("rotation", 0.0))
            self.use_clahe.set(data.get("use_clahe", True))
            self.use_retinex.set(data.get("use_retinex", False))
            self.retinex_intensity.set(data.get("retinex_intensity", 50))
            self.show_guides.set(data.get("show_guides", True))
            self.auto_process_after_select.set(data.get("auto_process_after_select", True))
            self.exposure.set(data.get("exposure", 0))
            self.brightness.set(data.get("brightness", 0))
            self.contrast.set(data.get("contrast", 0))
            self.saturation.set(data.get("saturation", 0))
            self.sharpness.set(data.get("sharpness", 0))
            self.shadows.set(data.get("shadows", 0))
            self.temperature.set(data.get("temperature", 0))
            vid = data.get("selected_video_device", -1)
            if vid != -1:
                self.selected_video_device.set(vid)
            # Layout zones — support both new dict format and old flat format
            zone_defaults = {
                "sig":  (CFG_DEFAULTS["sig_x1"],  CFG_DEFAULTS["sig_y1"],  CFG_DEFAULTS["sig_x2"],  CFG_DEFAULTS["sig_y2"]),
                "qr":   (CFG_DEFAULTS["qr_x1"],   CFG_DEFAULTS["qr_y1"],   CFG_DEFAULTS["qr_x2"],   CFG_DEFAULTS["qr_y2"]),
                "code": (CFG_DEFAULTS["code_x1"], CFG_DEFAULTS["code_y1"], CFG_DEFAULTS["code_x2"], CFG_DEFAULTS["code_y2"]),
            }
            raw_zones = data.get("layout_zones", {})
            for k, default in zone_defaults.items():
                if k in raw_zones:
                    self.layout_zones[k] = tuple(raw_zones[k])
                elif f"{k}_x1" in data:
                    self.layout_zones[k] = (data[f"{k}_x1"], data[f"{k}_y1"], data[f"{k}_x2"], data[f"{k}_y2"])
                else:
                    self.layout_zones[k] = default
            # All CFG_DEFAULTS keys
            merged = dict(CFG_DEFAULTS)
            merged.update({k: data[k] for k in CFG_DEFAULTS if k in data})
            self._cfg = merged
            global API_KEY, API_BASE, BG_MODEL_NAME, BG_MODEL_PATH
            if self._cfg.get("api_key"):
                API_KEY = self._cfg["api_key"]
            API_BASE = self._cfg.get("api_base", API_BASE)
            BG_MODEL_NAME = self._cfg.get("bg_model", "birefnet-general-lite")
            BG_MODEL_PATH = APP_DIR / f"{BG_MODEL_NAME}.onnx"
            # Initialise les sliders UI depuis les valeurs CFG persistantes
            self.clahe_intensity.set(int(round(self._cfg.get("clahe_intensity", 0.30) * 100)))
            matte = self._cfg.get("matte_amount", 1.625)
            self.bg_aggressiveness.set(int(max(0, min(100, round((matte - 0.5) / 2.5 * 100)))))
            self.log("Reglages charges depuis settings.json.")
        except Exception as exc:
            self.log(f"Erreur chargement reglages : {exc}")

    def _save_cfg(self):
        self.save_settings()

    # ═══════════════════════════════════════════════════════════════════════
    #  UI BUILD
    # ═══════════════════════════════════════════════════════════════════════

    def build_ui(self):
        self._C = {
            "bg":          "#f4f6f9",
            "panel":       "#ffffff",
            "border":      "#d5dae3",
            "text":        "#1e2a38",
            "muted":       "#7a8a9a",
            "accent":      "#2563eb",
            "trough":      "#dde3ed",
            "val":         "#2563eb",
            "done":        "#22c55e",
            "todo":        "#cbd5e1",
        }
        self._F      = ("Segoe UI", 9)
        self._F_BOLD = ("Segoe UI", 9, "bold")
        self._F_HEAD = ("Segoe UI", 10, "bold")
        self._F_SM   = ("Segoe UI", 8)
        C = self._C
        F      = self._F
        F_BOLD = self._F_BOLD
        F_HEAD = self._F_HEAD
        F_SM   = self._F_SM

        self.root.configure(bg=C["bg"])
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TScrollbar", troughcolor=C["trough"], background=C["border"], bordercolor=C["panel"])

        self._build_menu()

        self._main = tk.Frame(self.root, bg=C["bg"])
        self._main.pack(fill="both", expand=True, padx=10, pady=8)

        self._build_left_panel()
        self._build_right_panel()

        pass  # left + right built by _build_left_panel / _build_right_panel

    # ═══════════════════════════════════════════════════════════════════════
    #  GUIDE ANTS
    # ═══════════════════════════════════════════════════════════════════════

    def _find_guide_path(self):
        for candidate in [
            APP_DIR / "ants_guide.jpg",
            APP_DIR / "ants_guide.png",
            APP_DIR / "ants_guide.jpeg",
        ]:
            if candidate.exists():
                return candidate
        return None

    def _show_ants_guide_popup(self, on_continue=None):
        guide_path = self._find_guide_path()
        if guide_path is None:
            if on_continue:
                on_continue()
            return

        C, F_BOLD, F_SM = self._C, self._F_BOLD, self._F_SM
        try:
            guide_img = Image.open(guide_path).convert("RGB")
        except Exception:
            if on_continue:
                on_continue()
            return

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        max_w = int(screen_w * 0.88)
        max_h = int(screen_h * 0.88)
        ratio = min(max_w / guide_img.width, max_h / guide_img.height, 1.0)
        display_w = max(1, int(guide_img.width * ratio))
        display_h = max(1, int(guide_img.height * ratio))
        display_img = guide_img.resize((display_w, display_h), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(display_img)

        btn_h = 56
        scroll_area_h = min(display_h, max_h - btn_h)
        needs_scroll = display_h > scroll_area_h
        win_w = display_w + (20 if needs_scroll else 4)
        win_h = scroll_area_h + btn_h + 4

        dlg = tk.Toplevel(self.root)
        dlg.title("Conditions photo ANTS — Photo d'identite officielle")
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.configure(bg=C["panel"])
        dlg.resizable(False, False)
        rx = self.root.winfo_x() + max(0, (self.root.winfo_width()  - win_w) // 2)
        ry = self.root.winfo_y() + max(0, (self.root.winfo_height() - win_h) // 2)
        dlg.geometry(f"{win_w}x{win_h}+{rx}+{ry}")

        if needs_scroll:
            sc = tk.Canvas(dlg, width=display_w, height=scroll_area_h,
                           bg="white", highlightthickness=0)
            vsb = ttk.Scrollbar(dlg, orient="vertical", command=sc.yview)
            sc.configure(yscrollcommand=vsb.set,
                         scrollregion=(0, 0, display_w, display_h))
            vsb.pack(side="right", fill="y")
            sc.pack(side="top", fill="both", expand=True)
            sc.create_image(0, 0, anchor="nw", image=tk_img)
            sc.bind("<MouseWheel>", lambda e: sc.yview_scroll(int(-1 * (e.delta / 120)), "units"))
        else:
            tk.Label(dlg, image=tk_img, bg="white").pack()

        dlg.tk_img = tk_img

        def _close():
            dlg.destroy()
            if on_continue:
                on_continue()

        btn_cfg = {"bg": C["accent"], "fg": "white"} if on_continue else {"bg": C["border"], "fg": C["text"]}
        btn_text = "J'ai compris — Continuer" if on_continue else "Fermer"
        tk.Button(dlg, text=btn_text, command=_close,
                  font=F_BOLD, relief="flat", cursor="hand2",
                  padx=28, pady=7, **btn_cfg).pack(pady=(6, 8))

        dlg.wait_window()

    # ═══════════════════════════════════════════════════════════════════════
    #  MENU
    # ═══════════════════════════════════════════════════════════════════════

    def _build_menu(self):
        menu_bar = tk.Menu(self.root)
        menu_bar.add_command(label="Parametres...", command=self._ask_pin)
        self.root.config(menu=menu_bar)

    # ═══════════════════════════════════════════════════════════════════════
    #  PANNEAU GAUCHE (toujours visible)
    # ═══════════════════════════════════════════════════════════════════════

    def _make_btn_icon(self, key, size=(52, 44)):
        w, h = size
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        cx, cy = w // 2, h // 2

        if key == "photo":
            # Corps appareil photo
            draw.rectangle([4, 10, w-5, h-5], fill=(255,255,255,230))
            # Bosse viseur
            draw.rectangle([cx-8, 4, cx+8, 12], fill=(255,255,255,230))
            # Cercle objectif externe
            draw.ellipse([cx-12, cy-8, cx+12, cy+8+4], fill=(100,140,220,255))
            # Cercle objectif interne
            draw.ellipse([cx-7, cy-4, cx+7, cy+4+4], fill=(30,60,160,255))
            # Reflet
            draw.ellipse([cx-4, cy-2, cx-1, cy+1], fill=(200,220,255,180))

        elif key == "camera":
            # Corps caméra/webcam – cercle principal
            draw.ellipse([cx-15, cy-14, cx+15, cy+14], fill=(255,255,255,230))
            # Pied
            draw.rectangle([cx-3, cy+13, cx+3, h-3], fill=(255,255,255,200))
            draw.rectangle([cx-8, h-5, cx+8, h-2], fill=(255,255,255,200))
            # Lentille
            draw.ellipse([cx-8, cy-8, cx+8, cy+8], fill=(80,120,200,255))
            draw.ellipse([cx-4, cy-4, cx+4, cy+4], fill=(20,50,140,255))
            # Reflet
            draw.ellipse([cx-2, cy-3, cx+1, cy], fill=(200,220,255,160))

        elif key == "phone":
            # Corps smartphone
            draw.rectangle([cx-12, 3, cx+12, h-4], fill=(255,255,255,230))
            # Écran (intérieur sombre)
            draw.rectangle([cx-9, 8, cx+9, h-10], fill=(80,120,200,200))
            # Bouton home
            draw.ellipse([cx-3, h-8, cx+3, h-3], fill=(255,255,255,220))
            # Caméra frontale
            draw.ellipse([cx-2, 5, cx+2, 7], fill=(80,120,200,200))

        return ImageTk.PhotoImage(img)

    def _build_left_panel(self):
        C, F_BOLD, F_SM = self._C, self._F_BOLD, self._F_SM

        left = tk.Frame(self._main, bg=C["bg"])
        left.pack(side="left", fill="both", expand=True)

        self._src_frame = tk.Frame(left, bg=C["bg"])
        src = self._src_frame
        src.pack(fill="x", pady=(0, 6))
        src.columnconfigure(0, weight=1)
        src.columnconfigure(1, weight=1)
        src.columnconfigure(2, weight=1)

        self._btn_icon_refs = []

        def _make_src_btn(parent, key, label, cmd, is_primary=False, state="normal"):
            icon = self._make_btn_icon(key)
            self._btn_icon_refs.append(icon)
            bg   = C["accent"] if is_primary else C["border"]
            abg  = "#1d4ed8"   if is_primary else C["trough"]
            fg   = "white"     if is_primary else C["text"]
            b = tk.Button(parent, image=icon, text=label, compound="top",
                          command=cmd, bg=bg, fg=fg, font=F_SM,
                          relief="flat", activebackground=abg, activeforeground=fg,
                          disabledforeground="#a0aab8",
                          cursor="hand2", padx=4, pady=6, state=state)
            return b

        self.choose_photo_button = _make_src_btn(src, "photo",  "Photo",     self.choose_photo,        is_primary=True)
        self.camera_button       = _make_src_btn(src, "camera", "Camera",    self.open_camera_preview, state="disabled")
        self.phone_capture_button = _make_src_btn(src, "phone", "Telephone", self.show_phone_capture)

        self.choose_photo_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.camera_button.grid(      row=0, column=1, sticky="ew", padx=3)
        self.phone_capture_button.grid(row=0, column=2, sticky="ew", padx=(3, 0))

        self.photo_canvas = tk.Canvas(
            left, bg="#c8d0db", highlightthickness=1, highlightbackground=C["border"]
        )
        self.photo_canvas.pack(fill="both", expand=True, pady=4)
        self.photo_canvas.bind("<ButtonPress-1>", self.start_photo_drag)
        self.photo_canvas.bind("<B1-Motion>", self.drag_photo)
        self.photo_canvas.bind("<ButtonRelease-1>", self.stop_photo_drag)
        self.photo_canvas.bind("<MouseWheel>", self.handle_mousewheel)
        self.photo_canvas.bind("<Configure>", lambda e: self.render_photo())

        self._photo_hint_label = tk.Label(
            left, text="Glisser pour repositionner  •  molette pour zoomer",
            font=F_SM, bg=C["bg"], fg=C["muted"]
        )
        self._photo_hint_label.pack()

        # Canvas layout plein centre (visible uniquement en étape 3)
        self._layout_main_canvas = tk.Canvas(
            left, bg="#1a1a2e", highlightthickness=0
        )
        self._layout_main_canvas.bind(
            "<Configure>", lambda e: self.root.after(60, self._refresh_layout_main)
        )

    # ═══════════════════════════════════════════════════════════════════════
    #  ROUTEUR PANNEAU DROIT
    # ═══════════════════════════════════════════════════════════════════════

    def _rebuild_right_panel(self):
        self._build_right_panel()

    def _build_right_panel(self):
        if self._right_outer is not None:
            self._right_outer.destroy()
        if self._right_sep is not None:
            self._right_sep.destroy()
        C = self._C
        # Ligne séparatrice verticale
        self._right_sep = tk.Frame(self._main, bg=C["border"], width=2)
        self._right_sep.pack(side="right", fill="y")

        self._right_outer = tk.Frame(self._main, bg=C["panel"])
        self._right_outer.pack(side="right", fill="both", ipadx=2)

        if self.active_workflow.get() == "test":
            self._build_test_panel()
        else:
            self._build_standard_panel()

    # ═══════════════════════════════════════════════════════════════════════
    #  HELPERS UI (shared)
    # ═══════════════════════════════════════════════════════════════════════

    def _make_scrollable(self, parent, width=390):
        C = self._C
        sc = tk.Canvas(parent, bg=C["panel"], highlightthickness=1,
                       highlightbackground=C["border"], width=width)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=sc.yview)
        sc.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        sc.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(sc, bg=C["panel"])
        wid = sc.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: (
            sc.configure(scrollregion=sc.bbox("all")),
            sc.itemconfig(wid, width=sc.winfo_width())
        ))
        sc.bind("<Configure>", lambda e: sc.itemconfig(wid, width=e.width))
        sc.bind("<MouseWheel>", lambda e: sc.yview_scroll(int(-1*(e.delta/120)), "units"))
        inner.bind("<MouseWheel>", lambda e: sc.yview_scroll(int(-1*(e.delta/120)), "units"))
        return inner

    def _ui_section(self, parent, text, pady_top=10):
        C, F_HEAD = self._C, self._F_HEAD
        tk.Frame(parent, bg=C["border"], height=1).pack(fill="x", pady=(pady_top, 0), padx=10)
        tk.Label(parent, text=text, font=F_HEAD,
                 bg=C["panel"], fg=C["accent"], anchor="w").pack(fill="x", pady=(4, 2), padx=10)

    def _show_wait_popup(self, message="Calcul en cours…"):
        C = self._C
        pop = tk.Toplevel(self.root)
        pop.overrideredirect(True)
        pop.configure(bg=C["panel"])
        pop.attributes("-topmost", True)

        tk.Frame(pop, bg=C["accent"], height=4).pack(fill="x")
        tk.Label(pop, text="⏳", bg=C["panel"],
                 font=("Segoe UI", 28)).pack(padx=32, pady=(14, 4))
        tk.Label(pop, text=message, bg=C["panel"], fg=C["text"],
                 font=("Segoe UI", 11, "bold")).pack(padx=32, pady=(0, 16))

        pop.update_idletasks()          # redessine seulement, sans traiter les clics
        w, h = pop.winfo_width(), pop.winfo_height()
        rx = self.root.winfo_rootx() + (self.root.winfo_width()  - w) // 2
        ry = self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2
        pop.geometry(f"+{rx}+{ry}")
        pop.update_idletasks()
        return pop

    def _slider_calc_and_close(self, cmd, popup):
        self._slider_busy = False       # libère le verrou avant le calcul
        try:
            cmd(None)
        except Exception as exc:
            self.log(f"Erreur calcul slider : {exc}")
        finally:
            try:
                popup.destroy()
            except Exception:
                pass

    def _ui_slider(self, parent, label, var, from_, to_, res, cmd, state="normal", pady=4):
        C, F = self._C, self._F
        f = tk.Frame(parent, bg=C["panel"])
        f.pack(fill="x", padx=10, pady=pady)
        tk.Label(f, text=label, width=15, anchor="w",
                 bg=C["panel"], fg=C["text"], font=F).grid(row=0, column=0, sticky="w")
        val_var = tk.StringVar()
        def _fmt(*_):
            v = var.get()
            if isinstance(v, float):
                val_var.set(f"{v:+.2f}" if from_ < 0 else f"{v:.2f}")
            else:
                val_var.set(f"{v:+d}" if from_ < 0 else str(v))
        var.trace_add("write", _fmt)
        _fmt()
        tk.Label(f, textvariable=val_var, width=6, anchor="e",
                 bg=C["panel"], fg=C["val"],
                 font=("Segoe UI", 10, "bold")).grid(row=0, column=1, padx=(0, 6))
        s = tk.Scale(f, variable=var, from_=from_, to=to_, resolution=res,
                     orient="horizontal", bg=C["panel"], fg=C["text"],
                     highlightthickness=0, troughcolor=C["trough"],
                     sliderrelief="flat", activebackground=C["accent"],
                     showvalue=False, sliderlength=40, width=22,
                     length=185, state=state)
        s.grid(row=0, column=2, sticky="ew", ipady=4)
        f.columnconfigure(2, weight=1)

        def _on_release(_event):
            if state == "disabled":
                return
            if getattr(self, "_slider_busy", False):
                return
            self._slider_busy = True
            popup = self._show_wait_popup()
            self.root.after(30, lambda: self._slider_calc_and_close(cmd, popup))

        s.bind("<ButtonRelease-1>", _on_release)
        return s

    def _ui_btn(self, parent, text, cmd, color, state="normal"):
        C, F_BOLD = self._C, self._F_BOLD
        b = tk.Button(parent, text=text, command=cmd,
                      bg=color, fg="white", font=F_BOLD, relief="flat",
                      activebackground=color, activeforeground="white",
                      disabledforeground="#d0d0d0",
                      cursor="hand2", pady=5, state=state)
        b.pack(fill="x", padx=10, pady=3)
        return b

    def _ui_save_load_row(self, parent):
        C, F_SM = self._C, self._F_SM
        f = tk.Frame(parent, bg=C["panel"])
        f.pack(fill="x", padx=10, pady=(6, 0))
        for text, cmd, side_pad in [
            ("Sauvegarder", self.save_settings, (0, 3)),
            ("Charger",     self.load_settings,  (3, 0)),
        ]:
            tk.Button(f, text=text, command=cmd, bg=C["border"], fg=C["text"],
                      font=F_SM, relief="flat", activebackground=C["trough"],
                      cursor="hand2", pady=4).pack(
                side="left", fill="x", expand=True, padx=side_pad)

    def _ui_signature_section(self, parent):
        C, F_HEAD, F_SM, F_BOLD = self._C, self._F_HEAD, self._F_SM, self._F_BOLD
        self.signature_section = tk.Frame(parent, bg=C["panel"])
        tk.Frame(self.signature_section, bg=C["border"], height=1).pack(fill="x", pady=(8, 0), padx=10)
        tk.Label(self.signature_section, text="Signature", font=F_HEAD,
                 bg=C["panel"], fg=C["accent"], anchor="w").pack(fill="x", padx=10, pady=(4, 4))

        # Canvas caché (stocke dimensions pour get_signature_image)
        self.sig_canvas = tk.Canvas(self.signature_section, width=720, height=240, bg="white")

        # Aperçu de la signature
        self._sig_preview_label = tk.Label(
            self.signature_section, text="Aucune signature",
            bg=C["trough"], fg=C["muted"], font=F_SM,
            width=42, height=4, relief="flat", anchor="center"
        )
        self._sig_preview_label.pack(padx=10, pady=(0, 6))

        btn_f = tk.Frame(self.signature_section, bg=C["panel"])
        btn_f.pack(fill="x", padx=10, pady=(0, 6))
        tk.Button(btn_f, text="Signer", command=self.open_signature_popup,
                  bg=C["accent"], fg="white", font=F_BOLD, relief="flat",
                  activebackground="#1d4ed8", cursor="hand2", pady=6
                  ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        tk.Button(btn_f, text="Effacer", command=self.clear_signature,
                  bg=C["border"], fg=C["text"], font=F_SM, relief="flat",
                  activebackground=C["trough"], cursor="hand2", pady=6
                  ).pack(side="left")

    def _ui_log(self, parent):
        C, F_SM = self._C, self._F_SM
        tk.Frame(parent, bg=C["border"], height=1).pack(fill="x", pady=(8, 0), padx=10)
        self.status = tk.Text(
            parent, width=44, height=7, font=F_SM, bg="#f8fafc", fg=C["text"],
            relief="flat", padx=6, pady=4,
            highlightthickness=1, highlightbackground=C["border"]
        )
        self.status.pack(fill="x", padx=10, pady=(4, 8))

    # ═══════════════════════════════════════════════════════════════════════
    #  WORKFLOW TEST (tout en un – scrollable)
    # ═══════════════════════════════════════════════════════════════════════

    def _build_test_panel(self):
        right = self._make_scrollable(self._right_outer, width=400)

        self._ui_section(right, "Cadrage", pady_top=8)
        self._ui_slider(right, "Zoom",       self.zoom,     0.5,  2.5, 0.05, lambda e: self.render_photo())
        self._ui_slider(right, "Horizontal", self.offset_x, -300, 300, 1,    lambda e: self.render_photo())
        self._ui_slider(right, "Vertical",   self.offset_y, -300, 300, 1,    lambda e: self.render_photo())
        self._ui_slider(right, "Rotation",   self.rotation, -15,  15,  0.1,  lambda e: self.render_photo())
        C, F = self._C, self._F
        tk.Checkbutton(right, text="Afficher les reperes visage",
                       variable=self.show_guides, command=self.render_photo,
                       bg=C["panel"], fg=C["text"], font=F, selectcolor=C["panel"],
                       activebackground=C["panel"], cursor="hand2").pack(anchor="w", padx=10, pady=(4, 0))

        self._ui_section(right, "Traitement IA")
        self.bg_button = self._ui_btn(right, "Supprimer le fond", self.remove_background_gray, "#e55039", state="disabled")
        self.bg_aggressiveness_scale = self._ui_slider(
            right, "Agressivite", self.bg_aggressiveness, 0, 100, 1,
            self._schedule_photo_adjust, state="disabled")
        self.auto_button = self._ui_btn(right, "Cadrage IA visage", self.auto_align_photo, "#27ae60", state="disabled")

        self._ui_section(right, "Retouches photo")
        rf = tk.Frame(right, bg=C["panel"])
        rf.pack(fill="x", padx=10, pady=(2, 4))
        tk.Button(rf, text="Reinitialiser", command=self.reset_adjustments,
                  bg=C["border"], fg=C["text"], font=self._F_SM, relief="flat",
                  activebackground=C["trough"], cursor="hand2", padx=8).pack(side="right")
        self.clahe_intensity_scale = self._ui_slider(right, "CLAHE",       self.clahe_intensity, 0,    100, 1, self._schedule_photo_adjust)
        self._ui_slider(right, "Exposition",   self.exposure,     -100, 100, 1, self._schedule_photo_adjust)
        self._ui_slider(right, "Luminosite",   self.brightness,   -100, 100, 1, self._schedule_photo_adjust)
        self._ui_slider(right, "Contraste",    self.contrast,     -100, 100, 1, self._schedule_photo_adjust)
        self._ui_slider(right, "Saturation",   self.saturation,   -100, 100, 1, self._schedule_photo_adjust)
        self._ui_slider(right, "Nettete",      self.sharpness,    0,    100, 1, self._schedule_photo_adjust)
        self._ui_slider(right, "Ombres",       self.shadows,      -100, 100, 1, self._schedule_photo_adjust)
        self._ui_slider(right, "Temperature",  self.temperature,  -50,  50,  1, self._schedule_photo_adjust)

        self._ui_section(right, "Actions")
        self.validate_photo_button = self._ui_btn(right, "Valider la photo", self.validate_photo, "#475569", state="disabled")
        self._ui_signature_section(right)
        self.send_button    = self._ui_btn(right, "Envoyer vers ePhoto / layout", self.send_to_ephoto,      "#16a34a", state="disabled")
        self.layout_button  = self._ui_btn(right, "Revoir le layout",             self.generate_layout,     "#1d4ed8", state="disabled")
        self.phone_button   = self._ui_btn(right, "Envoyer au telephone",         self.show_phone_transfer, "#7c3aed", state="disabled")

        self._ui_log(right)
        self.log("Workflow Test : tous les controles en un seul panneau.")

    # ═══════════════════════════════════════════════════════════════════════
    #  WORKFLOW STANDARD (4 étapes)
    # ═══════════════════════════════════════════════════════════════════════

    _STEP_NAMES = ["Prise de vue", "Traitement & Retouche", "Validation ANTS"]

    def _build_standard_panel(self):
        C, F, F_BOLD, F_HEAD, F_SM = self._C, self._F, self._F_BOLD, self._F_HEAD, self._F_SM
        outer = self._right_outer
        outer.configure(bg=C["panel"])

        # ── Indicateur d'étapes ───────────────────────────────────────────────
        ind = tk.Frame(outer, bg=C["panel"], pady=8)
        ind.pack(fill="x", padx=10)
        self._step_circles = []
        self._step_labels_w = []
        for i, name in enumerate(self._STEP_NAMES):
            col = tk.Frame(ind, bg=C["panel"])
            col.pack(side="left", expand=True)
            circ = tk.Label(col, text=str(i + 1), width=3,
                            bg=C["todo"], fg="white", font=F_BOLD,
                            relief="flat", cursor="hand2")
            circ.pack()
            circ.bind("<Button-1>", lambda e, n=i: self._go_step(n))
            lbl = tk.Label(col, text=name, font=F_SM, bg=C["panel"], fg=C["muted"], wraplength=80)
            lbl.pack()
            self._step_circles.append(circ)
            self._step_labels_w.append(lbl)
            if i < len(self._STEP_NAMES) - 1:
                tk.Frame(ind, bg=C["border"], height=2, width=18).pack(side="left", pady=8)

        tk.Frame(outer, bg=C["border"], height=1).pack(fill="x", padx=0)

        # ── Zone de contenu des étapes (scrollable) ───────────────────────────
        content_outer = tk.Frame(outer, bg=C["panel"])
        content_outer.pack(fill="both", expand=True)
        content_scroll = tk.Canvas(content_outer, bg=C["panel"], highlightthickness=0)
        vsb = ttk.Scrollbar(content_outer, orient="vertical", command=content_scroll.yview)
        content_scroll.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        content_scroll.pack(side="left", fill="both", expand=True)
        content_inner = tk.Frame(content_scroll, bg=C["panel"])
        _cw = content_scroll.create_window((0, 0), window=content_inner, anchor="nw")
        content_inner.bind("<Configure>", lambda e: (
            content_scroll.configure(scrollregion=content_scroll.bbox("all")),
            content_scroll.itemconfig(_cw, width=content_scroll.winfo_width())
        ))
        content_scroll.bind("<Configure>", lambda e: content_scroll.itemconfig(_cw, width=e.width))
        content_scroll.bind("<MouseWheel>", lambda e: content_scroll.yview_scroll(int(-1*(e.delta/120)), "units"))
        content_inner.bind("<MouseWheel>", lambda e: content_scroll.yview_scroll(int(-1*(e.delta/120)), "units"))

        # ── Création des frames d'étapes ──────────────────────────────────────
        self._step_contents = []
        for _ in self._STEP_NAMES:
            sf = tk.Frame(content_inner, bg=C["panel"])
            self._step_contents.append(sf)

        self._build_step0(self._step_contents[0])
        self._build_step1(self._step_contents[1])
        self._build_step2(self._step_contents[1])
        self._build_step3(self._step_contents[2])

        # ── Barre de navigation ───────────────────────────────────────────────
        tk.Frame(outer, bg=C["border"], height=1).pack(fill="x")
        nav = tk.Frame(outer, bg=C["panel"], pady=6)
        nav.pack(fill="x", padx=10)
        self._nav_prev_btn = tk.Button(
            nav, text="← Retour", command=lambda: self._go_step(self.current_step - 1),
            bg=C["border"], fg=C["text"], font=F_BOLD, relief="flat",
            activebackground=C["trough"], cursor="hand2", padx=14, pady=5
        )
        self._nav_prev_btn.pack(side="left")
        self._nav_next_btn = tk.Button(
            nav, text="Suivant →", command=lambda: self._go_step(self.current_step + 1),
            bg=C["accent"], fg="white", font=F_BOLD, relief="flat",
            activebackground="#1d4ed8", activeforeground="white",
            cursor="hand2", padx=14, pady=5
        )
        self._nav_next_btn.pack(side="right")

        # ── Hotfolder bar ─────────────────────────────────────────────────────
        self._build_hotfolder_bar(outer)

        # ── Log ───────────────────────────────────────────────────────────────
        self._ui_log(outer)

        self._go_step(0)
        self.log("Workflow Standard : suivez les etapes.")

    def _make_rule_icon(self, key, size=44):
        img = Image.new("RGB", (size, size), "white")
        draw = ImageDraw.Draw(img)
        s = size
        draw.rectangle([0, 0, s - 1, s - 1], outline="#22c55e", width=2)
        cx, cy = s // 2, s // 2

        if key == "fond":
            draw.rectangle([3, 3, s - 4, s - 4], fill="#f1f5f9")
            draw.ellipse([cx - 7, cy - 10, cx + 7, cy + 3], fill="#94a3b8", outline="#64748b", width=1)
            draw.arc([cx - 11, cy + 1, cx + 11, cy + 17], 185, 355, fill="#64748b", width=2)

        elif key == "face":
            draw.ellipse([cx - 12, cy - 13, cx + 12, cy + 9], fill="#fef3c7", outline="#92400e", width=1)
            draw.ellipse([cx - 7, cy - 4, cx - 2, cy + 1], fill="#1e2a38")
            draw.ellipse([cx + 2, cy - 4, cx + 7, cy + 1], fill="#1e2a38")
            draw.line([cx - 4, cy + 5, cx + 4, cy + 5], fill="#92400e", width=2)
            for dx, dy in [(cx, 2), (cx, s - 3), (2, cy - 2), (s - 3, cy - 2)]:
                draw.ellipse([dx - 2, dy - 2, dx + 2, dy + 2], fill="#22c55e")

        elif key == "neutre":
            draw.ellipse([cx - 12, cy - 13, cx + 12, cy + 9], fill="#fef3c7", outline="#92400e", width=1)
            draw.ellipse([cx - 7, cy - 4, cx - 2, cy + 1], fill="#1e2a38")
            draw.ellipse([cx + 2, cy - 4, cx + 7, cy + 1], fill="#1e2a38")
            draw.line([cx - 6, cy + 5, cx + 6, cy + 5], fill="#374151", width=3)

        elif key == "lunettes":
            draw.ellipse([cx - 12, cy - 13, cx + 12, cy + 9], fill="#fef3c7", outline="#92400e", width=1)
            draw.ellipse([cx - 7, cy - 4, cx - 2, cy + 1], fill="#1e2a38")
            draw.ellipse([cx + 2, cy - 4, cx + 7, cy + 1], fill="#1e2a38")
            draw.arc([cx - 12, cy - 7, cx - 1, cy + 3], 0, 360, fill="#ef4444", width=2)
            draw.arc([cx + 1, cy - 7, cx + 12, cy + 3], 0, 360, fill="#ef4444", width=2)
            draw.line([cx - 1, cy - 2, cx + 1, cy - 2], fill="#ef4444", width=1)
            draw.line([cx - 10, cy - 8, cx + 10, cy + 4], fill="#ef4444", width=2)

        elif key == "nue":
            draw.ellipse([cx - 12, cy - 10, cx + 12, cy + 12], fill="#fef3c7", outline="#92400e", width=1)
            draw.ellipse([cx - 5, cy - 2, cx - 1, cy + 3], fill="#1e2a38")
            draw.ellipse([cx + 1, cy - 2, cx + 5, cy + 3], fill="#1e2a38")
            draw.polygon([(cx - 14, cy - 9), (cx, cy - 22), (cx + 14, cy - 9)], fill="#ef4444")
            draw.line([cx - 14, cy - 8, cx + 14, cy - 8], fill="white", width=3)

        elif key == "yeux":
            for ox in [-11, 7]:
                draw.ellipse([cx + ox, cy - 9, cx + ox + 14, cy + 7], fill="white", outline="#1e2a38", width=2)
                draw.ellipse([cx + ox + 3, cy - 4, cx + ox + 10, cy + 3], fill="#1e2a38")
                draw.ellipse([cx + ox + 4, cy - 4, cx + ox + 7, cy - 1], fill="white")

        elif key == "lumiere":
            sun_y = cy - 8
            for angle_deg in range(0, 360, 45):
                rad = math.radians(angle_deg)
                draw.line([
                    cx + int(8 * math.sin(rad)), sun_y - int(8 * math.cos(rad)),
                    cx + int(12 * math.sin(rad)), sun_y - int(12 * math.cos(rad)),
                ], fill="#f59e0b", width=2)
            draw.ellipse([cx - 5, sun_y - 5, cx + 5, sun_y + 5], fill="#fbbf24")
            draw.ellipse([cx - 8, cy + 1, cx + 8, cy + 17], fill="#fef3c7", outline="#92400e", width=1)

        elif key == "nette":
            draw.rectangle([5, 14, s - 6, s - 8], fill="#e2e8f0", outline="#1e2a38", width=2)
            draw.rectangle([cx - 5, 10, cx + 5, 15], fill="#e2e8f0", outline="#1e2a38", width=1)
            draw.ellipse([cx - 9, cy - 1, cx + 9, cy + 16], fill="white", outline="#1e2a38", width=2)
            draw.ellipse([cx - 5, cy + 2, cx + 5, cy + 12], fill="#3b82f6")
            draw.ellipse([cx - 2, cy + 3, cx + 1, cy + 6], fill="white")

        return img

    def _build_step0(self, parent):
        C, F, F_HEAD, F_SM, F_BOLD = self._C, self._F, self._F_HEAD, self._F_SM, self._F_BOLD

        tk.Label(parent, text="1 — Prise de vue",
                 font=F_HEAD, bg=C["panel"], fg=C["accent"], anchor="w").pack(fill="x", padx=14, pady=(14, 2))
        tk.Label(parent,
                 text="Utilisez les boutons Photo / Camera / Telephone en haut a gauche pour importer la photo.",
                 font=F_SM, bg=C["panel"], fg=C["muted"], justify="left", anchor="w",
                 wraplength=350).pack(fill="x", padx=14, pady=(0, 6))

        self._rule_icon_refs = []

        # ── Image guide ANTS (si dispo) ───────────────────────────────────────
        guide_path = self._find_guide_path()
        if guide_path is not None:
            try:
                guide_img = Image.open(guide_path).convert("RGB")
                thumb_w = 354
                thumb_h = max(1, int(guide_img.height * thumb_w / guide_img.width))
                thumb = guide_img.resize((thumb_w, thumb_h), Image.LANCZOS)
                tk_thumb = ImageTk.PhotoImage(thumb)
                self._rule_icon_refs.append(tk_thumb)

                img_frame = tk.Frame(parent, bg=C["panel"],
                                     highlightthickness=1, highlightbackground=C["border"])
                img_frame.pack(fill="x", padx=14, pady=(0, 6))
                tk.Label(img_frame, image=tk_thumb, bg="white", cursor="hand2").pack()
                tk.Button(
                    img_frame, text="Voir en plein ecran",
                    command=self._show_ants_guide_popup,
                    bg=C["accent"], fg="white", font=F_BOLD, relief="flat",
                    activebackground="#1d4ed8", cursor="hand2", pady=6
                ).pack(fill="x")
                return  # image guide replaces icon grid
            except Exception:
                pass

        # ── Fallback : grille d'icones ────────────────────────────────────────
        guide = tk.LabelFrame(
            parent, text="Conditions photo ANTS / biometrique",
            font=F_BOLD, bg=C["panel"], fg=C["accent"],
            padx=8, pady=6, relief="groove", bd=1
        )
        guide.pack(fill="x", padx=14, pady=(0, 10))

        rules = [
            ("fond",     "Fond clair uni",     "Blanc ou gris tres clair, sans motif"),
            ("face",     "Visage de face",      "Regard droit vers l objectif"),
            ("neutre",   "Expression neutre",   "Bouche fermee, pas de sourire"),
            ("lunettes", "Sans lunettes",        "Retirer lunettes de vue et soleil"),
            ("nue",      "Tete nue",             "Pas de chapeau (sauf raison religieuse)"),
            ("yeux",     "Yeux bien visibles",   "Ouverts, sans reflet ni occlusion"),
            ("lumiere",  "Bonne lumiere",        "Pas d ombre sur le visage ni fond"),
            ("nette",    "Photo nette",          "Mise au point correcte, pas floue"),
        ]
        for key, title, detail in rules:
            row = tk.Frame(guide, bg=C["panel"])
            row.pack(fill="x", pady=2)
            pil_icon = self._make_rule_icon(key, size=44)
            tk_icon = ImageTk.PhotoImage(pil_icon)
            self._rule_icon_refs.append(tk_icon)
            tk.Label(row, image=tk_icon, bg=C["panel"]).pack(side="left", padx=(0, 8))
            text_col = tk.Frame(row, bg=C["panel"])
            text_col.pack(side="left", fill="x", expand=True)
            tk.Label(text_col, text=title, anchor="w",
                     font=F_BOLD, bg=C["panel"], fg=C["text"]).pack(anchor="w")
            tk.Label(text_col, text=detail, anchor="w",
                     font=F_SM, bg=C["panel"], fg=C["muted"], wraplength=270).pack(anchor="w")

    def _build_step1(self, parent):
        C = self._C
        self._ui_section(parent, "Traitement IA", pady_top=6)
        self.bg_button = self._ui_btn(parent, "Supprimer le fond", self.remove_background_gray, "#e55039", state="disabled")
        self.bg_aggressiveness_scale = self._ui_slider(
            parent, "Agressivite", self.bg_aggressiveness, 0, 100, 1,
            self._schedule_photo_adjust, state="disabled")

        # Sélecteur couleur de fond
        cf = tk.Frame(parent, bg=C["panel"])
        cf.pack(fill="x", padx=10, pady=(2, 4))
        tk.Label(cf, text="Couleur fond", width=15, anchor="w",
                 bg=C["panel"], fg=C["text"], font=self._F).grid(row=0, column=0, sticky="w")
        self._bg_color_btn = tk.Button(
            cf, text="", relief="solid", bd=1, cursor="hand2",
            width=6, pady=10, command=self._pick_bg_color
        )
        self._bg_color_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        cf.columnconfigure(1, weight=1)
        self._refresh_bg_color_btn()

        self.auto_button = self._ui_btn(parent, "Cadrage IA visage", self.auto_align_photo, "#27ae60", state="disabled")

        # ── Retinex (auto-exposition IA) ──────────────────────────────────
        self._ui_section(parent, "Auto-exposition IA", pady_top=6)
        rx_row = tk.Frame(parent, bg=self._C["panel"])
        rx_row.pack(fill="x", padx=10, pady=(2, 2))
        tk.Checkbutton(rx_row, text="Activer Retinex (MSRCP)",
                       variable=self.use_retinex,
                       command=self._schedule_photo_adjust,
                       bg=self._C["panel"], fg=self._C["text"], font=self._F,
                       selectcolor=self._C["panel"],
                       activebackground=self._C["panel"], cursor="hand2"
                       ).pack(anchor="w")
        self._ui_slider(parent, "Intensite", self.retinex_intensity, 0, 100, 1,
                        self._schedule_photo_adjust)

        # ── CLAHE ─────────────────────────────────────────────────────────
        self._ui_section(parent, "CLAHE (contraste local)", pady_top=4)
        self.clahe_intensity_scale = self._ui_slider(
            parent, "Intensite", self.clahe_intensity, 0, 100, 1,
            self._schedule_photo_adjust)

    def _build_step2(self, parent):
        C, F = self._C, self._F
        self._ui_section(parent, "Cadrage", pady_top=4)
        self._ui_slider(parent, "Zoom",       self.zoom,     0.5,  2.5, 0.05, lambda e: self.render_photo(), pady=2)
        self._ui_slider(parent, "Horizontal", self.offset_x, -300, 300, 1,    lambda e: self.render_photo(), pady=2)
        self._ui_slider(parent, "Vertical",   self.offset_y, -300, 300, 1,    lambda e: self.render_photo(), pady=2)
        self._ui_slider(parent, "Rotation",   self.rotation, -15,  15,  0.1,  lambda e: self.render_photo(), pady=2)
        tk.Checkbutton(parent, text="Afficher les reperes visage",
                       variable=self.show_guides, command=self.render_photo,
                       bg=C["panel"], fg=C["text"], font=F, selectcolor=C["panel"],
                       activebackground=C["panel"], cursor="hand2").pack(anchor="w", padx=10, pady=(2, 0))

        self._ui_section(parent, "Retouches photo", pady_top=6)
        rf = tk.Frame(parent, bg=C["panel"])
        rf.pack(fill="x", padx=10, pady=(1, 2))
        tk.Button(rf, text="Reinitialiser", command=self.reset_adjustments,
                  bg=C["border"], fg=C["text"], font=self._F_SM, relief="flat",
                  activebackground=C["trough"], cursor="hand2", padx=8).pack(side="right")
        self._split_btn = tk.Button(rf, text="◧  Avant / Après",
                                    command=self._toggle_split_compare,
                                    bg=C["border"], fg=C["text"], font=self._F_SM,
                                    relief="flat", activebackground=C["trough"],
                                    cursor="hand2", padx=8)
        self._split_btn.pack(side="left")
        self._ui_slider(parent, "Exposition",  self.exposure,     -100, 100, 1, self._schedule_photo_adjust, pady=2)
        self._ui_slider(parent, "Luminosite",  self.brightness,   -100, 100, 1, self._schedule_photo_adjust, pady=2)
        self._ui_slider(parent, "Contraste",   self.contrast,     -100, 100, 1, self._schedule_photo_adjust, pady=2)
        self._ui_slider(parent, "Saturation",  self.saturation,   -100, 100, 1, self._schedule_photo_adjust, pady=2)
        self._ui_slider(parent, "Nettete",     self.sharpness,    0,    100, 1, self._schedule_photo_adjust, pady=2)
        self._ui_slider(parent, "Ombres",      self.shadows,      -100, 100, 1, self._schedule_photo_adjust, pady=2)
        self._ui_slider(parent, "Temperature", self.temperature,  -50,  50,  1, self._schedule_photo_adjust, pady=2)

    def _build_step3(self, parent):
        C = self._C

        # ── Photo unique (en gros plan) ───────────────────────────────────────
        self._ui_section(parent, "Photo traitée", pady_top=10)
        self._step3_photo_canvas = tk.Canvas(
            parent, height=480,
            bg="#c8d0db", highlightthickness=1, highlightbackground=C["border"]
        )
        self._step3_photo_canvas.pack(fill="x", padx=14, pady=(0, 4))
        self._step3_photo_canvas.bind(
            "<Configure>", lambda e: self.root.after(80, self._refresh_step3_photo)
        )


        self._ui_section(parent, "Validation ANTS", pady_top=4)
        self.validate_photo_button = self._ui_btn(parent, "Valider la photo", self.validate_photo, "#475569", state="disabled")
        self._ui_signature_section(parent)
        self.send_button   = self._ui_btn(parent, "Envoyer vers ePhoto / layout", self.send_to_ephoto,      "#16a34a", state="disabled")
        self.layout_button = self._ui_btn(parent, "Revoir le layout",             self.generate_layout,     "#1d4ed8", state="disabled")
        self.phone_button  = self._ui_btn(parent, "Envoyer au telephone",         self.show_phone_transfer, "#7c3aed", state="disabled")

        self._refresh_step3_photo()
        self._refresh_step3_layout()

    # ═══════════════════════════════════════════════════════════════════════
    #  NAVIGATION ÉTAPES
    # ═══════════════════════════════════════════════════════════════════════

    def _go_step(self, n):
        if not self._step_contents:
            return
        n = max(0, min(len(self._step_contents) - 1, n))
        self.current_step = n
        for i, sf in enumerate(self._step_contents):
            if i == n:
                sf.pack(fill="both", expand=True)
            else:
                sf.pack_forget()
        self._update_step_ui()
        # Basculer la zone centrale en premier (photo_canvas doit être packé
        # avant de pouvoir être utilisé comme référence before=)
        if n == 2:
            self.photo_canvas.pack_forget()
            self._photo_hint_label.pack_forget()
            self._layout_main_canvas.pack(fill="both", expand=True, pady=4)
            self.root.after(80, self._refresh_layout_main)
            self.root.after(80, self._refresh_step3_photo)
        else:
            self._layout_main_canvas.pack_forget()
            self.photo_canvas.pack(fill="both", expand=True, pady=4)
            self._photo_hint_label.pack()
        # Masquer les sources à partir de l'étape 2
        if n == 0:
            self._src_frame.pack(fill="x", pady=(0, 6), before=self.photo_canvas)
        else:
            self._src_frame.pack_forget()

    def _update_step_ui(self):
        if not self._step_circles:
            return
        C = self._C
        n = self.current_step
        total = len(self._step_contents)
        for i, (circ, lbl) in enumerate(zip(self._step_circles, self._step_labels_w)):
            if i < n:
                circ.config(bg=C["done"])
                lbl.config(fg=C["done"])
            elif i == n:
                circ.config(bg=C["accent"])
                lbl.config(fg=C["accent"])
            else:
                circ.config(bg=C["todo"])
                lbl.config(fg=C["muted"])

        if self._nav_prev_btn:
            self._nav_prev_btn.config(state="normal" if n > 0 else "disabled")
        if self._nav_next_btn:
            can_next = n < total - 1 and self.original_img is not None
            self._nav_next_btn.config(state="normal" if can_next else "disabled")

    # ═══════════════════════════════════════════════════════════════════════
    #  KIOSK
    # ═══════════════════════════════════════════════════════════════════════

    def _toggle_kiosk(self):
        if self.kiosk_mode.get():
            self.root.attributes("-fullscreen", True)
        else:
            self.root.attributes("-fullscreen", False)

    # ═══════════════════════════════════════════════════════════════════════
    #  SETTINGS DIALOG (PIN + tabbed)
    # ═══════════════════════════════════════════════════════════════════════

    def _ask_pin(self):
        C = self._C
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

        entered = []
        dots_var = tk.StringVar(value="")
        dots_lbl = tk.Label(win, textvariable=dots_var,
                            bg="#f0f4f8", fg=C["text"],
                            font=("Arial", 28), width=8,
                            relief="solid", bd=1)
        dots_lbl.pack(pady=(0, 6))

        error_var = tk.StringVar(value="")
        tk.Label(win, textvariable=error_var,
                 bg=C["panel"], fg="#c0392b",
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
                self._open_settings_dialog()
            else:
                error_var.set("Code incorrect — réessayez")
                entered.clear()
                _refresh()

        pad = tk.Frame(win, bg=C["panel"])
        pad.pack()

        BTN_W, BTN_H = 5, 1
        PAD_FONT = ("Arial", 18, "bold")

        def _btn(parent, text, cmd, row, col, fg=None, bg="#f0f4f8"):
            if fg is None:
                fg = C["text"]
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

        _btn(pad, "⌫", _delete, row=3, col=0, fg="#c0392b")
        _btn(pad, "0", lambda: _press(0), row=3, col=1)
        _btn(pad, "✕",
             lambda: [win.grab_release(), win.destroy()],
             row=3, col=2, fg=C["muted"])

        _refresh()

        def _on_key(event):
            if event.char.isdigit():
                _press(int(event.char))
            elif event.keysym in ("BackSpace", "Delete"):
                _delete()
            elif event.keysym == "Escape":
                win.grab_release(); win.destroy()
        win.bind("<Key>", _on_key)
        win.focus_set()

    def _open_settings_dialog(self):
        C = self._C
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

        tk.Frame(t_api, bg=C["border"], height=1).grid(
            row=4, column=0, columnspan=2, sticky="ew", padx=14, pady=6)
        tk.Label(t_api, text="🔒  Code d'accès aux réglages",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 10, "bold")).grid(
                 row=5, column=0, columnspan=2, sticky="w", padx=14, pady=(0, 4))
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

        # ── onglet Validation ANTS ────────────
        t_val = _tab("🔍  Validation")
        t_val.columnconfigure(1, weight=1)

        tk.Label(t_val, text="Seuils de détection — conformité ANTS",
                 bg=C["panel"], fg=C["text"], font=("Arial", 11, "bold")
                 ).grid(row=0, column=0, columnspan=2, sticky="w", padx=14, pady=(14, 2))
        tk.Label(t_val, text="Plus la valeur est haute, plus le critère est strict.",
                 bg=C["panel"], fg=C["muted"], font=("Arial", 9)
                 ).grid(row=1, column=0, columnspan=2, sticky="w", padx=14, pady=(0, 10))
        tk.Frame(t_val, bg=C["border"], height=1).grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 6))

        _row(t_val, 3,  "Sourire (seuil ratio)",     _slider("val_smile_thr",   0.0,  0.05, 0.001))
        _row(t_val, 4,  "Bouche ouverte (seuil)",     _slider("val_mouth_thr",   0.01, 0.12, 0.005))
        _row(t_val, 5,  "Yeux ouverts — EAR min",     _slider("val_ear_thr",     0.05, 0.30, 0.005))
        _row(t_val, 6,  "Frontalité (tolérance)",      _slider("val_frontal_thr", 0.03, 0.25, 0.005))
        _row(t_val, 7,  "Inclinaison max (degrés)",    _slider("val_roll_thr",    1.0,  15.0, 0.5))
        _row(t_val, 8,  "Netteté — Laplacien min",     _slider("val_sharp_thr",   10.0, 200.0, 5.0))

        tk.Label(t_val,
                 text="💡 Les valeurs mesurées s'affichent dans le panneau de résultats lors de la validation.",
                 bg=C["panel"], fg=C["muted"], font=("Arial", 8),
                 wraplength=560, justify="left"
                 ).grid(row=9, column=0, columnspan=2, sticky="w", padx=14, pady=(12, 0))

        # ── onglet Zones layout ───────────────
        t_z = _tab("📍  Zones layout")
        t_z.columnconfigure(0, weight=1)
        t_z.columnconfigure(1, weight=1)

        left_z = tk.Frame(t_z, bg=C["panel"])
        left_z.grid(row=0, column=0, sticky="nsew", padx=(10, 4), pady=8)

        right_z = tk.Frame(t_z, bg="#1a1a2e")
        right_z.grid(row=0, column=1, sticky="nsew", padx=(4, 10), pady=8)
        preview_c = tk.Canvas(right_z, bg="#1a1a2e", highlightthickness=0,
                              width=260, height=360)
        preview_c.pack(fill="both", expand=True)

        ZONE_COLORS = {
            "sig":  "#3b82f6",
            "qr":   "#f59e0b",
            "code": "#10b981",
        }
        ZONE_LABELS = {
            "sig":  "Signature",
            "qr":   "QR Code",
            "code": "Code / Date",
        }

        def _spin_group(parent, row_start, zone, label, color):
            hdr = tk.Frame(parent, bg=color, height=3)
            hdr.grid(row=row_start, column=0, columnspan=6, sticky="ew",
                     pady=(10 if row_start > 0 else 2, 0))
            tk.Label(parent, text=label, bg=C["panel"], fg=color,
                     font=("Arial", 10, "bold")
                     ).grid(row=row_start + 1, column=0, columnspan=6,
                            sticky="w", pady=(2, 4))
            coords = [("x1", f"{zone}_x1"), ("y1", f"{zone}_y1"),
                      ("x2", f"{zone}_x2"), ("y2", f"{zone}_y2")]
            for col, (lbl, key) in enumerate(coords):
                tk.Label(parent, text=lbl, bg=C["panel"], fg=C["muted"],
                         font=("Arial", 8)).grid(row=row_start + 2, column=col * 2,
                                                  sticky="e", padx=(6, 1))
                sp = tk.Spinbox(parent, textvariable=v[key], from_=0, to=3000,
                                width=5, font=("Arial", 9),
                                command=lambda: _refresh_preview())
                sp.grid(row=row_start + 2, column=col * 2 + 1, sticky="w", padx=(0, 4))
                sp.bind("<KeyRelease>", lambda _e: win.after(80, _refresh_preview))

        _spin_group(left_z, 0, "sig",  "🖊  Signature",   ZONE_COLORS["sig"])
        _spin_group(left_z, 3, "qr",   "🔲  QR Code",     ZONE_COLORS["qr"])
        _spin_group(left_z, 6, "code", "📅  Code / Date", ZONE_COLORS["code"])

        tk.Label(left_z,
                 text="Coordonnées dans l'image template originale\n(en pixels, avant mise à l'échelle)",
                 bg=C["panel"], fg=C["muted"], font=("Arial", 8),
                 justify="left"
                 ).grid(row=9, column=0, columnspan=6, sticky="w",
                        padx=6, pady=(12, 0))

        _pcache     = [None]
        _drag_state = [None]
        H = 7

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

        def _hit(mx, my):
            for zone in ZONE_COLORS:
                cx1, cy1, cx2, cy2 = _zone_canvas_box(zone)
                for mode, hx, hy in (("nw", cx1, cy1), ("ne", cx2, cy1),
                                      ("sw", cx1, cy2), ("se", cx2, cy2)):
                    if abs(mx - hx) <= H and abs(my - hy) <= H:
                        return zone, mode
                in_x = cx1 - H <= mx <= cx2 + H
                in_y = cy1 - H <= my <= cy2 + H
                if in_x and in_y:
                    if abs(mx - cx1) <= H: return zone, "w"
                    if abs(mx - cx2) <= H: return zone, "e"
                    if abs(my - cy1) <= H: return zone, "n"
                    if abs(my - cy2) <= H: return zone, "s"
                    if cx1 <= mx <= cx2 and cy1 <= my <= cy2:
                        return zone, "move"
            return None, None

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
                tmpl_path = APP_DIR / "ANTS Template Ephoto V3 RVB Cadre.jpg"
                if tmpl_path.exists():
                    try:
                        tmpl = Image.open(tmpl_path).convert("RGB")
                    except Exception:
                        tmpl = Image.new("RGB", (1800, 1250), "#f0f0f0")
                else:
                    tmpl = Image.new("RGB", (1800, 1250), "#f0f0f0")
                tscale = min(cw / tmpl.width, ch / tmpl.height)
                tw = max(1, int(tmpl.width  * tscale))
                th = max(1, int(tmpl.height * tscale))
                tox = (cw - tw) // 2; toy = (ch - th) // 2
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
                    font_sz = max(6, int(_scale() * 18))
                    preview_c.create_text(cx1 + 3, cy1 + 2, anchor="nw",
                                          text=ZONE_LABELS[zone], fill=color,
                                          font=("Arial", font_sz, "bold"))
                    for hx, hy in ((cx1, cy1), (cx2, cy1), (cx1, cy2), (cx2, cy2)):
                        preview_c.create_rectangle(hx - H, hy - H, hx + H, hy + H,
                                                   fill=color, outline="white", width=1)
                except Exception:
                    pass

        _CURSORS = {
            "move": "fleur", "nw": "size_nw_se", "se": "size_nw_se",
            "ne": "size_ne_sw", "sw": "size_ne_sw",
            "n": "sb_v_double_arrow", "s": "sb_v_double_arrow",
            "e": "sb_h_double_arrow", "w": "sb_h_double_arrow",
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
                w = x2 - x1; h = y2 - y1
                nx1 = max(0, x1 + dx); ny1 = max(0, y1 + dy)
                v[f"{zone}_x1"].set(int(nx1));   v[f"{zone}_y1"].set(int(ny1))
                v[f"{zone}_x2"].set(int(nx1 + w)); v[f"{zone}_y2"].set(int(ny1 + h))
            else:
                nx1, ny1, nx2, ny2 = x1, y1, x2, y2
                if "w" in mode: nx1 = min(x1 + dx, x2 - 10)
                if "e" in mode: nx2 = max(x2 + dx, x1 + 10)
                if "n" in mode: ny1 = min(y1 + dy, y2 - 10)
                if "s" in mode: ny2 = max(y2 + dy, y1 + 10)
                v[f"{zone}_x1"].set(int(max(0, nx1))); v[f"{zone}_y1"].set(int(max(0, ny1)))
                v[f"{zone}_x2"].set(int(max(0, nx2))); v[f"{zone}_y2"].set(int(max(0, ny2)))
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

        # ── onglet Hotfolder ──────────────────
        t_hf = _tab("📂  Hotfolder")
        t_hf.columnconfigure(1, weight=1)

        def _folder_row(parent, row, label, key):
            tk.Label(parent, text=label, bg=C["panel"], fg=C["text"],
                     font=("Arial", 10), anchor="w", width=28
                     ).grid(row=row, column=0, sticky="w", padx=(14, 6), pady=5)
            frm = tk.Frame(parent, bg=C["panel"])
            frm.grid(row=row, column=1, sticky="ew", padx=(0, 14), pady=5)
            frm.columnconfigure(0, weight=1)
            e = tk.Entry(frm, textvariable=v[key], font=("Arial", 9),
                         bg=C["bg"], fg=C["text"], insertbackground=C["text"],
                         relief="solid", bd=1)
            e.grid(row=0, column=0, sticky="ew")
            def _browse(var=v[key]):
                from tkinter import filedialog as _fd
                d = _fd.askdirectory(title="Choisir un dossier", initialdir=var.get() or APP_DIR)
                if d:
                    var.set(d)
            tk.Button(frm, text="…", command=_browse,
                      bg=C["border"], fg=C["text"], font=("Arial", 9),
                      relief="flat", padx=6, cursor="hand2",
                      activebackground=C["trough"]
                      ).grid(row=0, column=1, padx=(4, 0))

        _folder_row(t_hf, 0, "Dossier d'entrée", "hotfolder_input")
        _folder_row(t_hf, 1, "Dossier de sortie", "hotfolder_output")

        tk.Frame(t_hf, bg=C["border"], height=1).grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=14, pady=(8, 4))

        tk.Label(t_hf, text="Mode de traitement", bg=C["panel"], fg=C["text"],
                 font=("Arial", 10), anchor="w"
                 ).grid(row=3, column=0, sticky="w", padx=(14, 6), pady=5)
        mode_frm = tk.Frame(t_hf, bg=C["panel"])
        mode_frm.grid(row=3, column=1, sticky="w", pady=5)
        tk.Radiobutton(mode_frm, text="Automatique (fond + cadrage + export)",
                       variable=v["hotfolder_auto"], value=1,
                       bg=C["panel"], fg=C["text"], font=("Arial", 10),
                       selectcolor=C["panel"], activebackground=C["panel"],
                       cursor="hand2").pack(anchor="w")
        tk.Radiobutton(mode_frm, text="Semi-auto (charge seulement dans l'UI)",
                       variable=v["hotfolder_auto"], value=0,
                       bg=C["panel"], fg=C["text"], font=("Arial", 10),
                       selectcolor=C["panel"], activebackground=C["panel"],
                       cursor="hand2").pack(anchor="w")

        tk.Label(t_hf,
                 text="💡 En mode automatique, chaque photo reçue dans le dossier d'entrée\n"
                      "est traitée (suppression fond + cadrage IA) puis exportée dans le dossier\n"
                      "de sortie. L'original est archivé dans un sous-dossier 'done'.",
                 bg=C["panel"], fg=C["muted"], font=("Arial", 9), justify="left"
                 ).grid(row=4, column=0, columnspan=2, sticky="w", padx=14, pady=(16, 0))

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
            global API_KEY, API_BASE, BG_MODEL_NAME, BG_MODEL_PATH
            if self._cfg.get("api_key"):
                API_KEY = self._cfg["api_key"]
            API_BASE = self._cfg.get("api_base", API_BASE)
            BG_MODEL_NAME = self._cfg.get("bg_model", "birefnet-general-lite")
            BG_MODEL_PATH = APP_DIR / f"{BG_MODEL_NAME}.onnx"
            self.bg_session = None
            # Sync layout_zones from spinboxes
            for zone in ("sig", "qr", "code"):
                self.layout_zones[zone] = (
                    self._cfg.get(f"{zone}_x1", 0), self._cfg.get(f"{zone}_y1", 0),
                    self._cfg.get(f"{zone}_x2", 0), self._cfg.get(f"{zone}_y2", 0),
                )
            # Répercute les nouveaux défauts config sur les sliders UI
            self.clahe_intensity.set(int(round(self._cfg.get("clahe_intensity", 0.30) * 100)))
            matte = self._cfg.get("matte_amount", 1.625)
            self.bg_aggressiveness.set(int(max(0, min(100, round((matte - 0.5) / 2.5 * 100)))))
            self._refresh_bg_color_btn()
            self._save_cfg()
            win.grab_release()
            win.destroy()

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

    # ═══════════════════════════════════════════════════════════════════════
    #  HOTFOLDER
    # ═══════════════════════════════════════════════════════════════════════

    def _build_hotfolder_bar(self, parent):
        C = self._C
        tk.Frame(parent, bg=C["border"], height=1).pack(fill="x")
        bar = tk.Frame(parent, bg=C["panel"], pady=4)
        bar.pack(fill="x", padx=10)

        self._hf_dot = tk.Label(bar, text="●", font=("Segoe UI", 11),
                                 bg=C["panel"], fg="#dc2626")
        self._hf_dot.pack(side="left", padx=(0, 4))

        tk.Label(bar, text="HOTFOLDER", font=("Segoe UI", 8, "bold"),
                 bg=C["panel"], fg=C["muted"]).pack(side="left", padx=(0, 6))

        tk.Label(bar, textvariable=self._hf_status_var, font=self._F_SM,
                 bg=C["panel"], fg=C["muted"], anchor="w").pack(side="left", fill="x", expand=True)

        self._hf_toggle_btn = tk.Button(
            bar, text="▶  Démarrer",
            command=self._toggle_hotfolder,
            bg=C["border"], fg=C["text"], font=self._F_SM,
            relief="flat", activebackground=C["trough"],
            cursor="hand2", padx=8
        )
        self._hf_toggle_btn.pack(side="right")

    def _toggle_hotfolder(self):
        if self._hf_active:
            self._stop_hotfolder()
        else:
            self._start_hotfolder()

    def _start_hotfolder(self):
        input_dir = self._cfg.get("hotfolder_input", "").strip()
        if not input_dir:
            messagebox.showwarning("Hotfolder",
                                   "Configure d'abord le dossier d'entrée dans Réglages (onglet Hotfolder).")
            return
        if not Path(input_dir).is_dir():
            messagebox.showerror("Hotfolder", f"Dossier introuvable :\n{input_dir}")
            return
        self._hotfolder_stop.clear()
        self._hotfolder_thread = threading.Thread(target=self._hotfolder_worker, daemon=True)
        self._hotfolder_thread.start()
        self._hf_active = True
        self._hf_status_var.set("En attente de fichiers…")
        if self._hf_dot:
            self._hf_dot.config(fg="#22c55e")
        if self._hf_toggle_btn:
            self._hf_toggle_btn.config(text="⏹  Arrêter",
                                        bg="#dc2626", fg="white",
                                        activebackground="#b91c1c")
        self.log(f"Hotfolder démarré → {input_dir}")

    def _stop_hotfolder(self):
        self._hotfolder_stop.set()
        self._hf_active = False
        self._hf_status_var.set("Inactif")
        if self._hf_dot:
            try:
                self._hf_dot.config(fg="#dc2626")
            except Exception:
                pass
        if self._hf_toggle_btn:
            try:
                C = self._C
                self._hf_toggle_btn.config(text="▶  Démarrer",
                                            bg=C["border"], fg=C["text"],
                                            activebackground=C["trough"])
            except Exception:
                pass

    def _hotfolder_worker(self):
        input_path = Path(self._cfg.get("hotfolder_input", ""))
        seen = set()
        try:
            for f in input_path.iterdir():
                seen.add(f.name)
        except Exception:
            pass

        while not self._hotfolder_stop.is_set():
            try:
                if input_path.is_dir():
                    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
                    for f in sorted(input_path.iterdir(), key=lambda x: x.stat().st_mtime):
                        if self._hotfolder_stop.is_set():
                            break
                        if f.is_file() and f.suffix.lower() in exts and f.name not in seen:
                            try:
                                s1 = f.stat().st_size
                                time.sleep(0.8)
                                if not f.exists():
                                    continue
                                s2 = f.stat().st_size
                                if s1 == s2 and s2 > 0:
                                    seen.add(f.name)
                                    self.root.after(0, lambda p=f: self._hotfolder_dispatch(p))
                                    time.sleep(0.3)
                            except Exception:
                                pass
            except Exception:
                pass
            self._hotfolder_stop.wait(2.0)

    def _hotfolder_dispatch(self, path):
        if not path.exists() or not self._hf_active:
            return
        try:
            img = Image.open(path)
            self._hotfolder_current_file = path
            short = path.name[:28] + ("…" if len(path.name) > 28 else "")
            self._hf_status_var.set(f"Traitement : {short}")
            self.log(f"Hotfolder : {path.name}")
            auto_mode = int(self._cfg.get("hotfolder_auto", 1))
            if auto_mode == 1:
                self.load_source_image(img, f"HF: {path.name}", photo_path=path)
                self.remove_background_gray(
                    show_errors=False,
                    on_success=lambda: self.auto_align_photo(
                        show_errors=False,
                        on_success=self._hotfolder_export
                    )
                )
            else:
                self.load_source_image(img, f"HF: {path.name}", photo_path=path)
                self._hotfolder_current_file = None
                self._hf_status_var.set("En attente de fichiers…")
        except Exception as e:
            self.log(f"Hotfolder erreur {path.name} : {e}")
            self._hf_status_var.set("En attente de fichiers…")

    def _hotfolder_export(self):
        if self.preview_img is None:
            self.log("Hotfolder : pas de photo traitée à exporter.")
            return
        output_dir = self._cfg.get("hotfolder_output", "").strip()
        if not output_dir:
            self.log("Hotfolder : dossier de sortie non configuré, export ignoré.")
            return
        out_path = Path(output_dir)
        try:
            out_path.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self.log(f"Hotfolder : impossible de créer le dossier de sortie : {e}")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = out_path / f"photo_{ts}.jpg"
        try:
            self.preview_img.save(out_file, "JPEG", quality=95)
            self.log(f"Hotfolder : exporté → {out_file.name}")
        except Exception as e:
            self.log(f"Hotfolder : erreur export : {e}")
            return
        if self._hotfolder_current_file and self._hotfolder_current_file.exists():
            try:
                done_dir = self._hotfolder_current_file.parent / "done"
                done_dir.mkdir(exist_ok=True)
                dest = done_dir / self._hotfolder_current_file.name
                if dest.exists():
                    dest.unlink()
                self._hotfolder_current_file.rename(dest)
            except Exception as e:
                self.log(f"Hotfolder : impossible d'archiver la source : {e}")
        self._hotfolder_current_file = None
        self._hf_status_var.set("En attente de fichiers…")

    def log(self, msg):
        self.status.insert("end", msg + "\n")
        self.status.see("end")
        self.root.update_idletasks()

    def show_progress(self, title, message):
        progress_window = tk.Toplevel(self.root)
        progress_window.title(title)
        progress_window.transient(self.root)
        progress_window.resizable(False, False)
        progress_window.protocol("WM_DELETE_WINDOW", lambda: None)
        progress_window.geometry("460x120")

        message_var = tk.StringVar(value=message)
        tk.Label(
            progress_window,
            textvariable=message_var,
            font=("Arial", 11, "bold"),
            width=46,
            anchor="w"
        ).pack(padx=18, pady=(16, 8))

        progress_bar = ttk.Progressbar(
            progress_window,
            mode="indeterminate",
            length=360
        )
        progress_bar.pack(padx=18, pady=(0, 16))
        progress_bar.start(12)

        progress_window.update_idletasks()
        x = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - progress_window.winfo_width()) // 2)
        y = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - progress_window.winfo_height()) // 3)
        progress_window.geometry(f"+{x}+{y}")
        progress_window.deiconify()
        progress_window.lift()
        progress_window.focus_force()
        progress_window.grab_set()
        progress_window.update()
        self.root.update()
        return progress_window, message_var, progress_bar

    def update_progress(self, progress_window, message_var, message):
        if progress_window is None:
            return
        message_var.set(message)
        progress_window.lift()
        progress_window.update()
        self.root.update()

    def close_progress(self, progress_window, progress_bar):
        if progress_window is None:
            return
        progress_bar.stop()
        progress_window.grab_release()
        progress_window.destroy()
        self.root.update_idletasks()

    def preload_background_model(self):
        if self.bg_session is not None:
            return

        if new_session is None:
            self.log("Initialisation IA impossible : rembg n'est pas disponible.")
            return

        if not BG_MODEL_PATH.exists():
            self.log(f"Initialisation IA impossible : modele absent ({BG_MODEL_PATH}).")
            return

        progress_window, message_var, progress_bar = self.show_progress(
            "Initialisation IA",
            f"Chargement du modele {BG_MODEL_NAME}..."
        )
        self.log(f"Chargement initial du modele IA {BG_MODEL_NAME}.")

        def _load():
            session = None
            error = None
            try:
                os.environ["U2NET_HOME"] = str(APP_DIR)
                with suppress_native_stderr():
                    session = new_session(BG_MODEL_NAME)
            except Exception as exc:
                error = exc
            self.root.after(0, lambda: self._finish_preload(progress_window, progress_bar, session, error))

        threading.Thread(target=_load, daemon=True).start()

    def _finish_preload(self, progress_window, progress_bar, session, error):
        self.close_progress(progress_window, progress_bar)
        if error is not None:
            self.log(f"Erreur chargement modele IA : {error}")
            messagebox.showerror("Initialisation IA", str(error))
        else:
            self.bg_session = session
            self.log("Modele IA pret pour le detourage.")

    def apply_clahe_if_enabled(self, image):
        if not self.use_clahe.get():
            return image
        if enhance_image_advanced is None:
            self.log("CLAHE indisponible : module ants_image_enhance introuvable.")
            return image

        intensity = self.clahe_intensity.get() / 100.0
        enhanced = enhance_image_advanced(image, method="clahe", intensity=intensity)
        self.log(f"CLAHE applique. Intensite {self.clahe_intensity.get()}/100.")
        return enhanced.convert("RGB")

    def refine_alpha_mask(self, alpha_img, blur_radius=0.4, expand_px=0, smooth=True):
        try:
            if cv2 is None:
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

    def edge_matte_to_bg(self, rgba_img, bg_rgb, amount=1.5):
        arr = np.array(rgba_img).astype(np.float32)
        rgb = arr[..., :3]
        alpha = arr[..., 3]
        bg = np.array(bg_rgb, dtype=np.float32)
        alpha_norm = alpha / 255.0
        weight = np.clip(amount * (1.0 - alpha_norm), 0, 1)[..., None]
        rgb_out = rgb * (1 - weight) + bg[None, None, :] * weight
        out = np.dstack([rgb_out, alpha]).astype(np.uint8)
        return Image.fromarray(out, mode="RGBA")

    def load_source_image(self, image, label, photo_path=None):
        self.photo_path = photo_path
        self.capture_date = datetime.now()
        self.source_img = image.convert("RGB")
        self.source_img = ImageOps.exif_transpose(self.source_img)
        self.original_img = self.source_img.copy()
        self.cutout_rgba = None
        self.mask_alpha = None
        self.bg_removed = False
        if self.split_compare:
            self.split_compare = False
            if hasattr(self, "_split_btn"):
                self._split_btn.config(bg=self._C["border"], fg=self._C["text"],
                                       activebackground=self._C["trough"])
        if self._adjust_after_id is not None:
            self.root.after_cancel(self._adjust_after_id)
            self._adjust_after_id = None
        self.exposure.set(0)
        self.brightness.set(0)
        self.contrast.set(0)
        self.saturation.set(0)
        self.sharpness.set(0)
        self.shadows.set(0)
        self.temperature.set(0)
        self.photo_validated = False
        self.last_request_id = None
        self.last_layout_path = None
        self.clear_signature()
        self.signature_section.pack_forget()
        self.zoom.set(1.0)
        self.offset_x.set(0)
        self.offset_y.set(0)
        self.rotation.set(0.0)
        self.bg_aggressiveness.set(45)
        self.bg_aggressiveness_scale.config(state="normal")
        self.bg_button.config(state="normal")
        self.auto_button.config(state="disabled")
        self.validate_photo_button.config(state="disabled")
        self.send_button.config(state="disabled")
        self.layout_button.config(state="disabled")
        self.phone_button.config(state="disabled")
        self.render_photo()
        self._update_step_ui()
        self.log(f"Photo chargee : {label}")
        if self.auto_process_after_select.get():
            self.log("Traitement automatique: fond gris puis cadrage IA.")
            self.remove_background_gray(
                show_errors=True,
                on_success=lambda: self.auto_align_photo(show_errors=True)
            )
        else:
            self.log("Etape 2: enlever le fond et appliquer le fond gris.")

    def choose_photo(self):
        path = filedialog.askopenfilename(
            title="Choisir une photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return

        image = Image.open(path).convert("RGB")
        self.load_source_image(image, Path(path).name, photo_path=path)

    def detect_video_devices(self):
        self.video_devices = []
        if cv2 is None:
            self.log("Acquisition video indisponible : OpenCV n'est pas disponible.")
            return

        self.log("Detection des peripheriques video...")

        def _scan():
            devices = []
            for index in range(6):
                cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    continue
                ok, _frame = cap.read()
                cap.release()
                if ok:
                    devices.append(index)
            self.root.after(0, lambda: self._finish_detect_video_devices(devices))

        threading.Thread(target=_scan, daemon=True).start()

    def _finish_detect_video_devices(self, devices):
        self.video_devices = devices
        if devices:
            self.selected_video_device.set(devices[0])
            self.camera_button.config(state="normal")
            labels = ", ".join(str(d) for d in devices)
            self.log(f"Camera(s) detectee(s) : {labels}")
        else:
            self.camera_button.config(state="disabled")
            self.log("Aucune camera detectee.")

    def open_camera_preview(self):
        if cv2 is None:
            messagebox.showerror("Erreur caméra", "opencv-python n'est pas installé.")
            return

        # Détection des caméras disponibles
        available = []
        for idx in range(5):
            c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if c.isOpened():
                available.append(idx)
                c.release()
        if not available:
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

        # ── Barre du haut : sélecteur caméra ──────────────────────────
        top_bar = tk.Frame(win, bg="#0f172a", height=48)
        top_bar.pack(fill="x")
        top_bar.pack_propagate(False)
        tk.Label(top_bar, text="Caméra :", bg="#0f172a", fg="#93c5fd",
                 font=("Arial", 11)).pack(side="left", padx=(16, 6), pady=10)
        cam_var = tk.IntVar(value=available[0])
        for idx in available:
            tk.Radiobutton(top_bar, text=f"Caméra {idx}", variable=cam_var, value=idx,
                           bg="#0f172a", fg="white", selectcolor="#1e3a8a",
                           activebackground="#0f172a", activeforeground="white",
                           font=("Arial", 10)).pack(side="left", padx=6)
        tk.Label(top_bar, text="Espace = capturer  •  Échap = annuler",
                 bg="#0f172a", fg="#475569",
                 font=("Arial", 9)).pack(side="right", padx=16)

        # ── Canvas plein écran ─────────────────────────────────────────
        canvas = tk.Canvas(win, bg="black", highlightthickness=0)
        canvas.pack(fill="both", expand=True)

        # ── Barre du bas : boutons ─────────────────────────────────────
        bot_bar = tk.Frame(win, bg="#0f172a", height=70)
        bot_bar.pack(fill="x")
        bot_bar.pack_propagate(False)

        captured   = [None]
        cap_holder = [None]
        running    = [True]
        countdown  = [0]

        def _open_cam(idx):
            if cap_holder[0] is not None:
                cap_holder[0].release()
            c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if c.isOpened():
                cap_holder[0] = c

        def _real_capture():
            c = cap_holder[0]
            if c is not None:
                ok, frame = c.read()
                if ok:
                    captured[0] = Image.fromarray(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            running[0] = False
            if cap_holder[0]:
                cap_holder[0].release()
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
            if cap_holder[0]:
                cap_holder[0].release()
            win.grab_release()
            win.destroy()

        tk.Button(bot_bar, text="✕  Annuler",
                  font=("Arial", 12), bg="#c0392b", fg="white",
                  relief="flat", padx=20, pady=12,
                  command=_cancel).pack(side="right", padx=(8, 20), pady=10)
        capture_btn = tk.Button(bot_bar, text="📸  Capturer",
                                font=("Arial", 14, "bold"), bg="#1f8f3a", fg="white",
                                relief="flat", padx=30, pady=12,
                                command=_start_countdown)
        capture_btn.pack(side="right", padx=(0, 8), pady=10)

        # ── Guides ANTS sur le flux live ───────────────────────────────
        def _draw_guides_on_canvas(cw, ch):
            cam = cap_holder[0]
            if cam is None:
                return
            fw = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH)  or 640)
            fh = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            scale = min(cw / max(1, fw), ch / max(1, fh))
            iw = int(fw * scale); ih = int(fh * scale)
            ox = (cw - iw) // 2;  oy = (ch - ih) // 2

            s  = min(iw / PHOTO_FRAME_WIDTH, ih / PHOTO_FRAME_HEIGHT)
            pw = int(PHOTO_FRAME_WIDTH  * s); ph = int(PHOTO_FRAME_HEIGHT * s)
            px = ox + (iw - pw) // 2;         py = oy + (ih - ph) // 2

            def sx(v): return px + int(v * s)
            def sy(v): return py + int(v * s)

            # Rectangle de cadrage
            gx1 = sx(58); gy1 = sy(38)
            gx2 = sx(PHOTO_FRAME_WIDTH - 58); gy2 = sy(PHOTO_FRAME_HEIGHT - 56)
            canvas.create_rectangle(gx1, gy1, gx2, gy2,
                                    outline="#707070", width=1, tags="guide")
            # Croix centrale
            cx2 = sx(PHOTO_FRAME_WIDTH  // 2)
            cy2 = sy(PHOTO_FRAME_HEIGHT // 2)
            canvas.create_line(cx2, py, cx2, py + ph,
                                fill="#ffd400", width=1, dash=(4, 4), tags="guide")
            canvas.create_line(px, cy2, px + pw, cy2,
                                fill="#ffd400", width=1, dash=(4, 4), tags="guide")
            # Ovale visage
            fh_g = int(PHOTO_FRAME_HEIGHT * GUIDE_FACE_HEIGHT_RATIO)
            fw_g = min(int(fh_g * GUIDE_FACE_ASPECT_RATIO), PHOTO_FRAME_WIDTH - 60)
            fx1  = PHOTO_FRAME_WIDTH  // 2 - fw_g // 2
            fy1  = PHOTO_FRAME_HEIGHT // 2 - fh_g // 2 + GUIDE_FACE_CENTER_Y_OFFSET
            pts  = []
            for ppx, ppy in FACE_OUTLINE_POINTS:
                pts.extend([sx(fx1 + ppx * fw_g), sy(fy1 + ppy * fh_g)])
            canvas.create_line(*pts, smooth=True, splinesteps=18,
                               fill="red", width=max(1, int(2 * s)), tags="guide")
            # Bande yeux
            et = sy(int(PHOTO_FRAME_HEIGHT * GUIDE_EYE_BAND_TOP_RATIO))
            eb = sy(int(PHOTO_FRAME_HEIGHT * GUIDE_EYE_BAND_BOTTOM_RATIO))
            canvas.create_line(gx1, et, gx2, et, fill="#1e90ff", width=1, tags="guide")
            canvas.create_line(gx1, eb, gx2, eb, fill="#1e90ff", width=1, tags="guide")
            canvas.create_text(px + 8, py + ph - 10, anchor="sw",
                               text="Alignez les yeux sur la bande bleue",
                               fill="white",
                               font=("Arial", max(8, int(10 * s)), "bold"),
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
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil = Image.fromarray(frame_rgb)
                    cw = max(1, canvas.winfo_width())
                    ch = max(1, canvas.winfo_height())
                    scale = min(cw / pil.width, ch / pil.height)
                    dw = max(1, int(pil.width  * scale))
                    dh = max(1, int(pil.height * scale))
                    pil = pil.resize((dw, dh), Image.NEAREST)
                    tk_img = ImageTk.PhotoImage(pil)
                    canvas.image = tk_img
                    canvas.delete("all")
                    canvas.create_image((cw - dw) // 2, (ch - dh) // 2,
                                        anchor="nw", image=tk_img)
                    _draw_guides_on_canvas(cw, ch)
                    # Overlay décompte coloré
                    n = countdown[0]
                    if n > 0:
                        r   = min(cw, ch) // 7
                        cxo = cw // 2; cyo = ch // 2
                        col = {3: "#e74c3c", 2: "#e67e22", 1: "#27ae60"}.get(n, "#1a1a2e")
                        canvas.create_oval(cxo - r, cyo - r, cxo + r, cyo + r,
                                           fill=col, outline="white", width=4)
                        canvas.create_text(cxo, cyo, text=str(n),
                                           fill="white", font=("Arial", r, "bold"))
            win.after(33, _update)

        def _on_key(event):
            if event.keysym == "space":
                _start_countdown()
            elif event.keysym == "Escape":
                _cancel()

        win.bind("<Key>", _on_key)
        win.focus_set()
        _update()
        win.wait_window()

        if captured[0] is not None:
            label = f"camera_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            self.load_source_image(captured[0], label)

    def remove_background_gray(self, show_errors=True, on_success=None):
        if self.source_img is None:
            if show_errors:
                messagebox.showerror("Erreur", "Choisis d'abord une photo.")
            return
        if new_session is None or remove is None or np is None:
            if show_errors:
                messagebox.showerror("Erreur", "rembg/numpy ne sont pas disponibles pour enlever le fond.")
            return
        if not BG_MODEL_PATH.exists():
            if show_errors:
                messagebox.showerror("Erreur", f"Modele {BG_MODEL_NAME}.onnx introuvable :\n{BG_MODEL_PATH}")
            return

        source_snapshot = self.source_img.copy()
        session_snapshot = self.bg_session
        aggressiveness = self.bg_aggressiveness.get()
        use_clahe = self.use_clahe.get()
        clahe_intensity = self.clahe_intensity.get()

        progress_window, message_var, progress_bar = self.show_progress(
            "Suppression du fond", "Preparation..."
        )
        self.bg_button.config(state="disabled")

        def _set_msg(msg):
            self.root.after(0, lambda m=msg: message_var.set(m))

        def _work():
            result_img = None
            cutout_rgba_result = None
            new_sess = None
            error = None
            try:
                _set_msg("Amelioration CLAHE avant detourage...")
                if use_clahe and enhance_image_advanced is not None:
                    enhanced = enhance_image_advanced(source_snapshot, method="clahe", intensity=clahe_intensity / 100.0)
                    enhanced_source = enhanced.convert("RGB")
                else:
                    enhanced_source = source_snapshot

                os.environ["U2NET_HOME"] = str(APP_DIR)
                _set_msg(f"Chargement modele {BG_MODEL_NAME}..." if session_snapshot is None else "Detourage du sujet...")
                with suppress_native_stderr():
                    sess = session_snapshot or new_session(BG_MODEL_NAME)
                    new_sess = sess
                    _set_msg("Detourage du sujet...")
                    cutout = remove(enhanced_source, session=sess)

                _set_msg("Raffinage du masque et fond gris...")
                cutout = cutout.convert("RGBA")
                alpha = self.refine_alpha_mask(cutout.getchannel("A"), blur_radius=0.4, expand_px=0, smooth=True)
                cutout.putalpha(alpha)
                cutout_rgba_result = cutout  # sauvegarde pour reapplication temps reel

                gray_rgb = (self._cfg.get("bg_gray_r", 210), self._cfg.get("bg_gray_g", 210), self._cfg.get("bg_gray_b", 210))
                matte_amount = 0.5 + (aggressiveness / 100.0) * 2.5
                mated = self.edge_matte_to_bg(cutout, gray_rgb, amount=matte_amount)
                gray_bg = Image.new("RGBA", mated.size, (*gray_rgb, 255))
                result_img = Image.alpha_composite(gray_bg, mated).convert("RGB")
            except Exception as exc:
                error = exc
            self.root.after(0, lambda: self._finish_remove_background(
                progress_window, progress_bar, result_img, cutout_rgba_result, new_sess, aggressiveness, error, show_errors, on_success
            ))

        threading.Thread(target=_work, daemon=True).start()

    def _finish_remove_background(self, progress_window, progress_bar, result_img, cutout_rgba,
                                   new_sess, aggressiveness, error, show_errors, on_success):
        self.close_progress(progress_window, progress_bar)
        self.bg_button.config(state="normal")
        if error is not None:
            self.log(f"Erreur suppression fond : {error}")
            if show_errors:
                messagebox.showerror("Erreur fond gris", str(error))
            return

        if new_sess is not None:
            self.bg_session = new_sess
        self.cutout_rgba = cutout_rgba
        self.mask_alpha = cutout_rgba.getchannel("A").copy() if cutout_rgba is not None else None
        self.original_img = result_img
        self.bg_removed = True
        self.photo_validated = False
        self.zoom.set(1.0)
        self.offset_x.set(0)
        self.offset_y.set(0)
        self.rotation.set(0.0)
        self.auto_button.config(state="normal")
        self.validate_photo_button.config(state="disabled")
        self.send_button.config(state="disabled")
        self.layout_button.config(state="disabled")
        self.phone_button.config(state="disabled")
        self.signature_section.pack_forget()
        self.log(f"Fond supprime avec rembg/{BG_MODEL_NAME}.onnx local. Agressivite {aggressiveness}/100.")
        self.log("Etape 3: lance le cadrage IA visage.")
        if self._adjust_after_id is not None:
            self.root.after_cancel(self._adjust_after_id)
            self._adjust_after_id = None
        self._do_apply_all_adjustments()
        if on_success is not None:
            on_success()

    def _apply_retinex_msrcp(self, img, intensity=0.5):
        """Correction d'exposition automatique : gamma adaptatif + étirement histogramme
        appliqués uniquement sur le canal L (LAB) — couleurs intactes, pas d'artefacts."""
        if np is None or cv2 is None or intensity <= 0:
            return img

        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b_ch = cv2.split(lab)
        l_f = l.astype(np.float32)

        # 1. Étirement percentile (coupe 1 % de hautes/basses lumières brûlées)
        p1, p99 = np.percentile(l_f, 1), np.percentile(l_f, 99)
        if p99 > p1:
            l_s = np.clip((l_f - p1) / (p99 - p1) * 255.0, 0, 255)
        else:
            l_s = l_f.copy()

        # 2. Gamma adaptatif : ramène la luminosité moyenne vers 128
        mean_l = float(np.mean(l_s))
        if mean_l > 1.0:
            gamma = math.log(128.0 / 255.0) / math.log(max(mean_l / 255.0, 1e-6))
            gamma = float(np.clip(gamma, 0.35, 3.0))
        else:
            gamma = 1.0

        lut = (np.power(np.arange(256, dtype=np.float32) / 255.0, gamma) * 255.0)
        lut = np.clip(lut, 0, 255).astype(np.uint8)
        l_gamma = lut[l_s.astype(np.uint8)]

        # Fusion selon intensité (0 = original, 1 = pleine correction)
        l_result = np.clip(
            intensity * l_gamma.astype(np.float32) + (1.0 - intensity) * l_f,
            0, 255
        ).astype(np.uint8)

        result = cv2.cvtColor(cv2.merge([l_result, a, b_ch]), cv2.COLOR_LAB2RGB)
        return Image.fromarray(result)

    def _apply_clahe_cv2(self, img, intensity):
        if intensity <= 0 or cv2 is None or np is None:
            return img
        clip_limit = intensity * 15.0
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        lab_eq = cv2.merge([clahe.apply(l), a, b])
        return Image.fromarray(cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB))

    def _apply_image_adjustments(self, img):
        e = self.exposure.get()
        if e != 0 and np is not None:
            factor = 2 ** (e / 50.0)
            arr = np.array(img).astype(np.float32) * factor
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        b = self.brightness.get()
        if b != 0:
            img = ImageEnhance.Brightness(img).enhance(2 ** (b / 100.0))

        c = self.contrast.get()
        if c != 0:
            img = ImageEnhance.Contrast(img).enhance(2 ** (c / 100.0))

        s = self.saturation.get()
        if s != 0:
            img = ImageEnhance.Color(img).enhance(max(0.0, 1.0 + s / 100.0))

        sh = self.sharpness.get()
        if sh > 0:
            img = ImageEnhance.Sharpness(img).enhance(1.0 + sh / 50.0)

        sd = self.shadows.get()
        if sd != 0 and np is not None:
            lut = np.arange(256, dtype=np.float32)
            shadow_weight = ((255.0 - lut) / 255.0) ** 1.5
            lut = np.clip(lut + (sd / 100.0) * shadow_weight * 80, 0, 255)
            arr = np.array(img)
            img = Image.fromarray(lut[arr].astype(np.uint8))

        t = self.temperature.get()
        if t != 0 and np is not None:
            strength = abs(t) / 50.0
            arr = np.array(img).astype(np.float32)
            if t > 0:
                arr[..., 0] = np.clip(arr[..., 0] + 30 * strength, 0, 255)
                arr[..., 2] = np.clip(arr[..., 2] - 20 * strength, 0, 255)
            else:
                arr[..., 0] = np.clip(arr[..., 0] - 20 * strength, 0, 255)
                arr[..., 2] = np.clip(arr[..., 2] + 30 * strength, 0, 255)
            img = Image.fromarray(arr.astype(np.uint8))

        return img

    def _toggle_split_compare(self):
        self.split_compare = not self.split_compare
        C = self._C
        if hasattr(self, "_split_btn"):
            if self.split_compare:
                self._split_btn.config(bg=C["accent"], fg="white",
                                       activebackground="#1d4ed8")
            else:
                self._split_btn.config(bg=C["border"], fg=C["text"],
                                       activebackground=C["trough"])
        self.render_photo()

    def _schedule_photo_adjust(self, *_):
        if self.original_img is None:
            return
        if self._adjust_after_id is not None:
            self.root.after_cancel(self._adjust_after_id)
            self._adjust_after_id = None
        self._do_apply_all_adjustments()

    def _refresh_bg_color_btn(self):
        if not hasattr(self, "_bg_color_btn"):
            return
        r = self._cfg.get("bg_gray_r", 210)
        g = self._cfg.get("bg_gray_g", 210)
        b = self._cfg.get("bg_gray_b", 210)
        hex_c = f"#{r:02x}{g:02x}{b:02x}"
        self._bg_color_btn.config(bg=hex_c, activebackground=hex_c)

    def _pick_bg_color(self):
        r = self._cfg.get("bg_gray_r", 210)
        g = self._cfg.get("bg_gray_g", 210)
        b = self._cfg.get("bg_gray_b", 210)
        result = colorchooser.askcolor(
            color=f"#{r:02x}{g:02x}{b:02x}",
            title="Couleur du fond",
            parent=self.root
        )
        if result[0] is None:
            return
        nr, ng, nb = (int(x) for x in result[0])
        self._cfg["bg_gray_r"] = nr
        self._cfg["bg_gray_g"] = ng
        self._cfg["bg_gray_b"] = nb
        self._refresh_bg_color_btn()
        if self.mask_alpha is not None:
            popup = self._show_wait_popup("Application couleur…")
            self.root.after(30, lambda: self._slider_calc_and_close(self._schedule_photo_adjust, popup))

    def _do_apply_all_adjustments(self):
        self._adjust_after_id = None
        if self.original_img is None:
            return
        try:
            source = self.source_img if self.source_img is not None else self.original_img
            if self.use_retinex.get():
                source = self._apply_retinex_msrcp(source, self.retinex_intensity.get() / 100.0)
            img = self._apply_clahe_cv2(source, self.clahe_intensity.get() / 100.0)
            img = self._apply_image_adjustments(img)

            if self.mask_alpha is not None:
                new_cutout = img.convert("RGBA")
                new_cutout.putalpha(self.mask_alpha)
                self.cutout_rgba = new_cutout
                gray_rgb = (self._cfg.get("bg_gray_r", 210), self._cfg.get("bg_gray_g", 210), self._cfg.get("bg_gray_b", 210))
                matte_amount = 0.5 + (self.bg_aggressiveness.get() / 100.0) * 2.5
                mated = self.edge_matte_to_bg(new_cutout, gray_rgb, amount=matte_amount)
                gray_bg = Image.new("RGBA", mated.size, (*gray_rgb, 255))
                self.original_img = Image.alpha_composite(gray_bg, mated).convert("RGB")
            else:
                self.original_img = img

            self.render_photo()
        except Exception as exc:
            self.log(f"Erreur retouches : {exc}")

    def reset_adjustments(self):
        for var, val in (
            (self.exposure,          0),
            (self.brightness,        0),
            (self.contrast,          0),
            (self.saturation,        0),
            (self.sharpness,         0),
            (self.shadows,           0),
            (self.temperature,       0),
            (self.clahe_intensity,    30),
            (self.bg_aggressiveness,  45),
            (self.retinex_intensity,  50),
        ):
            var.set(val)
        if self._adjust_after_id is not None:
            self.root.after_cancel(self._adjust_after_id)
            self._adjust_after_id = None
        self._do_apply_all_adjustments()

    def choose_overlay(self):
        path = filedialog.askopenfilename(
            title="Choisir un overlay",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not path:
            return

        self.overlay_path = path
        self.overlay_img = Image.open(path).convert("RGBA")
        self.log(f"Overlay charge : {Path(path).name}")

    def render_photo(self):
        if self.original_img is None:
            return

        img = self.original_img.copy()
        ratio = max(PHOTO_FRAME_WIDTH / img.width, PHOTO_FRAME_HEIGHT / img.height) * self.zoom.get()
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.LANCZOS)
        if abs(self.rotation.get()) > 0.01:
            bg_fill = (self._cfg.get("bg_gray_r", 210), self._cfg.get("bg_gray_g", 210), self._cfg.get("bg_gray_b", 210))
            img = img.rotate(self.rotation.get(), resample=Image.BICUBIC, expand=True, fillcolor=bg_fill)

        x = max(0, (img.width - PHOTO_FRAME_WIDTH) // 2 + self.offset_x.get())
        y = max(0, (img.height - PHOTO_FRAME_HEIGHT) // 2 + self.offset_y.get())

        if x + PHOTO_FRAME_WIDTH > img.width:
            x = max(0, img.width - PHOTO_FRAME_WIDTH)
        if y + PHOTO_FRAME_HEIGHT > img.height:
            y = max(0, img.height - PHOTO_FRAME_HEIGHT)

        img = img.crop((x, y, x + PHOTO_FRAME_WIDTH, y + PHOTO_FRAME_HEIGHT))
        self.preview_img = img

        # ── Vue avant/après ────────────────────────────────────────────────
        if self.split_compare and self.source_img is not None:
            before = self.source_img.copy()
            br = max(PHOTO_FRAME_WIDTH / before.width, PHOTO_FRAME_HEIGHT / before.height) * self.zoom.get()
            before = before.resize((int(before.width * br), int(before.height * br)), Image.LANCZOS)
            if abs(self.rotation.get()) > 0.01:
                before = before.rotate(self.rotation.get(), resample=Image.BICUBIC,
                                       expand=True, fillcolor=(210, 210, 210))
            bx = max(0, min((before.width  - PHOTO_FRAME_WIDTH),
                            (before.width  - PHOTO_FRAME_WIDTH) // 2 + self.offset_x.get()))
            by = max(0, min((before.height - PHOTO_FRAME_HEIGHT),
                            (before.height - PHOTO_FRAME_HEIGHT) // 2 + self.offset_y.get()))
            before = before.crop((bx, by, bx + PHOTO_FRAME_WIDTH, by + PHOTO_FRAME_HEIGHT))
            split_px = int(PHOTO_FRAME_WIDTH * self._split_x_ratio)
            composite = img.copy()
            composite.paste(before.crop((0, 0, split_px, PHOTO_FRAME_HEIGHT)), (0, 0))
            display_base = composite
        else:
            display_base = img
            split_px = 0

        # Adapter à la taille réelle du canvas
        cw = max(100, self.photo_canvas.winfo_width())
        ch = max(100, self.photo_canvas.winfo_height())
        scale = min(cw / PHOTO_FRAME_WIDTH, ch / PHOTO_FRAME_HEIGHT)
        disp_w = max(1, int(PHOTO_FRAME_WIDTH * scale))
        disp_h = max(1, int(PHOTO_FRAME_HEIGHT * scale))
        self._photo_display_scale = scale
        self._photo_display_ox = (cw - disp_w) // 2
        self._photo_display_oy = (ch - disp_h) // 2

        display_img = display_base.resize((disp_w, disp_h), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(display_img)
        self.photo_canvas.image = tk_img
        self.photo_canvas.delete("all")
        self.photo_canvas.create_image(self._photo_display_ox, self._photo_display_oy,
                                       anchor="nw", image=tk_img)

        # ── Divider avant/après ────────────────────────────────────────────
        if self.split_compare:
            ox = self._photo_display_ox
            oy = self._photo_display_oy
            sx = ox + int(split_px * scale)
            self.photo_canvas.create_line(sx + 1, oy, sx + 1, oy + disp_h,
                                          fill="black", width=3)
            self.photo_canvas.create_line(sx, oy, sx, oy + disp_h,
                                          fill="white", width=2)
            self.photo_canvas.create_text(ox + 8, oy + 10, anchor="nw",
                                          text="AVANT", fill="white",
                                          font=("Segoe UI", 9, "bold"))
            self.photo_canvas.create_text(sx + 8, oy + 10, anchor="nw",
                                          text="APRÈS", fill="white",
                                          font=("Segoe UI", 9, "bold"))

        if self.show_guides.get():
            self.draw_face_guides()

    def get_face_guide_bounds(self):
        center_x = PHOTO_FRAME_WIDTH // 2
        center_y = PHOTO_FRAME_HEIGHT // 2
        face_height = int(PHOTO_FRAME_HEIGHT * GUIDE_FACE_HEIGHT_RATIO)
        face_width = int(face_height * GUIDE_FACE_ASPECT_RATIO)
        max_width = PHOTO_FRAME_WIDTH - 60
        face_width = min(face_width, max_width)
        face_x1 = center_x - face_width // 2
        face_y1 = center_y - face_height // 2 + GUIDE_FACE_CENTER_Y_OFFSET
        face_x2 = face_x1 + face_width
        face_y2 = face_y1 + face_height
        return face_x1, face_y1, face_x2, face_y2

    def draw_face_outline(self, x1, y1, x2, y2, pad_x=0, pad_y=0, **options):
        if "outline" in options and "fill" not in options:
            options["fill"] = options.pop("outline")
        x1 += pad_x
        y1 += pad_y
        x2 -= pad_x
        y2 -= pad_y
        width = x2 - x1
        height = y2 - y1
        points = []
        for px, py in FACE_OUTLINE_POINTS:
            points.extend((x1 + px * width, y1 + py * height))

        self.photo_canvas.create_line(
            *points,
            smooth=True,
            splinesteps=18,
            **options
        )

    def draw_face_guides(self):
        s  = getattr(self, '_photo_display_scale', 1.0)
        ox = getattr(self, '_photo_display_ox', 0)
        oy = getattr(self, '_photo_display_oy', 0)

        def sx(v): return ox + int(v * s)
        def sy(v): return oy + int(v * s)

        guide_margin_x      = 58
        guide_margin_top    = 38
        guide_margin_bottom = 56
        x1 = sx(guide_margin_x)
        y1 = sy(guide_margin_top)
        x2 = sx(PHOTO_FRAME_WIDTH  - guide_margin_x)
        y2 = sy(PHOTO_FRAME_HEIGHT - guide_margin_bottom)

        self.photo_canvas.create_rectangle(x1, y1, x2, y2, outline="#707070", width=1)

        center_x = sx(PHOTO_FRAME_WIDTH  // 2)
        center_y = sy(PHOTO_FRAME_HEIGHT // 2)

        self.photo_canvas.create_line(center_x, oy, center_x, oy + int(PHOTO_FRAME_HEIGHT * s),
                                      fill="#ffd400", width=1, dash=(4, 4))
        self.photo_canvas.create_line(ox, center_y, ox + int(PHOTO_FRAME_WIDTH * s), center_y,
                                      fill="#ffd400", width=1, dash=(4, 4))

        face_x1_r, face_y1_r, face_x2_r, face_y2_r = self.get_face_guide_bounds()
        face_x1 = sx(face_x1_r)
        face_y1 = sy(face_y1_r)
        face_x2 = sx(face_x2_r)
        face_y2 = sy(face_y2_r)

        inner_pad_x = int(16 * s)
        inner_pad_y = int(24 * s)

        self.draw_face_outline(face_x1, face_y1, face_x2, face_y2,
                               outline="red", width=max(1, int(3 * s)))
        self.draw_face_outline(face_x1, face_y1, face_x2, face_y2,
                               pad_x=inner_pad_x, pad_y=inner_pad_y,
                               outline="red", width=1, dash=(5, 3))

        eye_band_top    = sy(int(PHOTO_FRAME_HEIGHT * GUIDE_EYE_BAND_TOP_RATIO))
        eye_band_bottom = sy(int(PHOTO_FRAME_HEIGHT * GUIDE_EYE_BAND_BOTTOM_RATIO))
        self.photo_canvas.create_rectangle(x1, eye_band_top, x2, eye_band_bottom,
                                           fill="#9ed8f6", stipple="gray25", outline="")
        self.photo_canvas.create_line(x1, eye_band_top,    x2, eye_band_top,    fill="red", width=1)
        self.photo_canvas.create_line(x1, eye_band_bottom, x2, eye_band_bottom, fill="red", width=1)
        self.photo_canvas.create_line(x1, (eye_band_top + eye_band_bottom) // 2,
                                      x2, (eye_band_top + eye_band_bottom) // 2,
                                      fill="#ff8080", width=1, dash=(2, 3))

        self.photo_canvas.create_text(
            ox + 10,
            oy + int(PHOTO_FRAME_HEIGHT * s) - 12,
            anchor="sw",
            text="Aligner les yeux dans la bande bleue et centrer le visage",
            fill="#ffffff",
            font=("Arial", max(8, int(10 * s)), "bold")
        )

    def detect_face_data_ai(self, img=None):
        img = img if img is not None else self.original_img
        if mp is None or np is None or img is None:
            return None

        img_rgb = np.array(img)
        with suppress_native_stderr():
            face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )
            try:
                result = face_mesh.process(img_rgb)
            finally:
                face_mesh.close()

        if not result.multi_face_landmarks:
            return None

        landmarks = result.multi_face_landmarks[0].landmark
        img_w, img_h = img.size

        def point(index):
            landmark = landmarks[index]
            return (landmark.x * img_w, landmark.y * img_h)

        left_eye_points = [point(index) for index in (33, 133, 159, 145)]
        right_eye_points = [point(index) for index in (362, 263, 386, 374)]
        eye_centers = [
            (
                sum(pt[0] for pt in left_eye_points) / len(left_eye_points),
                sum(pt[1] for pt in left_eye_points) / len(left_eye_points)
            ),
            (
                sum(pt[0] for pt in right_eye_points) / len(right_eye_points),
                sum(pt[1] for pt in right_eye_points) / len(right_eye_points)
            )
        ]
        eye_centers = sorted(eye_centers, key=lambda pt: pt[0])

        forehead = point(10)
        chin = point(152)
        left_cheek = point(234)
        right_cheek = point(454)
        fit_points = [
            forehead,
            chin,
            left_cheek,
            right_cheek,
            point(127),
            point(356),
            point(172),
            point(397),
        ]
        all_points = [(landmark.x * img_w, landmark.y * img_h) for landmark in landmarks]
        min_x = min(pt[0] for pt in all_points)
        max_x = max(pt[0] for pt in all_points)
        min_y = min(pt[1] for pt in all_points)
        max_y = max(pt[1] for pt in all_points)

        landmark_face_height = max(1, chin[1] - forehead[1])
        face_x = int(max(0, min_x))
        face_y = int(max(0, min_y))
        face_w = int(min(img_w - face_x, max_x - min_x))
        face_h = int(min(img_h - face_y, max_y - min_y))

        return {
            "face": (face_x, face_y, max(1, face_w), max(1, face_h)),
            "eyes": eye_centers,
            "forehead": forehead,
            "chin": chin,
            "cheeks": (left_cheek, right_cheek),
            "fit_points": fit_points,
            "landmark_face_height": landmark_face_height,
            "source": "MediaPipe FaceMesh"
        }

    def detect_face_data_opencv(self, img=None):
        img = img if img is not None else self.original_img
        if cv2 is None or np is None or img is None:
            return None

        img_rgb = np.array(img)
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)

        face_cascade = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        eye_cascade_path = Path(cv2.data.haarcascades) / "haarcascade_eye_tree_eyeglasses.xml"
        if not eye_cascade_path.exists():
            eye_cascade_path = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
        eye_cascade = cv2.CascadeClassifier(str(eye_cascade_path))

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )
        if len(faces) == 0:
            return None

        face = max(faces, key=lambda item: item[2] * item[3])
        x, y, w, h = [int(v) for v in face]
        roi_gray = gray[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(18, 18)
        )

        eye_candidates = []
        for ex, ey, ew, eh in eyes:
            cx = ex + ew / 2
            cy = ey + eh / 2
            if cy < h * 0.18 or cy > h * 0.58:
                continue
            if cx < w * 0.12 or cx > w * 0.88:
                continue
            eye_candidates.append((x + cx, y + cy, ew, eh))

        eye_centers = []
        if len(eye_candidates) >= 2:
            best_pair = None
            best_score = None
            for idx, left in enumerate(eye_candidates):
                for right in eye_candidates[idx + 1:]:
                    left, right = sorted((left, right), key=lambda pt: pt[0])
                    span = right[0] - left[0]
                    vertical_gap = abs(right[1] - left[1])
                    avg_eye_y = ((left[1] + right[1]) / 2) - y

                    if span < w * 0.22 or span > w * 0.72:
                        continue
                    if vertical_gap > h * 0.12:
                        continue

                    span_score = abs((span / w) - 0.42)
                    y_score = abs((avg_eye_y / h) - 0.38)
                    level_score = vertical_gap / h
                    score = span_score + y_score + level_score * 2.0

                    if best_score is None or score < best_score:
                        best_score = score
                        best_pair = (left, right)
            if best_pair:
                eye_centers = [(best_pair[0][0], best_pair[0][1]), (best_pair[1][0], best_pair[1][1])]

        return {
            "face": (x, y, w, h),
            "eyes": eye_centers,
            "source": "OpenCV Haar"
        }

    def detect_face_data(self, img=None):
        detected = self.detect_face_data_ai(img)
        if detected:
            return detected
        return self.detect_face_data_opencv(img)

    def transform_point_for_render(self, point, scale, rotation, scaled_width, scaled_height):
        x = point[0] * scale
        y = point[1] * scale
        if abs(rotation) <= 0.01:
            return x, y, scaled_width, scaled_height

        angle = math.radians(rotation)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        center_x = scaled_width / 2
        center_y = scaled_height / 2
        rel_x = x - center_x
        rel_y = y - center_y

        rotated_x = rel_x * cos_a + rel_y * sin_a
        rotated_y = -rel_x * sin_a + rel_y * cos_a
        rotated_width = abs(scaled_width * cos_a) + abs(scaled_height * sin_a)
        rotated_height = abs(scaled_width * sin_a) + abs(scaled_height * cos_a)

        return (
            rotated_x + rotated_width / 2,
            rotated_y + rotated_height / 2,
            rotated_width,
            rotated_height
        )

    def transform_points_for_render(self, points, scale, rotation, scaled_width, scaled_height):
        return [
            self.transform_point_for_render(point, scale, rotation, scaled_width, scaled_height)[:2]
            for point in points
        ]

    def get_points_bbox(self, points):
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        return min(xs), min(ys), max(xs), max(ys)

    def expand_head_bbox(self, bbox):
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        return (
            x1 - width * AI_HEAD_SIDE_MARGIN_RATIO,
            y1 - height * AI_HEAD_TOP_MARGIN_RATIO,
            x2 + width * AI_HEAD_SIDE_MARGIN_RATIO,
            y2 + height * AI_HEAD_BOTTOM_MARGIN_RATIO
        )

    def _run_ants_checks(self, img):
        """Analyse ANTS : retourne liste de (label, passed, detail)."""
        if mp is None or np is None:
            return [("⚙ MediaPipe indisponible", False,
                     "Installez mediapipe pour la validation automatique.")]

        img_w, img_h = img.size
        img_rgb = np.array(img)

        with suppress_native_stderr():
            face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1,
                refine_landmarks=True, min_detection_confidence=0.4
            )
            try:
                result = face_mesh.process(img_rgb)
            finally:
                face_mesh.close()

        if not result or not result.multi_face_landmarks:
            return [("Visage non détecté", False,
                     "Aucun visage trouvé — vérifiez le cadrage.")]

        lm = result.multi_face_landmarks[0].landmark

        def pt(i):
            return (lm[i].x * img_w, lm[i].y * img_h)

        forehead     = pt(10)
        chin         = pt(152)
        left_cheek   = pt(234)
        right_cheek  = pt(454)
        nose_tip     = pt(1)
        upper_lip    = pt(13)
        lower_lip    = pt(14)
        left_corner  = pt(61)
        right_corner = pt(291)

        face_h  = max(1, chin[1] - forehead[1])
        face_cx = (left_cheek[0] + right_cheek[0]) / 2
        face_cy = (forehead[1]   + chin[1])         / 2

        # Seuils configurables
        smile_thr   = self._cfg.get("val_smile_thr",   0.008)
        mouth_thr   = self._cfg.get("val_mouth_thr",   0.04)
        ear_thr     = self._cfg.get("val_ear_thr",     0.14)
        frontal_thr = self._cfg.get("val_frontal_thr", 0.11)
        roll_thr    = self._cfg.get("val_roll_thr",    5.0)
        sharp_thr   = self._cfg.get("val_sharp_thr",   55.0)

        checks = []

        # ── 1. Visage détecté ─────────────────────────────────────────────
        checks.append(("Visage détecté", True, "1 visage détecté"))

        # ── 2. Expression neutre (sourire) ────────────────────────────────
        # Sourire = coins de bouche remontent au-dessus du centre des lèvres
        # smile_ratio > 0  → coins plus hauts que centre (sourire)
        # smile_ratio ≤ 0 → coins au niveau ou en dessous (neutre/vers le bas)
        mouth_center_y = (upper_lip[1] + lower_lip[1]) / 2
        corner_y_avg   = (left_corner[1] + right_corner[1]) / 2
        smile_ratio    = (mouth_center_y - corner_y_avg) / face_h
        smiling = smile_ratio > smile_thr
        checks.append((
            "Expression neutre",
            not smiling,
            "Sourire détecté" if smiling else "Neutre ✓"
        ))

        # ── 3. Bouche fermée ──────────────────────────────────────────────
        mouth_open_ratio = (lower_lip[1] - upper_lip[1]) / face_h
        mouth_closed = mouth_open_ratio < mouth_thr
        checks.append((
            "Bouche fermée",
            mouth_closed,
            f"Ouverture {mouth_open_ratio:.2%}" + (" — bouche ouverte" if not mouth_closed else "")
        ))

        # ── 4. Yeux ouverts (EAR) ─────────────────────────────────────────
        def ear(ti, bi, li, ri):
            v = abs(pt(bi)[1] - pt(ti)[1])
            h = max(1, abs(pt(ri)[0] - pt(li)[0]))
            return v / h
        ear_avg = (ear(159, 145, 33, 133) + ear(386, 374, 362, 263)) / 2
        eyes_open = ear_avg > ear_thr
        checks.append((
            "Yeux ouverts",
            eyes_open,
            f"EAR {ear_avg:.2f}" + (" — yeux fermés ou mi-clos" if not eyes_open else "")
        ))

        # ── 5. Regard de face ─────────────────────────────────────────────
        cheek_w = max(1, right_cheek[0] - left_cheek[0])
        nose_ratio = (nose_tip[0] - left_cheek[0]) / cheek_w
        frontal = abs(nose_ratio - 0.5) < frontal_thr
        checks.append((
            "Regard de face",
            frontal,
            f"Symétrie {nose_ratio:.2f}" + (" — visage tourné" if not frontal else "")
        ))

        # ── 6. Tête inclinée (roll) ───────────────────────────────────────
        left_eye_c  = pt(159)
        right_eye_c = pt(386)
        dx = right_eye_c[0] - left_eye_c[0]
        dy = right_eye_c[1] - left_eye_c[1]
        roll_deg = abs(math.degrees(math.atan2(dy, max(1, dx))))
        not_tilted = roll_deg < roll_thr
        checks.append((
            "Tête droite",
            not_tilted,
            f"Inclinaison {roll_deg:.1f}°" + (" — trop inclinée" if not not_tilted else "")
        ))

        # ── 7. Visage centré dans l'image ─────────────────────────────────
        cx_ratio = face_cx / img_w
        cy_ratio = face_cy / img_h
        centered = 0.32 < cx_ratio < 0.68 and 0.18 < cy_ratio < 0.72
        checks.append((
            "Visage centré",
            centered,
            f"Position ({cx_ratio:.0%}, {cy_ratio:.0%})" + (" — décentré" if not centered else "")
        ))

        # ── 8. Photo nette ────────────────────────────────────────────────
        if cv2 is not None:
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            x1 = max(0, int(left_cheek[0]));  y1 = max(0, int(forehead[1]))
            x2 = min(img_w, int(right_cheek[0])); y2 = min(img_h, int(chin[1]))
            if x2 > x1 and y2 > y1:
                lap = cv2.Laplacian(gray[y1:y2, x1:x2], cv2.CV_64F).var()
            else:
                lap = 999
            sharp = lap > sharp_thr
            checks.append((
                "Photo nette",
                sharp,
                f"Netteté {lap:.0f}" + (" — image floue" if not sharp else "")
            ))

        # ── 9. Fond neutre ────────────────────────────────────────────────
        if self.bg_removed and self.original_img is not None:
            # Utilise l'image pleine résolution (pas le preview cropé/zoomé)
            # Les coins de original_img sont garantis être du fond après détourage
            ref = self.original_img
            rw, rh = ref.size
            m = max(8, min(rw, rh) // 25)   # marge adaptative ~4 % de la petite dimension

            # 10 points répartis sur les bords haut, bas, gauche, droite + coins
            sample_pts = [
                (m, m), (rw - m, m), (m, rh - m), (rw - m, rh - m),  # 4 coins
                (rw // 2, m), (rw // 2, m * 2),                        # haut centre
                (m, rh // 3), (rw - m, rh // 3),                       # flancs (au-dessus visage)
                (rw // 4, m), (3 * rw // 4, m),                        # haut quarts
            ]
            pixels = []
            for px, py in sample_pts:
                px = max(0, min(rw - 1, px))
                py = max(0, min(rh - 1, py))
                pix = ref.getpixel((px, py))
                pixels.append(pix[:3])

            avg_r = sum(p[0] for p in pixels) / len(pixels)
            avg_g = sum(p[1] for p in pixels) / len(pixels)
            avg_b = sum(p[2] for p in pixels) / len(pixels)

            # Vérifier uniformité : écart-type max parmi les canaux < 30
            def _std(vals, avg):
                return (sum((v - avg) ** 2 for v in vals) / len(vals)) ** 0.5
            std_r = _std([p[0] for p in pixels], avg_r)
            std_g = _std([p[1] for p in pixels], avg_g)
            std_b = _std([p[2] for p in pixels], avg_b)
            uniform = max(std_r, std_g, std_b) < 30   # fond uni

            # Vérifier neutralité ANTS : fond clair non saturé
            neutral = (abs(avg_r - avg_g) < 30 and abs(avg_g - avg_b) < 30
                       and avg_r > 150)

            neutral_bg = uniform and neutral
            if not uniform:
                detail_suffix = " — fond non uniforme"
            elif not neutral:
                detail_suffix = " — fond coloré ou trop sombre"
            else:
                detail_suffix = ""
            checks.append((
                "Fond neutre",
                neutral_bg,
                f"Fond RVB ({avg_r:.0f}, {avg_g:.0f}, {avg_b:.0f})" + detail_suffix
            ))

        return checks

    def validate_photo(self):
        if self.preview_img is None:
            messagebox.showerror("Erreur", "Aucune photo cadrée à valider.")
            return

        self.validate_photo_button.config(state="disabled")
        prog, _, pbar = self.show_progress("Validation ANTS", "Analyse en cours…")
        img_snap = self.preview_img.copy()

        def _work():
            try:
                checks = self._run_ants_checks(img_snap)
            except Exception as exc:
                checks = [("Erreur analyse", False, str(exc))]
            self.root.after(0, lambda: self._show_validation_dialog(prog, pbar, checks))

        threading.Thread(target=_work, daemon=True).start()

    def _show_validation_dialog(self, prog, pbar, checks):
        self.close_progress(prog, pbar)
        self.validate_photo_button.config(state="normal")

        C = self._C
        passed  = sum(1 for _, ok, _ in checks if ok)
        total   = len(checks)
        all_ok  = passed == total

        win = tk.Toplevel(self.root)
        win.title("Validation ANTS")
        win.configure(bg=C["panel"])
        win.resizable(False, False)
        win.grab_set()
        w, h = 460, 80 + total * 46 + 110
        x = self.root.winfo_rootx() + (self.root.winfo_width()  - w) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2
        win.geometry(f"{w}x{h}+{x}+{y}")

        # ── En-tête ───────────────────────────────────────────────────────
        hdr_bg = "#16a34a" if all_ok else ("#dc2626" if passed < total // 2 else "#d97706")
        tk.Frame(win, bg=hdr_bg, height=6).pack(fill="x")
        tk.Label(win, text="Contrôle conformité ANTS",
                 bg=C["panel"], fg=C["text"],
                 font=("Arial", 13, "bold")).pack(pady=(14, 2))
        score_txt = f"{passed}/{total} critères validés"
        score_fg  = "#16a34a" if all_ok else ("#dc2626" if passed < total // 2 else "#d97706")
        tk.Label(win, text=score_txt, bg=C["panel"], fg=score_fg,
                 font=("Arial", 10, "bold")).pack(pady=(0, 10))

        # ── Liste des critères ────────────────────────────────────────────
        body = tk.Frame(win, bg=C["panel"])
        body.pack(fill="x", padx=20)

        for label, ok, detail in checks:
            row = tk.Frame(body, bg="#f8fafc" if ok else "#fff5f5",
                           highlightbackground="#e2e8f0", highlightthickness=1)
            row.pack(fill="x", pady=2, ipady=4)

            icon_bg = "#16a34a" if ok else "#dc2626"
            icon_ch = "✓" if ok else "✗"
            tk.Label(row, text=icon_ch, bg=icon_bg, fg="white",
                     font=("Arial", 11, "bold"), width=3).pack(side="left")

            tk.Label(row, text=label, bg=row["bg"], fg=C["text"],
                     font=("Arial", 10, "bold"), anchor="w", width=20
                     ).pack(side="left", padx=(8, 4))
            tk.Label(row, text=detail, bg=row["bg"], fg=C["muted"],
                     font=("Arial", 9), anchor="w"
                     ).pack(side="left", fill="x", expand=True)

        # ── Boutons ───────────────────────────────────────────────────────
        tk.Frame(win, bg=C["border"], height=1).pack(fill="x", padx=20, pady=(12, 0))
        btn_bar = tk.Frame(win, bg=C["panel"])
        btn_bar.pack(fill="x", padx=20, pady=10)

        def _confirm():
            win.grab_release(); win.destroy()
            self._do_validate()

        tk.Button(btn_bar, text="Annuler",
                  bg="#e5e7eb", fg=C["text"], font=("Arial", 10),
                  relief="flat", padx=14, pady=6,
                  command=lambda: [win.grab_release(), win.destroy()]
                  ).pack(side="left")

        if not all_ok:
            tk.Button(btn_bar, text="Forcer la validation ⚠",
                      bg="#d97706", fg="white", font=("Arial", 10),
                      relief="flat", padx=14, pady=6,
                      command=_confirm).pack(side="right", padx=(8, 0))
        tk.Button(btn_bar,
                  text="✓  Valider" if all_ok else "✓  Valider (tout conforme)",
                  bg="#16a34a", fg="white", font=("Arial", 10, "bold"),
                  relief="flat", padx=14, pady=6,
                  state="normal" if all_ok else "disabled",
                  command=_confirm).pack(side="right")

    def _do_validate(self):
        self.photo_validated = True
        if not self.signature_section.winfo_ismapped():
            self.signature_section.pack(fill="x", before=self.send_button)
        self.send_button.config(state="normal")
        self.layout_button.config(state="disabled")
        self.phone_button.config(state="disabled")
        self.log("Photo validée ANTS. Étape suivante : signature client.")
        self._refresh_step3_layout()

    def auto_align_photo(self, show_errors=True, on_success=None):
        if self.original_img is None:
            if show_errors:
                messagebox.showerror("Erreur", "Choisis d'abord une photo.")
            return

        if not self.bg_removed:
            if show_errors:
                messagebox.showwarning("Workflow", "Enleve d'abord le fond et applique le fond gris.")
            return

        if mp is None and cv2 is None:
            if show_errors:
                messagebox.showerror("Erreur", "MediaPipe/OpenCV ne sont pas disponibles pour l'auto cadrage.")
            return

        img_snapshot = self.original_img.copy()
        face_guide_bounds = self.get_face_guide_bounds()

        progress_window, message_var, progress_bar = self.show_progress(
            "Cadrage IA", "Detection du visage..."
        )
        self.auto_button.config(state="disabled")

        def _work():
            result = None
            error = None
            ignored_angle_msg = None
            try:
                detected = self.detect_face_data(img_snapshot)
                if not detected:
                    raise RuntimeError("Aucun visage detecte automatiquement.")

                face_x, face_y, face_w, face_h = detected["face"]
                eyes = detected["eyes"]
                source = detected.get("source", "detection")

                rotation = 0.0
                eyes_center = None
                if len(eyes) >= 2:
                    left_eye, right_eye = eyes[0], eyes[1]
                    dx = right_eye[0] - left_eye[0]
                    dy = right_eye[1] - left_eye[1]
                    if abs(dx) > 1:
                        angle = math.degrees(math.atan2(dy, dx))
                        if abs(angle) <= 12.0:
                            rotation = max(-12.0, min(12.0, angle))
                        else:
                            ignored_angle_msg = f"Rotation ignoree: angle yeux peu fiable ({angle:.1f} deg)."
                    eyes_center = (
                        (left_eye[0] + right_eye[0]) / 2,
                        (left_eye[1] + right_eye[1]) / 2
                    )

                guide_x1, guide_y1, guide_x2, guide_y2 = face_guide_bounds
                face_guide_width = guide_x2 - guide_x1
                face_guide_height = guide_y2 - guide_y1

                base_ratio = max(PHOTO_FRAME_WIDTH / img_snapshot.width, PHOTO_FRAME_HEIGHT / img_snapshot.height)

                if detected.get("fit_points"):
                    base_scaled_width = img_snapshot.width * base_ratio
                    base_scaled_height = img_snapshot.height * base_ratio
                    fit_points_at_base = self.transform_points_for_render(
                        detected["fit_points"], base_ratio, rotation, base_scaled_width, base_scaled_height
                    )
                    head_x1, head_y1, head_x2, head_y2 = self.expand_head_bbox(self.get_points_bbox(fit_points_at_base))
                    head_width = max(1, head_x2 - head_x1)
                    head_height = max(1, head_y2 - head_y1)
                    height_zoom = (face_guide_height * AI_HEAD_GUIDE_HEIGHT_RATIO) / head_height
                    width_zoom = (face_guide_width * AI_HEAD_GUIDE_WIDTH_RATIO) / head_width
                    zoom = min(height_zoom, width_zoom)
                    zoom = max(0.5, min(AI_ZOOM_MAX, zoom))
                else:
                    face_target_height = face_guide_height * AUTO_FACE_TARGET_RATIO
                    zoom = face_target_height / max(1, face_h * base_ratio)
                    zoom = max(0.5, min(AUTO_ZOOM_MAX, zoom))

                scaled_width = img_snapshot.width * base_ratio * zoom
                scaled_height = img_snapshot.height * base_ratio * zoom
                _, _, rendered_width, rendered_height = self.transform_point_for_render(
                    (0, 0), base_ratio * zoom, rotation, scaled_width, scaled_height
                )
                center_crop_x = max(0, (rendered_width - PHOTO_FRAME_WIDTH) / 2)
                center_crop_y = max(0, (rendered_height - PHOTO_FRAME_HEIGHT) / 2)

                target_face_center_x = (guide_x1 + guide_x2) / 2
                target_face_center_y = (guide_y1 + guide_y2) / 2
                eye_band_top = PHOTO_FRAME_HEIGHT * GUIDE_EYE_BAND_TOP_RATIO
                eye_band_bottom = PHOTO_FRAME_HEIGHT * GUIDE_EYE_BAND_BOTTOM_RATIO
                target_eye_y = (eye_band_top + eye_band_bottom) / 2

                if detected.get("fit_points"):
                    transformed_fit_points = self.transform_points_for_render(
                        detected["fit_points"], base_ratio * zoom, rotation, scaled_width, scaled_height
                    )
                    head_x1, head_y1, head_x2, head_y2 = self.expand_head_bbox(self.get_points_bbox(transformed_fit_points))
                    head_center_x = (head_x1 + head_x2) / 2
                    head_center_y = (head_y1 + head_y2) / 2
                    target_center_x = target_face_center_x
                    target_center_y = target_face_center_y
                    source_center_x = head_center_x
                    source_center_y = head_center_y

                    if eyes_center is not None:
                        transformed_eye = self.transform_point_for_render(
                            eyes_center, base_ratio * zoom, rotation, scaled_width, scaled_height
                        )
                        eye_offset_y = transformed_eye[1] - target_eye_y - center_crop_y
                        head_offset_y = head_center_y - target_face_center_y - center_crop_y
                        offset_y_candidate = int(round((eye_offset_y * 0.6) + (head_offset_y * 0.4)))
                        displayed_top = head_y1 - center_crop_y - offset_y_candidate
                        displayed_bottom = head_y2 - center_crop_y - offset_y_candidate
                        margin_y = 8
                        if displayed_top < guide_y1 + margin_y:
                            offset_y_candidate += int(round(displayed_top - (guide_y1 + margin_y)))
                        if displayed_bottom > guide_y2 - margin_y:
                            offset_y_candidate += int(round(displayed_bottom - (guide_y2 - margin_y)))
                        source_center_y = target_face_center_y + center_crop_y + offset_y_candidate
                elif eyes_center is not None:
                    transformed_eye = self.transform_point_for_render(
                        eyes_center, base_ratio * zoom, rotation, scaled_width, scaled_height
                    )
                    source_center_x = transformed_eye[0]
                    source_center_y = transformed_eye[1]
                    target_center_x = target_face_center_x
                    target_center_y = target_eye_y
                else:
                    transformed_face = self.transform_point_for_render(
                        (face_x + face_w / 2, face_y + face_h / 2),
                        base_ratio * zoom, rotation, scaled_width, scaled_height
                    )
                    source_center_x = transformed_face[0]
                    source_center_y = transformed_face[1]
                    target_center_x = target_face_center_x
                    target_center_y = target_face_center_y

                offset_x = int(round((source_center_x - target_center_x) - center_crop_x))
                offset_y = int(round((source_center_y - target_center_y) - center_crop_y))

                result = (zoom, rotation, offset_x, offset_y, eyes_center, source)
            except Exception as exc:
                error = exc
            self.root.after(0, lambda: self._finish_auto_align(
                progress_window, progress_bar, result, error, ignored_angle_msg, show_errors, on_success
            ))

        threading.Thread(target=_work, daemon=True).start()

    def _finish_auto_align(self, progress_window, progress_bar, result, error, ignored_angle_msg,
                            show_errors, on_success):
        self.close_progress(progress_window, progress_bar)
        self.auto_button.config(state="normal")
        if error is not None:
            self.log(f"Auto cadrage impossible : {error}")
            if show_errors:
                messagebox.showwarning("Auto cadrage", str(error))
            return

        zoom, rotation, offset_x, offset_y, eyes_center, source = result
        if ignored_angle_msg:
            self.log(ignored_angle_msg)
        self.rotation.set(round(rotation, 1))
        self.zoom.set(round(zoom, 2))
        self.offset_x.set(max(-300, min(300, offset_x)))
        self.offset_y.set(max(-300, min(300, offset_y)))
        self.render_photo()
        self.photo_validated = False
        self.validate_photo_button.config(state="normal")
        self.send_button.config(state="disabled")
        self.layout_button.config(state="disabled")
        self.phone_button.config(state="disabled")
        self.signature_section.pack_forget()
        if eyes_center is not None:
            self.log(f"Auto cadrage IA zone rouge ({source}). Zoom {zoom:.2f}, rotation {rotation:.1f} deg.")
        else:
            self.log(f"Auto cadrage applique ({source}), sans yeux fiables. Zoom {zoom:.2f}.")
        self.log("Etape 4: ajuste si besoin, puis valide la photo.")
        if on_success is not None:
            on_success()

    def start_photo_drag(self, event):
        if self.original_img is None:
            return
        if self.split_compare:
            self._split_dragging = True
            return
        self.drag_origin = (event.x, event.y)

    def drag_photo(self, event):
        if self.split_compare and self._split_dragging:
            total_w = PHOTO_FRAME_WIDTH * self._photo_display_scale
            ratio = (event.x - self._photo_display_ox) / max(1.0, total_w)
            self._split_x_ratio = max(0.02, min(0.98, ratio))
            self.render_photo()
            return
        if self.drag_origin is None:
            return
        dx = event.x - self.drag_origin[0]
        dy = event.y - self.drag_origin[1]
        self.drag_origin = (event.x, event.y)
        s = max(0.01, self._photo_display_scale)
        self.offset_x.set(self.offset_x.get() - int(dx / s))
        self.offset_y.set(self.offset_y.get() - int(dy / s))
        self.render_photo()

    def stop_photo_drag(self, _event):
        if self.split_compare:
            self._split_dragging = False
            return
        self.drag_origin = None

    def handle_mousewheel(self, event):
        if self.original_img is None:
            return
        step = 0.05 if event.delta > 0 else -0.05
        new_zoom = min(2.5, max(0.5, self.zoom.get() + step))
        self.zoom.set(round(new_zoom, 2))
        self.render_photo()

    def start_signature(self, event):
        self.last_x = event.x
        self.last_y = event.y
        self.current_signature_stroke = [(event.x, event.y)]
        self.signature_strokes.append(self.current_signature_stroke)

    def draw_signature(self, event):
        if self.last_x is not None and self.last_y is not None:
            self.sig_canvas.create_line(
                self.last_x,
                self.last_y,
                event.x,
                event.y,
                width=3,
                fill="black",
                capstyle=tk.ROUND
            )
            if self.current_signature_stroke is not None:
                self.current_signature_stroke.append((event.x, event.y))
        self.last_x = event.x
        self.last_y = event.y

    def reset_draw(self):
        self.last_x = None
        self.last_y = None
        self.current_signature_stroke = None

    def open_signature_popup(self):
        C, F, F_BOLD, F_SM = self._C, self._F, self._F_BOLD, self._F_SM
        pw, ph = 760, 360
        popup = tk.Toplevel(self.root)
        popup.title("Signature")
        popup.transient(self.root)
        popup.grab_set()
        popup.resizable(False, False)
        popup.configure(bg=C["panel"])
        rx = self.root.winfo_x() + (self.root.winfo_width()  - pw) // 2
        ry = self.root.winfo_y() + (self.root.winfo_height() - ph) // 2
        popup.geometry(f"{pw}x{ph}+{rx}+{ry}")

        tk.Label(popup, text="Signez dans la zone ci-dessous",
                 font=F_BOLD, bg=C["panel"], fg=C["text"]).pack(pady=(16, 8))

        pop_canvas = tk.Canvas(popup, width=720, height=240, bg="white",
                               highlightthickness=1, highlightbackground=C["border"])
        pop_canvas.pack(padx=20)

        # Recopier les traits existants s'il y en a
        popup_strokes = [list(s) for s in self.signature_strokes]
        def _redraw():
            pop_canvas.delete("all")
            for stroke in popup_strokes:
                if len(stroke) == 1:
                    x, y = stroke[0]
                    pop_canvas.create_oval(x-2, y-2, x+2, y+2, fill="black", outline="")
                elif len(stroke) > 1:
                    coords = [c for pt in stroke for c in pt]
                    pop_canvas.create_line(coords, width=4, fill="black",
                                           capstyle=tk.ROUND, joinstyle=tk.ROUND, smooth=True)
        _redraw()

        last = [None, None]
        def _start(e):
            last[0], last[1] = e.x, e.y
            popup_strokes.append([(e.x, e.y)])
        def _draw(e):
            if last[0] is not None:
                pop_canvas.create_line(last[0], last[1], e.x, e.y,
                                       width=4, fill="black", capstyle=tk.ROUND)
                if popup_strokes:
                    popup_strokes[-1].append((e.x, e.y))
            last[0], last[1] = e.x, e.y
        def _end(e): last[0], last[1] = None, None

        pop_canvas.bind("<ButtonPress-1>", _start)
        pop_canvas.bind("<B1-Motion>",     _draw)
        pop_canvas.bind("<ButtonRelease-1>", _end)

        def _clear():
            popup_strokes.clear()
            pop_canvas.delete("all")

        def _validate():
            self.signature_strokes = [list(s) for s in popup_strokes]
            self.current_signature_stroke = None
            self.sig_canvas.config(width=720, height=240)
            # Mettre à jour l'aperçu
            if self._sig_preview_label and self._sig_preview_label.winfo_exists():
                try:
                    preview_img = self.get_signature_image()
                    preview_img.thumbnail((340, 80))
                    tk_img = ImageTk.PhotoImage(preview_img)
                    self._sig_preview_label.configure(image=tk_img, text="")
                    self._sig_preview_label.image = tk_img
                except Exception:
                    self._sig_preview_label.configure(image="", text="Signature enregistree")
            self._refresh_step3_layout()
            popup.destroy()

        btn_f = tk.Frame(popup, bg=C["panel"])
        btn_f.pack(fill="x", padx=20, pady=12)
        tk.Button(btn_f, text="Effacer", command=_clear,
                  bg=C["border"], fg=C["text"], font=F_BOLD, relief="flat",
                  activebackground=C["trough"], cursor="hand2",
                  padx=18, pady=6).pack(side="left")
        tk.Button(btn_f, text="Valider la signature", command=_validate,
                  bg=C["accent"], fg="white", font=F_BOLD, relief="flat",
                  activebackground="#1d4ed8", cursor="hand2",
                  padx=18, pady=6).pack(side="right")

    def clear_signature(self):
        self.signature_strokes = []
        self.current_signature_stroke = None
        self.reset_draw()
        if self._sig_preview_label and self._sig_preview_label.winfo_exists():
            self._sig_preview_label.configure(image="", text="Aucune signature")

    def get_signature_image(self):
        width = max(1, int(self.sig_canvas.cget("width")))
        height = max(1, int(self.sig_canvas.cget("height")))
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)

        for stroke in self.signature_strokes:
            if len(stroke) == 1:
                x, y = stroke[0]
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="black")
            elif len(stroke) > 1:
                draw.line(stroke, fill="black", width=6, joint="curve")

        gray = img.convert("L")
        bbox = gray.point(lambda p: 255 if p < 245 else 0).getbbox()
        if bbox:
            img = img.crop(bbox)
        return img

    def save_signature(self, out_path):
        signature = self.fit_image(
            self.get_signature_image(),
            SIGNATURE_EXPORT_WIDTH,
            SIGNATURE_EXPORT_HEIGHT
        )
        signature.save(out_path, "JPEG", quality=95)

    def get_font(self, size, bold=False):
        candidates = [
            "arialbd.ttf" if bold else "arial.ttf",
            "seguisb.ttf" if bold else "segoeui.ttf",
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        ]
        for name in candidates:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    def create_qr_image(self, payload, size=180):
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=10,
            border=2
        )
        qr.add_data(payload)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        if img.size != (size, size):
            img = img.resize((size, size), Image.NEAREST)
        return img

    def fit_image(self, image, width, height):
        img = image.copy()
        ratio = min(width / img.width, height / img.height)
        resized = img.resize(
            (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
            Image.LANCZOS
        )
        frame = Image.new("RGB", (width, height), "white")
        offset_x = (width - resized.width) // 2
        offset_y = (height - resized.height) // 2
        frame.paste(resized, (offset_x, offset_y))
        return frame

    def paste_overlay(self, layout):
        if self.overlay_img is None:
            return layout

        overlay = self.overlay_img.copy()
        if overlay.size != layout.size:
            overlay = overlay.resize(layout.size, Image.LANCZOS)

        base = layout.convert("RGBA")
        base.alpha_composite(overlay, dest=(0, 0))
        return base.convert("RGB")

    def get_local_ip(self):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            sock.close()
            return ip
        except OSError:
            return "127.0.0.1"

    def ensure_phone_share_server(self):
        if self.phone_share_server is not None:
            return

        app = self

        class PhoneShareHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.rstrip("/") == "/capture":
                    html = app.get_phone_capture_html().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return

                requested = unquote(self.path.lstrip("/"))
                if app.last_layout_path is None or requested != app.last_layout_path.name:
                    self.send_error(404)
                    return

                try:
                    data = app.last_layout_path.read_bytes()
                except OSError:
                    self.send_error(404)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Disposition", f'attachment; filename="{app.last_layout_path.name}"')
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                if self.path.rstrip("/") != "/upload":
                    self.send_error(404)
                    return

                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = self.rfile.read(length)
                    data = json.loads(payload.decode("utf-8"))
                    image_data = data.get("image", "")
                    if "," in image_data:
                        image_data = image_data.split(",", 1)[1]
                    raw = base64.b64decode(image_data)
                    image = Image.open(BytesIO(raw)).convert("RGB")
                    label = f"telephone_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    app.root.after(0, lambda: app.load_source_image(image, label))
                    response = b'{"ok": true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(response)))
                    self.end_headers()
                    self.wfile.write(response)
                except Exception as exc:
                    response = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(response)))
                    self.end_headers()
                    self.wfile.write(response)

            def log_message(self, _format, *_args):
                return

        self.phone_share_server = ThreadingHTTPServer(("", PHONE_SHARE_PORT), PhoneShareHandler)
        self.phone_share_thread = threading.Thread(
            target=self.phone_share_server.serve_forever,
            daemon=True
        )
        self.phone_share_thread.start()
        self.log(f"Serveur telephone actif sur le port {PHONE_SHARE_PORT}.")

    def get_phone_capture_html(self):
        # Embed ANTS guide image as base64 if available
        guide_b64 = ""
        guide_path = self._find_guide_path()
        if guide_path is not None:
            try:
                raw = guide_path.read_bytes()
                mime = "image/png" if guide_path.suffix.lower() == ".png" else "image/jpeg"
                guide_b64 = f"data:{mime};base64,{base64.b64encode(raw).decode()}"
            except Exception:
                guide_b64 = ""

        if guide_b64:
            guide_section = f"""
    <!-- ANTS guide image -->
    <div class="guide-img-card">
      <div class="guide-img-header">
        <span class="guide-img-badge">&#10003; ANTS 2024</span>
        <h2>Conditions photo officielle</h2>
        <p>Lisez attentivement avant de prendre la photo.</p>
      </div>
      <img src="{guide_b64}" alt="Conditions photo ANTS" class="guide-img">
    </div>"""
            guide_img_css = """
    .guide-img-card{background:white;border-radius:12px;overflow:hidden;margin-bottom:16px;
                    box-shadow:0 2px 10px rgba(0,0,0,.10)}
    .guide-img-header{background:#1e3a8a;color:white;padding:14px 16px}
    .guide-img-header h2{font-size:16px;font-weight:700;margin:4px 0 2px}
    .guide-img-header p{font-size:12px;opacity:.85;margin:0}
    .guide-img-badge{display:inline-block;background:#22c55e;color:white;font-size:11px;
                     font-weight:700;padding:2px 8px;border-radius:20px;margin-bottom:4px}
    .guide-img{width:100%;display:block}"""
        else:
            guide_section = """
    <!-- ANTS guidelines (text fallback) -->
    <div class="guide-card">
      <h2>Conditions obligatoires</h2>
      <div class="guide-grid">
        <div class="guide-item"><div class="dot">1</div>
          <div class="gt"><strong>Fond clair uni</strong><span>Blanc ou gris clair</span></div></div>
        <div class="guide-item"><div class="dot">2</div>
          <div class="gt"><strong>Visage de face</strong><span>Regard vers l objectif</span></div></div>
        <div class="guide-item"><div class="dot">3</div>
          <div class="gt"><strong>Expression neutre</strong><span>Bouche fermee</span></div></div>
        <div class="guide-item"><div class="dot">4</div>
          <div class="gt"><strong>Sans lunettes</strong><span>Vue et soleil</span></div></div>
        <div class="guide-item"><div class="dot">5</div>
          <div class="gt"><strong>Tete nue</strong><span>Sauf motif religieux</span></div></div>
        <div class="guide-item"><div class="dot">6</div>
          <div class="gt"><strong>Bonne lumiere</strong><span>Pas d ombre</span></div></div>
      </div>
    </div>"""
            guide_img_css = """
    .guide-card{background:white;border-radius:12px;padding:16px;margin-bottom:16px;
                box-shadow:0 2px 8px rgba(0,0,0,.08);border-left:4px solid #2563eb}
    .guide-card h2{font-size:15px;color:#2563eb;margin-bottom:10px;font-weight:700}
    .guide-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px}
    .guide-item{display:flex;align-items:flex-start;gap:7px;background:#f8fafc;
                border-radius:8px;padding:8px 10px}
    .guide-item .dot{width:22px;height:22px;border-radius:50%;background:#22c55e;
                     color:white;font-size:11px;font-weight:700;display:flex;
                     align-items:center;justify-content:center;flex-shrink:0;margin-top:1px}
    .guide-item .gt strong{display:block;font-size:12px;color:#1e2a38}
    .guide-item .gt span{color:#7a8a9a;font-size:11px}"""

        return f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
  <title>ePhoto ANTS — Prise de vue</title>
  <style>
    *{{box-sizing:border-box;margin:0;padding:0}}
    body{{font-family:'Segoe UI',Arial,sans-serif;background:#f4f6f9;color:#1e2a38;min-height:100vh}}
    header{{background:#2563eb;color:white;padding:14px 20px;display:flex;align-items:center;gap:12px}}
    header h1{{font-size:20px;font-weight:700}}
    header span{{font-size:13px;opacity:.85}}
    .container{{max-width:520px;margin:0 auto;padding:16px}}
    {guide_img_css}

    .capture-card{{background:white;border-radius:12px;padding:20px;margin-bottom:16px;
                  box-shadow:0 2px 8px rgba(0,0,0,.08)}}
    .capture-card h2{{font-size:15px;font-weight:700;margin-bottom:14px;color:#1e2a38}}

    .preview-box{{width:100%;aspect-ratio:3/4;background:#e2e8f0;border-radius:10px;
                 overflow:hidden;margin-bottom:14px;display:flex;align-items:center;
                 justify-content:center;position:relative}}
    .preview-box img{{width:100%;height:100%;object-fit:cover;display:none}}
    .preview-box .placeholder{{color:#94a3b8;font-size:14px;text-align:center;padding:20px}}
    .preview-box .overlay-guide{{position:absolute;top:0;left:0;width:100%;height:100%;
                                 pointer-events:none}}

    label.photo-btn{{display:block;background:#2563eb;color:white;text-align:center;
                    padding:14px;border-radius:10px;font-size:16px;font-weight:700;
                    cursor:pointer;margin-bottom:10px;transition:background .2s}}
    label.photo-btn:active{{background:#1d4ed8}}
    input[type=file]{{display:none}}

    button.send-btn{{width:100%;background:#16a34a;color:white;border:0;border-radius:10px;
                    padding:14px;font-size:16px;font-weight:700;cursor:pointer;
                    transition:background .2s;display:none}}
    button.send-btn:active{{background:#15803d}}
    button.send-btn:disabled{{background:#94a3b8;cursor:default}}

    .status-box{{border-radius:8px;padding:12px 14px;font-size:14px;font-weight:600;
                margin-top:10px;text-align:center;display:none}}
    .status-box.info{{background:#dbeafe;color:#1d4ed8}}
    .status-box.success{{background:#dcfce7;color:#15803d}}
    .status-box.error{{background:#fee2e2;color:#dc2626}}

    .tip{{font-size:12px;color:#94a3b8;text-align:center;margin-top:8px}}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>ePhoto ANTS</h1>
      <span>Prise de vue biometrique</span>
    </div>
  </header>

  <div class="container">
    {guide_section}

    <!-- Capture -->
    <div class="capture-card">
      <h2>Prenez la photo</h2>

      <div class="preview-box" id="previewBox">
        <div class="placeholder" id="placeholder">Aucune photo<br>selectionnee</div>
        <img id="preview" alt="Apercu">
        <svg class="overlay-guide" id="faceGuide" style="display:none"
             viewBox="0 0 300 400" preserveAspectRatio="none">
          <ellipse cx="150" cy="160" rx="80" ry="110"
                   fill="none" stroke="rgba(37,99,235,.5)" stroke-width="2" stroke-dasharray="6 4"/>
          <line x1="150" y1="50" x2="150" y2="270"
                stroke="rgba(37,99,235,.3)" stroke-width="1" stroke-dasharray="4 3"/>
          <rect x="60" y="145" width="180" height="32"
                fill="rgba(37,99,235,.08)" stroke="rgba(37,99,235,.4)" stroke-width="1"/>
        </svg>
      </div>

      <label class="photo-btn" for="fileInput">
        Prendre / Choisir une photo
      </label>
      <input type="file" id="fileInput" accept="image/*" capture="environment">

      <button class="send-btn" id="sendBtn">
        Envoyer vers l application
      </button>

      <div class="status-box" id="statusBox"></div>
      <p class="tip">Le telephone doit etre sur le meme reseau Wi-Fi que le PC.</p>
    </div>

  </div>

  <script>
    const fileInput = document.getElementById('fileInput');
    const preview   = document.getElementById('preview');
    const placeholder = document.getElementById('placeholder');
    const faceGuide = document.getElementById('faceGuide');
    const sendBtn   = document.getElementById('sendBtn');
    const statusBox = document.getElementById('statusBox');
    let dataUrl = null;

    fileInput.addEventListener('change', () => {{
      const file = fileInput.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = e => {{
        dataUrl = e.target.result;
        preview.src = dataUrl;
        preview.style.display = 'block';
        placeholder.style.display = 'none';
        faceGuide.style.display = 'block';
        sendBtn.style.display = 'block';
        sendBtn.disabled = false;
        showStatus('Photo prete. Verifiez les conditions puis envoyez.', 'info');
      }};
      reader.readAsDataURL(file);
    }});

    sendBtn.addEventListener('click', async () => {{
      if (!dataUrl) return;
      sendBtn.disabled = true;
      showStatus('Envoi en cours...', 'info');
      try {{
        const res = await fetch('/upload', {{
          method: 'POST',
          headers: {{'Content-Type': 'application/json'}},
          body: JSON.stringify({{image: dataUrl}})
        }});
        if (!res.ok) throw new Error(await res.text());
        showStatus('Photo envoyee avec succes. Vous pouvez revenir sur le PC.', 'success');
        sendBtn.style.display = 'none';
      }} catch (err) {{
        showStatus('Erreur : ' + err.message, 'error');
        sendBtn.disabled = false;
      }}
    }});

    function showStatus(msg, type) {{
      statusBox.textContent = msg;
      statusBox.className = 'status-box ' + type;
      statusBox.style.display = 'block';
    }}
  </script>
</body>
</html>"""

    def show_phone_capture(self):
        try:
            self.ensure_phone_share_server()
        except OSError as exc:
            messagebox.showerror("Telephone", f"Impossible de demarrer la prise de vue telephone : {exc}")
            return

        C, F, F_BOLD, F_SM = self._C, self._F, self._F_BOLD, self._F_SM
        url = f"http://{self.get_local_ip()}:{PHONE_SHARE_PORT}/capture"
        qr_img = self.create_qr_image(url, size=240)
        tk_qr = ImageTk.PhotoImage(qr_img)

        win = tk.Toplevel(self.root)
        win.title("Prise de vue telephone")
        win.transient(self.root)
        win.resizable(False, False)
        win.configure(bg=C["panel"])
        win.qr_image = tk_qr
        pw, ph = 400, 500
        rx = self.root.winfo_x() + (self.root.winfo_width()  - pw) // 2
        ry = self.root.winfo_y() + (self.root.winfo_height() - ph) // 2
        win.geometry(f"{pw}x{ph}+{rx}+{ry}")

        # Header
        hdr = tk.Frame(win, bg="#2563eb")
        hdr.pack(fill="x")
        tk.Label(hdr, text="Prise de vue telephone",
                 font=("Segoe UI", 12, "bold"), bg="#2563eb", fg="white",
                 pady=12).pack(side="left", padx=16)

        body = tk.Frame(win, bg=C["panel"])
        body.pack(fill="both", expand=True, padx=20, pady=16)

        tk.Label(body,
                 text="Scannez le QR code avec votre smartphone\npuis suivez les instructions a l ecran.",
                 font=F_BOLD, bg=C["panel"], fg=C["text"],
                 justify="center").pack(pady=(0, 14))

        # QR card
        qr_card = tk.Frame(body, bg=C["trough"], relief="flat",
                           highlightthickness=1, highlightbackground=C["border"])
        qr_card.pack(pady=(0, 12))
        tk.Label(qr_card, image=tk_qr, bg=C["trough"]).pack(padx=12, pady=12)

        # URL field
        url_f = tk.Frame(body, bg=C["panel"])
        url_f.pack(fill="x", pady=(0, 8))
        tk.Label(url_f, text="URL :", font=F_SM, bg=C["panel"], fg=C["muted"]).pack(side="left", padx=(0, 6))
        url_var = tk.StringVar(value=url)
        e = tk.Entry(url_f, textvariable=url_var, font=F_SM, state="readonly",
                     relief="flat", highlightthickness=1, highlightbackground=C["border"],
                     readonlybackground=C["trough"])
        e.pack(side="left", fill="x", expand=True)

        tk.Label(body,
                 text="Le telephone doit etre connecte au meme reseau Wi-Fi que ce PC.",
                 font=F_SM, bg=C["panel"], fg=C["muted"],
                 justify="center", wraplength=340).pack(pady=(0, 14))

        tk.Button(body, text="Fermer", command=win.destroy,
                  bg=C["border"], fg=C["text"], font=F_BOLD, relief="flat",
                  cursor="hand2", pady=7).pack(fill="x")

        self.log(f"Page prise de vue telephone : {url}")

    def show_phone_transfer(self):
        if self.last_layout_path is None or not self.last_layout_path.exists():
            messagebox.showerror("Telephone", "Genere d'abord le layout final.")
            return

        try:
            self.ensure_phone_share_server()
        except OSError as exc:
            messagebox.showerror("Telephone", f"Impossible de demarrer le partage local : {exc}")
            return

        url = f"http://{self.get_local_ip()}:{PHONE_SHARE_PORT}/{self.last_layout_path.name}"
        qr_img = self.create_qr_image(url, size=280)
        tk_qr = ImageTk.PhotoImage(qr_img)

        win = tk.Toplevel(self.root)
        win.title("Envoyer au telephone")
        win.transient(self.root)
        win.qr_image = tk_qr

        tk.Label(
            win,
            text="Scanne ce QR code avec le telephone pour telecharger le layout.",
            font=("Arial", 11, "bold"),
            wraplength=360,
            justify="left"
        ).pack(anchor="w", padx=12, pady=(12, 8))
        tk.Label(win, image=tk_qr).pack(padx=12, pady=8)
        url_entry = tk.Entry(win, width=58)
        url_entry.pack(padx=12, pady=(4, 2))
        url_entry.insert(0, url)
        tk.Label(
            win,
            text="Le telephone doit etre sur le meme reseau Wi-Fi que ce PC.",
            wraplength=360,
            justify="left"
        ).pack(anchor="w", padx=12, pady=(4, 12))
        tk.Button(win, text="Fermer", command=win.destroy, height=2).pack(fill="x", padx=12, pady=(0, 12))
        self.log(f"Lien telephone : {url}")

    def _build_partial_layout(self):
        template_path = Path(__file__).with_name("ANTS Template Ephoto V3 RVB Cadre.jpg")
        if template_path.exists():
            layout = Image.open(template_path).convert("RGB")
        else:
            layout = Image.new("RGB", (1800, 1250), "white")
        draw = ImageDraw.Draw(layout)

        # ── 4 photos ──────────────────────────────────────────────────
        if self.preview_img is not None:
            for x1, y1, x2, y2 in [
                (96,  53,  510,  588),
                (530, 53,  953,  588),
                (96,  623, 510,  1159),
                (530, 623, 953,  1159),
            ]:
                layout.paste(self.fit_image(self.preview_img, x2 - x1, y2 - y1), (x1, y1))

        qr_box   = self.layout_zones.get("qr",   (997,  213, 1233, 387))
        code_box = self.layout_zones.get("code", (976,  507, 1790, 600))
        sig_box  = self.layout_zones.get("sig",  (1258, 274, 1578, 387))

        # ── QR code ───────────────────────────────────────────────────
        if self.last_request_id:
            qr_size = min(qr_box[2] - qr_box[0], qr_box[3] - qr_box[1]) - 12
            qr_img  = self.create_qr_image(self.last_request_id, qr_size)
            layout.paste(
                qr_img,
                (qr_box[0] + ((qr_box[2] - qr_box[0]) - qr_img.width)  // 2,
                 qr_box[1] + ((qr_box[3] - qr_box[1]) - qr_img.height) // 2)
            )

        # ── Zone code / date ──────────────────────────────────────────
        bw       = code_box[2] - code_box[0]
        bh       = code_box[3] - code_box[1]
        date_str = (self.capture_date or datetime.now()).strftime("%d / %m / %Y")

        if self.last_request_id:
            f_date  = self.get_font(18)
            f_code  = self.get_font(24, bold=True)
            tb_d    = draw.textbbox((0, 0), date_str,           font=f_date)
            tb_c    = draw.textbbox((0, 0), self.last_request_id, font=f_code)
            dh_d    = tb_d[3] - tb_d[1]
            dh_c    = tb_c[3] - tb_c[1]
            y0      = code_box[1] + (bh - dh_d - 6 - dh_c) // 2
            draw.text((code_box[0] + (bw - (tb_d[2] - tb_d[0])) // 2, y0),
                      date_str, font=f_date, fill="#666666")
            draw.text((code_box[0] + (bw - (tb_c[2] - tb_c[0])) // 2, y0 + dh_d + 6),
                      self.last_request_id, font=f_code, fill="#111111")
        else:
            f_date = self.get_font(26, bold=True)
            tb     = draw.textbbox((0, 0), date_str, font=f_date)
            draw.text(
                (code_box[0] + (bw - (tb[2] - tb[0])) // 2,
                 code_box[1] + (bh - (tb[3] - tb[1])) // 2),
                date_str, font=f_date, fill="#222222"
            )

        # ── Signature ─────────────────────────────────────────────────
        if self.signature_strokes:
            sig = self.fit_image(
                self.get_signature_image(),
                max(1, sig_box[2] - sig_box[0] - 6),
                max(1, sig_box[3] - sig_box[1] - 10)
            )
            layout.paste(
                sig,
                (sig_box[0] + ((sig_box[2] - sig_box[0]) - sig.width)  // 2,
                 sig_box[1] + ((sig_box[3] - sig_box[1]) - sig.height) // 2)
            )

        return self.paste_overlay(layout)

    def _refresh_layout_main(self):
        canvas = self._layout_main_canvas
        if canvas is None or not canvas.winfo_exists():
            return
        cw = canvas.winfo_width() or 800
        ch = canvas.winfo_height() or 600
        canvas.delete("all")
        try:
            layout = self._build_partial_layout()
        except Exception:
            layout = None
        if layout is None:
            canvas.create_text(cw // 2, ch // 2, text="Layout indisponible",
                               fill="#94a3b8", font=self._F_SM, anchor="center")
            return
        ratio = min(cw / layout.width, ch / layout.height)
        w = max(1, int(layout.width  * ratio))
        h = max(1, int(layout.height * ratio))
        resized = layout.resize((w, h), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(resized)
        self._layout_main_img_ref = tk_img
        canvas.create_image((cw - w) // 2, (ch - h) // 2, anchor="nw", image=tk_img)

    def _refresh_step3_photo(self):
        canvas = self._step3_photo_canvas
        if canvas is None or not canvas.winfo_exists():
            return
        cw = canvas.winfo_width() or 600
        ch = canvas.winfo_height() or 480
        canvas.delete("all")
        if self.preview_img is None:
            canvas.create_text(cw // 2, ch // 2, text="Aucune photo chargée",
                               fill="#94a3b8", font=self._F_SM, anchor="center")
            return
        ratio = min(cw / self.preview_img.width, ch / self.preview_img.height)
        w = max(1, int(self.preview_img.width  * ratio))
        h = max(1, int(self.preview_img.height * ratio))
        resized = self.preview_img.resize((w, h), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(resized)
        self._step3_photo_img_ref = tk_img
        canvas.create_image((cw - w) // 2, (ch - h) // 2, anchor="nw", image=tk_img)

    def _refresh_step3_layout(self):
        canvas = self._step3_layout_canvas
        if canvas is None or not canvas.winfo_exists():
            return
        try:
            layout = self._build_partial_layout()
        except Exception:
            layout = None
        cw = canvas.winfo_width() or 600
        ch = canvas.winfo_height() or 480
        if layout is None:
            canvas.delete("all")
            canvas.create_text(
                cw // 2, ch // 2, text="Template introuvable", fill="#94a3b8",
                font=self._F_SM, anchor="center"
            )
            return
        ratio = min(cw / layout.width, ch / layout.height)
        preview = layout.resize(
            (max(1, int(layout.width * ratio)), max(1, int(layout.height * ratio))),
            Image.LANCZOS
        )
        tk_img = ImageTk.PhotoImage(preview)
        self._step3_layout_img_ref = tk_img
        canvas.delete("all")
        px = (cw - preview.width) // 2
        py = (ch - preview.height) // 2
        canvas.create_image(px, py, anchor="nw", image=tk_img)

    def build_layout_image(self):
        if self.preview_img is None:
            raise RuntimeError("Choisis d'abord une photo.")
        if not self.last_request_id:
            raise RuntimeError(
                "Le QR code doit être généré à partir de l'identifiant reçu après l'envoi ANTS/ePhoto."
            )
        return self._build_partial_layout()

    def show_export_preview(self, layout_img, layout_path):
        preview_window = tk.Toplevel(self.root)
        preview_window.title("Validation layout ePhoto")
        preview_window.transient(self.root)

        screen_w = max(800, self.root.winfo_screenwidth())
        screen_h = max(600, self.root.winfo_screenheight())
        max_w = min(1100, screen_w - 120)
        max_h = min(760, screen_h - 160)
        ratio = min(max_w / layout_img.width, max_h / layout_img.height, 1.0)
        preview_size = (
            max(1, int(layout_img.width * ratio)),
            max(1, int(layout_img.height * ratio))
        )
        preview_img = layout_img.resize(preview_size, Image.LANCZOS)
        tk_preview = ImageTk.PhotoImage(preview_img)
        preview_window.preview_image = tk_preview

        tk.Label(
            preview_window,
            text=f"Verifier le layout exporte avant impression / remise client : {layout_path.name}",
            font=("Arial", 11, "bold")
        ).pack(anchor="w", padx=10, pady=(10, 6))

        tk.Label(preview_window, image=tk_preview, bg="white").pack(padx=10, pady=6)

        actions = tk.Frame(preview_window)
        actions.pack(fill="x", padx=10, pady=(4, 10))
        tk.Button(
            actions,
            text="Valider et fermer",
            command=preview_window.destroy,
            height=2
        ).pack(side="right")
        tk.Label(
            actions,
            text=f"Fichier: {layout_path}",
            anchor="w"
        ).pack(side="left", fill="x", expand=True)

    def generate_layout(self):
        if not self.photo_validated:
            messagebox.showerror("Erreur", "Valide d'abord la photo avant de generer le layout.")
            return None
        if not self.signature_strokes:
            messagebox.showerror("Erreur", "Demande d'abord la signature client.")
            return None

        try:
            out_dir = APP_DIR / "exports"
            out_dir.mkdir(exist_ok=True)
            layout_path = out_dir / f"layout_{int(time.time())}.jpg"
            layout_img = self.build_layout_image()
            layout_img.save(layout_path, "JPEG", quality=95)
            self.last_layout_path = layout_path.resolve()
            self.log(f"Layout genere : {layout_path.name}")
            self.show_export_preview(layout_img, layout_path)
            self.layout_button.config(state="normal")
            self.phone_button.config(state="normal")
            return layout_path
        except Exception as exc:
            self.log(f"ERREUR LAYOUT : {exc}")
            messagebox.showerror("Erreur layout", str(exc))
            return None

    def upload_binary(self, url, file_path, label):
        data = file_path.read_bytes()
        headers = {
            "Content-Type": "image/jpeg",
            "Content-Length": str(len(data))
        }

        response = requests.put(url, data=data, headers=headers, timeout=60)
        if response.ok:
            self.log(f"{label} uploade ({len(data)} octets).")
            return

        details = response.text.strip()
        if len(details) > 500:
            details = details[:500] + "..."
        raise RuntimeError(
            f"Upload {label} refuse ({response.status_code}). "
            f"Reponse serveur: {details or 'vide'}"
        )

    def send_to_ephoto(self):
        if self.preview_img is None:
            messagebox.showerror("Erreur", "Choisis d'abord une photo.")
            return

        if not self.photo_validated:
            messagebox.showerror("Erreur", "Valide d'abord la photo avant de demander la signature/l'envoi.")
            return

        if not self.signature_strokes:
            messagebox.showerror("Erreur", "La signature client est obligatoire avant l'envoi.")
            return

        if not API_KEY:
            messagebox.showerror("Erreur", "Cle API manquante. Ajoute EPHOTO_API_KEY dans le fichier .env")
            return

        out_dir = APP_DIR / "exports"
        out_dir.mkdir(exist_ok=True)

        ts = int(time.time() * 1000)
        photo_file = out_dir / f"photo_{ts}.jpg"
        sig_file = out_dir / f"signature_{ts}.jpg"

        self.preview_img.save(photo_file, "JPEG", quality=95)
        self.save_signature(sig_file)

        try:
            self.log("Creation de la demande ePhoto...")

            headers = {
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
                "Idempotency-Key": str(uuid.uuid4())
            }
            payload = {
                "metadata": {
                    "clientRef": f"test-{int(time.time())}",
                    "source": "app-python-v1"
                }
            }

            response = requests.post(f"{API_BASE}/ephotos", json=payload, headers=headers, timeout=30)
            response.raise_for_status()
            data = response.json()

            req_id = data.get("ephotoRequestId")
            uploads = data.get("uploads", {})
            photo_put = uploads.get("photo", {}).get("putUrl")
            sig_put = uploads.get("signature", {}).get("putUrl")

            if not req_id or not photo_put or not sig_put:
                raise RuntimeError(f"Reponse API inattendue : {data}")

            self.last_request_id = req_id
            self._refresh_step3_layout()
            self.log(f"Demande creee : {req_id}")
            self.log("Upload photo...")
            self.upload_binary(photo_put, photo_file, "photo")

            self.log("Upload signature...")
            self.upload_binary(sig_put, sig_file, "signature")

            self.log("Fichiers envoyes. Le traitement demarre cote ePhoto.")
            self.log("Le layout sera genere avec l'identifiant de demande.")
            self.generate_layout()
            messagebox.showinfo("OK", f"Envoi termine.\nDemande : {req_id}")
        except Exception as exc:
            self.log(f"ERREUR : {exc}")
            messagebox.showerror("Erreur API", str(exc))


if __name__ == "__main__":
    root = tk.Tk()
    app = EPhotoApp(root)
    root.mainloop()
