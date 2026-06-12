import os
import textwrap
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import qrcode
import requests
import tkinter as tk
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont, ImageGrab, ImageOps, ImageTk
from tkinter import filedialog, messagebox

load_dotenv()

API_KEY = os.getenv("EPHOTO_API_KEY", "").strip()
API_BASE = "https://api.ephoto.io/v1"

PHOTO_FRAME_WIDTH = 480
PHOTO_FRAME_HEIGHT = 620
SIGNATURE_EXPORT_WIDTH = 521
SIGNATURE_EXPORT_HEIGHT = 134
LAYOUT_WIDTH = 1200
LAYOUT_HEIGHT = 820


class EPhotoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ePhoto ANTS - V1")
        self.root.geometry("1100x1000")

        self.photo_path = None
        self.overlay_path = None
        self.original_img = None
        self.preview_img = None
        self.overlay_img = None
        self.last_request_id = None

        self.zoom = tk.DoubleVar(value=1.0)
        self.offset_y = tk.IntVar(value=0)

        self.last_x = None
        self.last_y = None

        self.build_ui()

    def build_ui(self):
        main = tk.Frame(self.root)
        main.pack(fill="both", expand=True, padx=10, pady=10)

        left = tk.Frame(main)
        left.pack(side="left", fill="both", expand=True)

        right = tk.Frame(main)
        right.pack(side="right", fill="y", padx=(10, 0))

        tk.Button(
            left,
            text="1. Choisir une photo",
            command=self.choose_photo,
            height=2
        ).pack(fill="x")
        tk.Button(
            left,
            text="1bis. Choisir un overlay",
            command=self.choose_overlay,
            height=1
        ).pack(fill="x", pady=(6, 0))

        self.photo_canvas = tk.Canvas(
            left,
            width=PHOTO_FRAME_WIDTH,
            height=PHOTO_FRAME_HEIGHT,
            bg="#dddddd"
        )
        self.photo_canvas.pack(pady=10)

        tk.Label(right, text="Reglages photo", font=("Arial", 14, "bold")).pack(anchor="w")

        tk.Label(right, text="Agrandir / retrecir").pack(anchor="w", pady=(10, 0))
        tk.Scale(
            right,
            variable=self.zoom,
            from_=0.5,
            to=2.5,
            resolution=0.05,
            orient="horizontal",
            length=320,
            command=lambda e: self.render_photo()
        ).pack()

        tk.Label(right, text="Deplacement haut / bas").pack(anchor="w", pady=(10, 0))
        tk.Scale(
            right,
            variable=self.offset_y,
            from_=-300,
            to=300,
            resolution=1,
            orient="horizontal",
            length=320,
            command=lambda e: self.render_photo()
        ).pack()

        tk.Label(right, text="Signature", font=("Arial", 14, "bold")).pack(anchor="w", pady=(25, 5))

        self.sig_canvas = tk.Canvas(
            right,
            width=320,
            height=140,
            bg="white",
            highlightthickness=1,
            highlightbackground="black"
        )
        self.sig_canvas.pack()
        self.sig_canvas.bind("<B1-Motion>", self.draw_signature)
        self.sig_canvas.bind("<ButtonRelease-1>", lambda e: self.reset_draw())

        tk.Button(right, text="Effacer signature", command=self.clear_signature).pack(fill="x", pady=8)

        tk.Button(
            right,
            text="2. Envoyer vers ePhoto",
            command=self.send_to_ephoto,
            height=2,
            bg="#1f8f3a",
            fg="white"
        ).pack(fill="x", pady=(25, 5))

        tk.Button(
            right,
            text="3. Generer le layout",
            command=self.generate_layout,
            height=2,
            bg="#1b4f9c",
            fg="white"
        ).pack(fill="x", pady=(0, 8))

        self.status = tk.Text(right, width=45, height=12)
        self.status.pack(fill="both", expand=True)

        self.log("Pret. Ajoute une photo, signe, regle le cadrage, puis envoie.")

    def log(self, msg):
        self.status.insert("end", msg + "\n")
        self.status.see("end")
        self.root.update_idletasks()

    def choose_photo(self):
        path = filedialog.askopenfilename(
            title="Choisir une photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return

        self.photo_path = path
        self.original_img = Image.open(path).convert("RGB")
        self.original_img = ImageOps.exif_transpose(self.original_img)
        self.zoom.set(1.0)
        self.offset_y.set(0)
        self.render_photo()
        self.log(f"Photo chargee : {Path(path).name}")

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

        x = max(0, (img.width - PHOTO_FRAME_WIDTH) // 2)
        y = max(0, (img.height - PHOTO_FRAME_HEIGHT) // 2 + self.offset_y.get())

        if y + PHOTO_FRAME_HEIGHT > img.height:
            y = max(0, img.height - PHOTO_FRAME_HEIGHT)

        img = img.crop((x, y, x + PHOTO_FRAME_WIDTH, y + PHOTO_FRAME_HEIGHT))

        self.preview_img = img
        tk_img = ImageTk.PhotoImage(img)
        self.photo_canvas.image = tk_img
        self.photo_canvas.delete("all")
        self.photo_canvas.create_image(0, 0, anchor="nw", image=tk_img)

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
        self.last_x = event.x
        self.last_y = event.y

    def reset_draw(self):
        self.last_x = None
        self.last_y = None

    def clear_signature(self):
        self.sig_canvas.delete("all")

    def get_signature_image(self):
        inset = 2
        x = self.sig_canvas.winfo_rootx() + inset
        y = self.sig_canvas.winfo_rooty() + inset
        x1 = self.sig_canvas.winfo_rootx() + self.sig_canvas.winfo_width() - inset
        y1 = self.sig_canvas.winfo_rooty() + self.sig_canvas.winfo_height() - inset
        img = ImageGrab.grab((x, y, x1, y1)).convert("RGB")

        gray = img.convert("L")
        bbox = gray.point(lambda p: 255 if p < 245 else 0).getbbox()
        if bbox:
            img = img.crop(bbox)
        return img

    def save_signature(self, out_path):
        self.get_signature_image().save(out_path, "JPEG", quality=95)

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

    def build_layout_image(self):
        if self.preview_img is None:
            raise RuntimeError("Choisis d'abord une photo.")

        template_path = Path(__file__).with_name("ANTS Template Ephoto V3 RVB Cadre.jpg")
        template_img = Image.open(template_path).convert("RGB")
        ref_w, ref_h = template_img.size

        layout = template_img.convert("RGB")
        draw = ImageDraw.Draw(layout)

        photo_boxes = [
            (96, 53, 510, 588),
            (530, 53, 953, 588),
            (96, 623, 510, 1159),
            (530, 623, 953, 1159),
        ]
        for box in photo_boxes:
            x1, y1, x2, y2 = box
            photo_cell = self.fit_image(self.preview_img, x2 - x1, y2 - y1)
            layout.paste(photo_cell, (x1, y1))

        if not self.last_request_id:
            raise RuntimeError("Le QR code doit etre genere a partir de l'identifiant recu apres l'envoi ANTS/ePhoto.")

        qr_box = (997, 213, 1233, 387)
        qr_img = self.create_qr_image(self.last_request_id, size=min(qr_box[2] - qr_box[0], qr_box[3] - qr_box[1]) - 12)
        qr_x = qr_box[0] + ((qr_box[2] - qr_box[0]) - qr_img.width) // 2
        qr_y = qr_box[1] + ((qr_box[3] - qr_box[1]) - qr_img.height) // 2
        layout.paste(qr_img, (qr_x, qr_y))

        sig_box = (1258, 274, 1578, 387)
        signature = self.fit_image(
            self.get_signature_image(),
            max(1, sig_box[2] - sig_box[0] - 6),
            max(1, sig_box[3] - sig_box[1] - 10)
        )
        sig_x = sig_box[0] + ((sig_box[2] - sig_box[0]) - signature.width) // 2
        sig_y = sig_box[1] + ((sig_box[3] - sig_box[1]) - signature.height) // 2
        layout.paste(signature, (sig_x, sig_y))

        code_value = self.last_request_id or ""
        if code_value:
            code_box = (976, 507, 1790, 600)
            code_font = self.get_font(26, bold=True)
            text_bbox = draw.textbbox((0, 0), code_value, font=code_font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            text_x = code_box[0] + ((code_box[2] - code_box[0]) - text_w) // 2
            text_y = code_box[1] + ((code_box[3] - code_box[1]) - text_h) // 2 - 2
            draw.text((text_x, text_y), code_value, font=code_font, fill="#222222")

        layout = self.paste_overlay(layout)
        return layout

    def generate_layout(self):
        try:
            out_dir = Path("exports")
            out_dir.mkdir(exist_ok=True)
            layout_path = out_dir / f"layout_{int(time.time())}.jpg"
            self.build_layout_image().save(layout_path, "JPEG", quality=95)
            self.log(f"Layout genere : {layout_path.name}")
            messagebox.showinfo("Layout", f"Layout cree :\n{layout_path}")
        except Exception as exc:
            self.log(f"ERREUR LAYOUT : {exc}")
            messagebox.showerror("Erreur layout", str(exc))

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

        if not API_KEY:
            messagebox.showerror("Erreur", "Cle API manquante. Ajoute EPHOTO_API_KEY dans le fichier .env")
            return

        out_dir = Path("exports")
        out_dir.mkdir(exist_ok=True)

        photo_file = out_dir / f"photo_{int(time.time())}.jpg"
        sig_file = out_dir / f"signature_{int(time.time())}.jpg"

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
