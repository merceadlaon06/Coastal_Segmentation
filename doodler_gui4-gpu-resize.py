import os
import logging
import shutil
from datetime import datetime
from typing import List, Dict, Tuple

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np

# ---------------- GPU preference settings ----------------
# GPU is forced to 'cuda' as requested. All dynamic checks have been removed.

# ---------------- doodler_engine imports ----------------
try:
    from doodler_engine.annotations_to_segmentations import (
        show_segmentation as show_segmentation_cpu,
        label_to_colors,
        imsave,
        imread,
        seg_pil,
        shapes_to_key,
        convert_integer_class_to_color,
    )
except Exception as e:
    raise ImportError(
        "Failed to import doodler_engine. Ensure it is installed and importable. " + str(e)
    )

# Try a GPU-specialized entry point if the package provides one
SHOW_SEGMENTATION_GPU = None
try:
    from doodler_engine.gpu.annotations_to_segmentations import (  # type: ignore
        show_segmentation as _gpu_entry
    )

    SHOW_SEGMENTATION_GPU = _gpu_entry
except Exception:
    SHOW_SEGMENTATION_GPU = None  # not available; we’ll try other GPU paths


def _select_device():
    """
    Force device to "cuda" as requested by the user.
    """
    return "cuda", "Forced by user"


# ---------------- Plotly palettes for consistent class colors ------------------
try:
    import plotly.express as px

    QUAL_G10 = px.colors.qualitative.G10
    QUAL_L24 = px.colors.qualitative.Light24
except Exception:
    QUAL_G10 = [
        "#2a3f5f", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
    ]
    QUAL_L24 = [
        "#637939", "#8ca252", "#b5cf6b", "#cedb9c", "#e7ba52", "#bd9e39",
        "#e7969c", "#d6616b", "#ad494a", "#843c39", "#a55194", "#ce6dbd",
        "#de9ed6", "#7b4173", "#a1d99b", "#74c476", "#31a354", "#006d2c",
        "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#9e9ac8", "#756bb1",
    ]

# ---------------- Logging ------------------
LOG_DIR = os.path.join(os.getcwd(), "app_files", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(
        LOG_DIR, datetime.now().strftime("%Y-%m-%d-%H-%M") + ".log"
    ),
    level=logging.INFO,
    format="%(asctime)s %(message)s",
)

# ---------------- Classes & colormap ------------------
try:
    with open("classes.txt", "r", encoding="utf-8") as f:
        class_label_names = [c.strip() for c in f.readlines() if c.strip()]
except Exception:
    print("classes.txt not found or badly formatted. Using default classes [water, land, beach].")
    class_label_names = ["water", "land", "beach"]

NUM_LABEL_CLASSES = len(class_label_names)
CLASS_PALETTE = QUAL_G10 if NUM_LABEL_CLASSES <= 10 else QUAL_L24
assert NUM_LABEL_CLASSES <= len(CLASS_PALETTE), "Not enough colors for classes"

# ---------------- Helper: color/alpha utilities ------------------
from typing import Optional
import inspect


def _hex_to_rgb_tuple(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def _is_red_like(rgb: Tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return r > 150 and r > g + 30 and r > b + 30


def _is_blue_like(rgb: Tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return b > 130 and b > r + 20 and b > g + 20


def _build_overlay_from_seg(seg: np.ndarray, class_palette_hex: List[str],
                            alpha_red_blue: int = 70, alpha_other: int = 120) -> Image.Image:
    """
    Create an RGBA overlay where red- and blue-like classes are more transparent.
    seg: integer labels with foreground classes starting at 1
    """
    h, w = seg.shape[:2]
    overlay_rgba = np.zeros((h, w, 4), dtype=np.uint8)

    for c_idx, hex_color in enumerate(class_palette_hex):
        cls_id = c_idx + 1  # seg uses 1..N
        mask = (seg == cls_id)
        if not np.any(mask):
            continue
        rgb = _hex_to_rgb_tuple(hex_color)
        a = alpha_red_blue if (_is_red_like(rgb) or _is_blue_like(rgb)) else alpha_other
        overlay_rgba[mask] = (rgb[0], rgb[1], rgb[2], a)

    return Image.fromarray(overlay_rgba, mode="RGBA")


def _call_show_segmentation(
        use_gpu: bool,
        device: str,
        inputs: List[str],
        shapes: List[Dict],
        crf_theta: int,
        crf_mu: int,
        results_dir: str,
        rf_down: int,
        crf_down: int,
        scale: float,
        uid: str,
        num_scales: int,
        multichannel: bool,
        intensity: bool,
        edges: bool,
        texture: bool,
        class_palette: List[str],
):
    """
    Dispatch to a GPU-capable entry if available; otherwise call CPU entry.
    Also, if the callable supports 'device' or 'use_gpu' kwargs, supply them.
    """
    # 1) Preferred: a GPU-specific function in the package
    if use_gpu and SHOW_SEGMENTATION_GPU is not None:
        try:
            sig = inspect.signature(SHOW_SEGMENTATION_GPU)
            extra = {}
            if "device" in sig.parameters:
                extra["device"] = device
            if "use_gpu" in sig.parameters:
                extra["use_gpu"] = True
            return SHOW_SEGMENTATION_GPU(
                inputs, shapes, "manual",
                crf_theta, crf_mu, results_dir, rf_down, crf_down, scale, uid,
                num_scales, multichannel, intensity, edges, texture, class_palette,
                **extra
            )
        except Exception as e:
            logging.warning("GPU function failed; falling back to CPU. Error: %s", e)

    # 2) CPU entry — try to pass device/use_gpu if accepted
    sig = inspect.signature(show_segmentation_cpu)
    extra = {}
    if "device" in sig.parameters:
        extra["device"] = device
    if "use_gpu" in sig.parameters:
        extra["use_gpu"] = use_gpu and device == "cuda"
    return show_segmentation_cpu(
        inputs, shapes, "manual",
        crf_theta, crf_mu, results_dir, rf_down, crf_down, scale, uid,
        num_scales, multichannel, intensity, edges, texture, class_palette,
        **extra
    )


# ---------------- Tkinter App ------------------
class DoodlerTkApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Doodler: Interactive Image Segmentation (Tk)")
        self.geometry("1480x820")
        self.minsize(1280, 720)

        # Decide device up front and display in title
        self.device, reason = _select_device()
        self.title(f"Doodler (Tk) — Device: {self.device} ({reason})")
        logging.info("Selected device: %s (%s)", self.device, reason)

        # State
        self.user_id = tk.StringVar(value="Enter-user-ID")
        self.base_dir = None  # chosen images folder
        self.results_dir = None  # base_dir/results
        self.labeled_dir = None  # base_dir/labeled

        self.current_image_rel = None  # path relative to base_dir
        self.current_image = None  # PIL Image
        self.orig_image = None  # np.uint8 HxWx3
        self.zoom_left = 1.0
        self.zoom_right = 1.0

        # Images list & navigation
        self._image_list: List[str] = []  # absolute paths
        self._image_index: int = -1

        # Segmentation tracking
        self._segmented_relnames = set()  # count unique images segmented
        self._segmented_counter_var = tk.StringVar(value="Segmented: 0")

        # --- Parameters controllable from UI ---
        # Faster defaults are set here. The user can adjust them live.
        self.pen_width = tk.IntVar(value=2)
        self.selected_class = tk.IntVar(value=0)
        # Performance parameters
        self.rf_down = tk.IntVar(value=8)
        self.crf_down = tk.IntVar(value=4)
        self.num_scales = tk.IntVar(value=1)
        # CRF parameters (less impact on speed)
        self.crf_theta = tk.IntVar(value=5)
        self.crf_mu = tk.IntVar(value=5)

        # Shapes and history (for undo)
        self.shapes: List[Dict] = []
        self._current_path_points: List[Tuple[int, int]] = []
        self._history: List[List[Dict]] = []

        # Last segmentation overlay (PIL RGBA)
        self.last_overlay_rgba: Optional[Image.Image] = None

        # Build UI (empty canvases until an image is opened)
        self._build_ui()

    # ---------------- UI Layout ----------------
    def _build_ui(self):
        # Top toolbar
        top = ttk.Frame(self)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        # --- Right-aligned Performance Panel ---
        perf_frame = ttk.Labelframe(top, text="Performance Settings")
        perf_frame.pack(side=tk.RIGHT, padx=(10, 0), fill=tk.Y)

        # RF Downsample
        rf_panel = ttk.Frame(perf_frame)
        rf_panel.pack(padx=5, pady=2, fill=tk.X)
        ttk.Label(rf_panel, text="RF Downsample (Faster →)").pack(side=tk.LEFT)
        ttk.Scale(rf_panel, from_=2, to=32, orient=tk.HORIZONTAL, variable=self.rf_down, length=100).pack(side=tk.LEFT,
                                                                                                          padx=4)
        ttk.Label(rf_panel, textvariable=self.rf_down).pack(side=tk.LEFT)

        # CRF Downsample
        crf_panel = ttk.Frame(perf_frame)
        crf_panel.pack(padx=5, pady=2, fill=tk.X)
        ttk.Label(crf_panel, text="CRF Downsample (Faster →)").pack(side=tk.LEFT)
        ttk.Scale(crf_panel, from_=1, to=16, orient=tk.HORIZONTAL, variable=self.crf_down, length=100).pack(
            side=tk.LEFT, padx=4)
        ttk.Label(crf_panel, textvariable=self.crf_down).pack(side=tk.LEFT)

        # Num Scales
        scale_panel = ttk.Frame(perf_frame)
        scale_panel.pack(padx=5, pady=2, fill=tk.X)
        ttk.Label(scale_panel, text="Num Scales (Faster ←)").pack(side=tk.LEFT)
        ttk.Scale(scale_panel, from_=1, to=5, orient=tk.HORIZONTAL, variable=self.num_scales, length=100).pack(
            side=tk.LEFT, padx=4)
        ttk.Label(scale_panel, textvariable=self.num_scales).pack(side=tk.LEFT)

        # --- Left-aligned controls ---
        ttk.Label(top, text="Doodler (Tk)", font=("Segoe UI", 16, "bold")).pack(side=tk.LEFT)
        ttk.Label(top, text="    User ID:").pack(side=tk.LEFT, padx=(12, 2))
        ttk.Entry(top, textvariable=self.user_id, width=24).pack(side=tk.LEFT)

        ttk.Button(top, text="Open Folder", command=self._choose_base_folder).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="Open Image", command=self._open_image).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Next Image ▶", command=self._next_image).pack(side=tk.LEFT, padx=8)

        # Counter label for segmented images
        ttk.Label(top, textvariable=self._segmented_counter_var, foreground="#0a84ff").pack(side=tk.LEFT, padx=(8, 0))

        # Class pickers
        class_box = ttk.Frame(top)
        class_box.pack(side=tk.LEFT, padx=10)
        ttk.Label(class_box, text="Class:").pack(side=tk.LEFT)
        for i, name in enumerate(class_label_names):
            color = convert_integer_class_to_color(CLASS_PALETTE, i)
            rb = ttk.Radiobutton(class_box, text=name, value=i, variable=self.selected_class)
            rb.pack(side=tk.LEFT, padx=4)
            sw = tk.Canvas(class_box, width=14, height=14, highlightthickness=1, highlightbackground="#666")
            sw.create_rectangle(0, 0, 14, 14, fill=color, outline="")
            sw.pack(side=tk.LEFT, padx=(0, 8))

        # Pen width
        ttk.Label(top, text="Pen:").pack(side=tk.LEFT)
        ttk.Scale(top, from_=1, to=10, orient=tk.HORIZONTAL, variable=self.pen_width, length=100).pack(side=tk.LEFT,
                                                                                                       padx=4)
        ttk.Label(top, textvariable=self.pen_width).pack(side=tk.LEFT, padx=(0, 10))

        # Action buttons (Run, Undo, Clear, Save)
        ttk.Button(top, text="Run Segmentation", command=self._run_segmentation).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Undo", command=self._undo).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Clear", command=self._clear_doodles).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Save", command=self._save_results_only).pack(side=tk.LEFT, padx=4)

        # Two-panel area
        panels = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        panels.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Left: drawing canvas
        left_frame = ttk.Labelframe(panels, text="Input (draw here)")
        panels.add(left_frame, weight=1)
        self.canvas_left = tk.Canvas(left_frame, bg="#202020")
        self.canvas_left.pack(fill=tk.BOTH, expand=True)
        self.canvas_left.bind("<Configure>", lambda e: self._render_left())
        self.canvas_left.bind("<ButtonPress-1>", self._on_draw_start)
        self.canvas_left.bind("<B1-Motion>", self._on_draw_move)
        self.canvas_left.bind("<ButtonRelease-1>", self._on_draw_end)
        self.canvas_left.bind("<MouseWheel>", lambda e: self._zoom(e, left=True))
        self.canvas_left.bind("<Button-4>", lambda e: self._zoom(_Delta(120), left=True))
        self.canvas_left.bind("<Button-5>", lambda e: self._zoom(_Delta(-120), left=True))

        # Right: segmentation output canvas
        right_frame = ttk.Labelframe(panels, text="Segmentation Output")
        panels.add(right_frame, weight=1)
        self.canvas_right = tk.Canvas(right_frame, bg="#101010")
        self.canvas_right.pack(fill=tk.BOTH, expand=True)
        self.canvas_right.bind("<Configure>", lambda e: self._render_right())
        self.canvas_right.bind("<MouseWheel>", lambda e: self._zoom(e, left=False))
        self.canvas_right.bind("<Button-4>", lambda e: self._zoom(_Delta(120), left=False))
        self.canvas_right.bind("<Button-5>", lambda e: self._zoom(_Delta(-120), left=False))

        # Backing PhotoImages
        self.tk_left = None
        self.tk_right = None

    # ---------------- Folder & Image ----------------
    def _choose_base_folder(self):
        folder = filedialog.askdirectory(title="Select images folder")
        if not folder:
            return
        self.base_dir = folder
        # Ensure sibling results/ and labeled/ inside chosen folder
        self.results_dir = os.path.join(self.base_dir, "results")
        self.labeled_dir = os.path.join(self.base_dir, "labeled")
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.labeled_dir, exist_ok=True)
        logging.info("Base folder set to %s", self.base_dir)

        # Build the image list for navigation
        self._image_list = self._find_images(self.base_dir)
        self._image_index = -1 if not self._image_list else 0
        if self._image_index >= 0:
            self._load_image_by_path(self._image_list[self._image_index])

        messagebox.showinfo(
            "Folder Selected",
            f"Images folder:\n{self.base_dir}\n\n"
            f"Results will be saved to:\n{self.results_dir}\n"
            f"Labeled copies to:\n{self.labeled_dir}\n\n"
            f"Images found: {len(self._image_list)}"
        )

    def _find_images(self, folder: str) -> List[str]:
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG", ".JPEG", ".PNG")
        files = []
        for name in os.listdir(folder):
            if name.lower().endswith(exts):
                files.append(os.path.join(folder, name))
        files.sort()
        return files

    def _open_image(self):
        initial = self.base_dir if self.base_dir else os.getcwd()
        path = filedialog.askopenfilename(
            title="Open image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.JPG *.PNG"), ("All files", "*.*")],
            initialdir=initial,
        )
        if not path:
            return
        # If no base_dir yet, adopt the image's folder and provision results/labeled
        if not self.base_dir:
            self.base_dir = os.path.dirname(path)
            self.results_dir = os.path.join(self.base_dir, "results")
            self.labeled_dir = os.path.join(self.base_dir, "labeled")
            os.makedirs(self.results_dir, exist_ok=True)
            os.makedirs(self.labeled_dir, exist_ok=True)
            logging.info("Auto-set base folder to %s", self.base_dir)

        # If image is outside base_dir, copy into base_dir for consistent relative paths
        if os.path.commonpath([os.path.abspath(path), os.path.abspath(self.base_dir)]) != os.path.abspath(
                self.base_dir):
            dest = os.path.join(self.base_dir, os.path.basename(path))
            shutil.copy2(path, dest)
            path = dest

        # Refresh image list and index to this image
        self._image_list = self._find_images(self.base_dir)
        if path in self._image_list:
            self._image_index = self._image_list.index(path)
        else:
            self._image_list.append(path)
            self._image_list.sort()
            self._image_index = self._image_list.index(path)

        self._load_image_by_path(path)

    def _next_image(self):
        if not self._image_list:
            messagebox.showinfo("Info", "No images in folder. Use 'Open Folder' or 'Open Image' first.")
            return
        self._image_index = (self._image_index + 1) % len(self._image_list)
        self._load_image_by_path(self._image_list[self._image_index])

    def _load_image_by_path(self, path):
        try:
            pil = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open image: {e}")
            return
        rel = os.path.relpath(path, self.base_dir) if self.base_dir else os.path.basename(path)
        self.current_image_rel = rel
        self.current_image = pil
        self.orig_image = np.array(pil, dtype=np.uint8)
        self.zoom_left = 1.0
        self.zoom_right = 1.0
        self.last_overlay_rgba = None
        self._push_history()
        self.shapes.clear()
        self._render_left()
        self._render_right()
        logging.info("Loaded image %s", rel)

    # ---------------- Rendering ----------------
    def _fit_image(self, img: Image.Image, canvas: tk.Canvas, zoom: float):
        cw = max(canvas.winfo_width(), 100)
        ch = max(canvas.winfo_height(), 100)
        iw, ih = img.size
        scale = min(cw / iw, ch / ih) * zoom
        new_size = (max(1, int(iw * scale)), max(1, int(ih * scale)))
        # OPTIMIZED: Use a faster resizing algorithm for UI responsiveness.
        img_resized = img.resize(new_size, Image.BILINEAR)
        offx = (cw - new_size[0]) // 2
        offy = (ch - new_size[1]) // 2
        return img_resized, offx, offy, scale

    def _render_left(self):
        self.canvas_left.delete("all")
        if self.current_image is None:
            return
        img, offx, offy, scale = self._fit_image(self.current_image, self.canvas_left, self.zoom_left)
        self.tk_left = ImageTk.PhotoImage(img)
        self.canvas_left.create_image(offx, offy, image=self.tk_left, anchor=tk.NW)
        # draw doodles
        for shp in self.shapes:
            pts = shp.get("_points", [])
            if len(pts) < 2:
                continue
            color = shp["line"]["color"]
            width = max(1, int(shp["line"]["width"] * scale))
            prev = None
            for p in pts:
                x = int(p[0] * scale + offx)
                y = int(p[1] * scale + offy)
                if prev is not None:
                    self.canvas_left.create_line(prev[0], prev[1], x, y, fill=color, width=width)
                prev = (x, y)

    def _render_right(self):
        self.canvas_right.delete("all")
        if self.current_image is None:
            return
        base_img = self.current_image
        if self.last_overlay_rgba is not None:
            composite = Image.alpha_composite(base_img.convert("RGBA"), self.last_overlay_rgba).convert("RGB")
        else:
            composite = base_img
        img, offx, offy, scale = self._fit_image(composite, self.canvas_right, self.zoom_right)
        self.tk_right = ImageTk.PhotoImage(img)
        self.canvas_right.create_image(offx, offy, image=self.tk_right, anchor=tk.NW)

    # ---------------- Coords / Zoom ----------------
    def _canvas_to_image_coords(self, canvas: tk.Canvas, x, y, zoom: float):
        if self.current_image is None:
            return 0, 0
        cw = max(canvas.winfo_width(), 1)
        ch = max(canvas.winfo_height(), 1)
        iw, ih = self.current_image.size
        scale = min(cw / iw, ch / ih) * zoom
        disp_w, disp_h = int(iw * scale), int(ih * scale)
        offx = (cw - disp_w) // 2
        offy = (ch - disp_h) // 2
        ix = (x - offx) / scale
        iy = (y - offy) / scale
        return int(max(0, min(iw - 1, ix))), int(max(0, min(ih - 1, iy)))

    def _zoom(self, event, left=True):
        delta = getattr(event, "delta", 0)
        if left:
            if delta > 0:
                self.zoom_left = min(5.0, self.zoom_left * 1.1)
            else:
                self.zoom_left = max(0.2, self.zoom_left / 1.1)
            self._render_left()
        else:
            if delta > 0:
                self.zoom_right = min(5.0, self.zoom_right * 1.1)
            else:
                self.zoom_right = max(0.2, self.zoom_right / 1.1)
            self._render_right()

    # ---------------- Drawing ----------------
    def _on_draw_start(self, event):
        if self.current_image is None:
            return
        img_xy = self._canvas_to_image_coords(self.canvas_left, event.x, event.y, self.zoom_left)
        self._current_path_points = [img_xy]

    def _on_draw_move(self, event):
        if not self._current_path_points:
            return
        img_xy = self._canvas_to_image_coords(self.canvas_left, event.x, event.y, self.zoom_left)
        last = self._current_path_points[-1]
        if img_xy != last:
            self._current_path_points.append(img_xy)
            self._render_left()

    def _on_draw_end(self, event):
        if not self._current_path_points:
            return
        color = convert_integer_class_to_color(CLASS_PALETTE, self.selected_class.get())
        width = self.pen_width.get()
        pts = self._current_path_points
        path = "M " + " ".join([f"{x},{y}" for (x, y) in [pts[0]]])
        for (x, y) in pts[1:]:
            path += f" L {x},{y}"
        shape = {
            "type": "path",
            "path": path,
            "line": {"color": color, "width": width},
            "class": int(self.selected_class.get()),
            "_points": pts,
        }
        self._push_history()
        self.shapes.append(shape)
        self._current_path_points = []
        self._render_left()

    def _clear_doodles(self):
        if not self.shapes:
            return
        self._push_history()
        self.shapes.clear()
        self._render_left()

    def _undo(self):
        if not self._history:
            return
        self.shapes = self._history.pop()
        self._render_left()

    def _push_history(self):
        snapshot = [{k: (v[:] if k == "_points" else v) for k, v in shp.items()} for shp in self.shapes]
        self._history.append(snapshot)
        if len(self._history) > 50:
            self._history.pop(0)

    # ---------------- Segmentation & Saving ----------------
    def _run_segmentation(self):
        if self.current_image is None:
            messagebox.showinfo("Info", "Please open an image first.")
            return
        if not self.shapes:
            messagebox.showinfo("Info", "Please draw some doodles first.")
            return
        if not self.base_dir:
            messagebox.showinfo("Info", "Please select an images folder (Open Folder).")
            return

        uid = (self.user_id.get() or "TEMPID").replace("_", "")
        multichannel = True
        intensity = True
        edges = True
        texture = True

        # Run with forced GPU setting and values from the UI sliders
        use_gpu = (self.device == "cuda")
        try:
            segimgpng, seg, img, color_doodles, doodles = _call_show_segmentation(
                use_gpu=use_gpu,
                device=self.device,
                inputs=[os.path.join(self.base_dir, self.current_image_rel)],
                shapes=self.shapes,
                crf_theta=int(self.crf_theta.get()),
                crf_mu=int(self.crf_mu.get()),
                results_dir=self.results_dir,
                rf_down=int(self.rf_down.get()),
                crf_down=int(self.crf_down.get()),
                scale=1.0,
                uid=uid,
                num_scales=int(self.num_scales.get()),
                multichannel=multichannel,
                intensity=intensity,
                edges=edges,
                texture=texture,
                class_palette=CLASS_PALETTE,
            )
        except Exception as e:
            messagebox.showerror("Segmentation Error", f"{e}")
            logging.exception("Segmentation failed")
            return

        # Build transparent overlay for right panel (red/blue more transparent)
        overlay_rgba = _build_overlay_from_seg(
            seg=seg,
            class_palette_hex=CLASS_PALETTE,
            alpha_red_blue=70,  # more transparent for red/blue
            alpha_other=120  # moderate transparency for others
        )
        self.last_overlay_rgba = overlay_rgba
        self._render_right()

        # Save artifacts automatically (label image and NPZ)
        rel = self.current_image_rel
        base, ext = os.path.splitext(rel)
        if ext.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
            base = rel
        uid_tag = datetime.now().strftime('%Y-%m-%d-%H-%M') + f"_{uid}"
        colfile = os.path.join(self.results_dir, f"{base}_label{uid_tag}.png")

        # Save opaque class-color label (analysis-friendly)
        if np.ndim(img) == 3:
            imsave(colfile, label_to_colors(seg - 1, img[:, :, 0] == 0, alpha=255,
                                            colormap=CLASS_PALETTE, color_class_offset=0, do_alpha=False))
        else:
            imsave(colfile, label_to_colors(seg - 1, img == 0, alpha=255,
                                            colormap=CLASS_PALETTE, color_class_offset=0, do_alpha=False))
        logging.info("Saved label PNG to %s", colfile)

        numpyfile = os.path.join(self.results_dir, f"{base}_{uid}.npz")
        settings = np.array([
            int(self.pen_width.get()),
            int(self.crf_down.get()),
            int(self.rf_down.get()),
            int(self.crf_theta.get()),
            int(self.crf_mu.get()),
            1.0,
            int(self.num_scales.get()),
        ])
        lstack = (np.arange(seg.max()) == seg[..., None] - 1).astype(int)
        orig_image = self.orig_image
        if orig_image.ndim > 3:
            orig_image = orig_image[:, :, :3]
        savez_dict = {
            "image": img.astype(np.uint8),
            "orig_image": orig_image.astype(np.uint8),
            "label": lstack.astype(np.uint8),
            "color_doodles": color_doodles.astype(np.uint8),
            "doodles": doodles.astype(np.uint8),
            "settings": settings,
            "classes": np.array(class_label_names, dtype=object),
        }
        if os.path.exists(numpyfile):
            try:
                prev = np.load(numpyfile, allow_pickle=True)
                for k in prev.files:
                    savez_dict[f"0{k}"] = prev[k]
            except Exception:
                pass
        np.savez_compressed(numpyfile, **savez_dict)
        logging.info("Saved NPZ to %s", numpyfile)

        # Copy original into labeled (non-destructive)
        src = os.path.join(self.base_dir, rel)
        dst = os.path.join(self.labeled_dir, rel)
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            logging.info("Copied to labeled: %s", dst)
        except Exception as e:
            logging.warning("Could not copy to labeled: %s", e)

        # Update segmented counter
        self._segmented_relnames.add(rel)
        self._segmented_counter_var.set(f"Segmented: {len(self._segmented_relnames)}")

    def _save_results_only(self):
        if self.current_image is None:
            messagebox.showinfo("Info", "No image loaded.")
            return
        if self.last_overlay_rgba is None:
            messagebox.showinfo("Info", "No segmentation overlay to save. Run segmentation first.")
            return
        if not self.base_dir:
            messagebox.showinfo("Info", "Please select an images folder (Open Folder).")
            return
        rel = self.current_image_rel
        base, ext = os.path.splitext(rel)
        if ext.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
            base = rel
        tgt = os.path.join(self.results_dir, f"{base}_overlay_manualsave.png")
        try:
            comp = Image.alpha_composite(self.current_image.convert("RGBA"), self.last_overlay_rgba).convert("RGB")
            comp.save(tgt)
            messagebox.showinfo("Saved", f"Saved overlay PNG to:\n{tgt}")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))


class _Delta:
    def __init__(self, delta):
        self.delta = delta


if __name__ == "__main__":
    app = DoodlerTkApp()
    app.mainloop()