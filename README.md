# Doodler TK — Minimal Two-Panel GUI (Tkinter)

Interactive, lightweight image-segmentation GUI for labeling shorelines (or any classes) on satellite imagery. Designed for rapid annotation + instant model-assisted overlays—perfect for **Coastal Erosion & Flood Risk Mapping** workflows.

> **How it helps**  
> Use doodles to hint class regions, run segmentation, and export overlays/labels. Compare coastlines across dates to track **erosion, land loss, and flood-risk** areas for disaster preparedness and planning.

---

## ✨ Features

- **Zero clutter UI:** Two panels — **Left**: draw doodles on the input image; **Right**: segmentation overlay preview.
- **Folder-first workflow:** `Open Folder` sets your imagery root; app auto-creates sibling `results/` and `labeled/` inside it.
- **Image-scoped:** `Open Image` dialog defaults to your chosen folder.
- **Segmentation engine:** Uses `doodler_engine` to turn doodles into masks.
- **Hidden settings:** Sensible defaults (override via `my_defaults.py` if you have one).
- **One-click actions:** **Run Segmentation**, **Undo**, **Clear**, **Save** (overlay).
- **Consistent class colors:** Plotly palettes (falls back if Plotly isn’t installed).
- **No default splash/logo** — jumps straight into work.

---

## 📦 Install

> Python **3.9–3.12** recommended.

```bash
# 1) Create & activate a virtual environment (example: Windows PowerShell)
python -m venv .venv
. .venv/Scripts/Activate.ps1

# 2) Install dependencies
pip install pillow numpy plotly

# 3) Install doodler_engine (required)
# If you have a local/priv package, install accordingly, e.g.:
# pip install -e path/to/doodler_engine
# or
# pip install doodler-engine   # (if published to PyPI)
```

> **Tkinter note:** Tkinter ships with most Python distributions. If you see errors like `No module named _tkinter`, install your OS’s Tk package or re-install Python with Tcl/Tk support.

---

## 🗂️ Project Files

```
repo/
├─ doodler_tk.py          # the GUI app (run this)
├─ README.md              # this file
├─ classes.txt            # optional; one class per line (e.g., water, land, beach)
├─ my_defaults.py         # optional; override hyperparameters (see below)
└─ app_files/
   └─ logs/               # auto-created; session logs
```

**Optional** `classes.txt` example:

```
water
land
beach
```

**Optional** `my_defaults.py` example:

```python
DEFAULT_PEN_WIDTH = 2
DEFAULT_CRF_DOWNSAMPLE = 2
DEFAULT_RF_DOWNSAMPLE = 4
DEFAULT_CRF_THETA = 5
DEFAULT_CRF_MU = 5
DEFAULT_NUMSCALES = 3
```

---

## ▶️ Run

```bash
python doodler_tk.py
```

1. Click **Open Folder** → choose your imagery root (e.g., a directory of `.jpg/.jpeg`).  
   - App ensures `<your_folder>/results/` and `<your_folder>/labeled/` exist.  
2. Click **Open Image** → pick an image inside that folder.  
3. Choose a **Class** (radio buttons), adjust **Pen** width if needed.  
4. **Draw** on the left panel (click-drag).  
   - Mouse wheel = **Zoom** (both panels).  
5. Click **Run Segmentation** → preview appears on the right panel.  
6. Click **Save** → exports a composited overlay PNG into `results/`.

---

## 💾 Outputs

- **Overlay PNG** (label colors blended on the original) → `results/<image>_label<timestamp>_<user>.png`
- **NPZ bundle** → `results/<image>_<user>.npz` containing:
  - `image`, `orig_image`, `label` (one-hot), `color_doodles`, `doodles`, `settings`, `classes`
- **Original copy** → `labeled/<image>` (non-destructive copy for bookkeeping)
- **Manual Save Overlay** → `results/<image>_overlay_manualsave.png`

---

## 🧭 Controls

- **Draw:** Left mouse drag on left canvas  
- **Undo:** Restores previous doodle state  
- **Clear:** Removes all doodles  
- **Zoom:** Mouse wheel on either panel  
- **Classes:** Pick via radio buttons; color swatch shown beside each class  
- **User ID:** Free-text tag included in file names (set at top bar)

---

## ⚙️ Under the Hood

Depends on functions from **`doodler_engine`**:
- `show_segmentation(...)`
- `label_to_colors(...)`, `seg_pil(...)`, `imsave(...)`, `imread(...)`
- `convert_integer_class_to_color(...)`

Color palettes: Plotly (`px.colors.qualitative.G10` / `Light24`) or fallbacks.

---

## 🌊 Coastal Erosion & Flood Risk Mapping

**Goal:** Detect and track shoreline change from Google Maps / satellite imagery.

**Workflow:**
1. **Collect imagery** across dates for AOIs.  
2. **Label shorelines** with Doodler TK + segmentation.  
3. **Extract vectors** → shoreline polylines, erosion/accretion.  
4. **Compare** to baseline & hydrodynamic layers.  
5. **Publish** for **disaster preparedness**.

---

## 🧪 Troubleshooting

- **`doodler_engine` not found** → install it (`pip install -e path/to/doodler_engine`).  
- **Blank canvases** → resize window or reload image.  
- **Classes mismatch** → ensure `classes.txt` <= palette size.  
- **Tkinter missing** → reinstall Python with Tcl/Tk.

---

## 🗺️ Folder Strategy

```
<imagery_folder>/
├─ 2020/
│  ├─ siteA_2020_01.jpg
├─ 2024/
│  ├─ siteA_2024_02.jpg
├─ results/   # overlays + NPZ
└─ labeled/   # original copies
```
