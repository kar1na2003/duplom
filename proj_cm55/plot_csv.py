import glob
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ---------------- Settings / meaning of m0/m1/m2 ----------------
# У твоєму пайплайні MCU повертає m0/m1/m2 — їхній зміст залежить від алгоритму.
# Тут ми даємо "людські" назви, які UI покаже.
METRIC_LABELS = {
    "invert": ("changed_px", "-", "-"),

    "roberts": ("edge_px", "-", "-"),
    "sobel": ("edge_px", "-", "-"),
    "laplacian": ("edge_px", "-", "-"),
    "canny_lite": ("edge_px", "strong_edge_px", "-"),

    "otsu_binary": ("fg_px", "threshold", "-"),
    "erode": ("fg_px", "-", "-"),
    "dilate": ("fg_px", "-", "-"),
    "silhouette_outline": ("edge_px", "perimeter_px", "-"),

    "contrast_stretch": ("min_in", "max_in", "-"),
    "hist_equalize": ("entropy_x1000", "-", "-"),
    "gauss_blur": ("energy_x1000", "-", "-"),
    "unsharp": ("energy_x1000", "-", "-"),

    "dog_blobs": ("blob_px", "blob_count", "-"),

    "hog_vis": ("hog_energy", "cells", "-"),

    "orb_fast_kp": ("kp_count", "avg_score", "-"),
    "brisk_fast_kp": ("kp_count", "avg_score", "-"),
    "sift_dog_kp": ("kp_count", "avg_score", "-"),
    "surf_hessian_kp": ("kp_count", "avg_score", "-"),
}


def guess_latest_csv():
    # пробує знайти останній лог
    candidates = []
    for pat in ("logs_overlap/run_*.csv", "logs_v2/run_*.csv", "logs*/run_*.csv"):
        candidates += glob.glob(pat)
    if not candidates:
        return None
    candidates.sort(key=lambda p: Path(p).stat().st_mtime, reverse=True)
    return candidates[0]


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"image", "algo", "proc_us_total", "tiles", "m0", "m1", "m2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    # numeric
    for c in ["proc_us_total", "tiles", "m0", "m1", "m2"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    df["proc_ms_total"] = df["proc_us_total"] / 1000.0
    df["proc_ms_per_tile"] = df["proc_ms_total"] / df["tiles"].clip(lower=1)

    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    # зведення по алгоритмах
    s = df.groupby("algo").agg(
        runs=("image", "count"),
        tiles_mean=("tiles", "mean"),
        tiles_max=("tiles", "max"),
        total_ms_mean=("proc_ms_total", "mean"),
        total_ms_p95=("proc_ms_total", lambda x: x.quantile(0.95)),
        tile_ms_mean=("proc_ms_per_tile", "mean"),
        m0_mean=("m0", "mean"),
        m1_mean=("m1", "mean"),
        m2_mean=("m2", "mean"),
    ).reset_index()

    # додамо “людські” назви метрик
    def label_for(algo, idx):
        tup = METRIC_LABELS.get(algo, ("m0", "m1", "m2"))
        return tup[idx] if idx < 3 else f"m{idx}"

    s["m0_name"] = s["algo"].apply(lambda a: label_for(a, 0))
    s["m1_name"] = s["algo"].apply(lambda a: label_for(a, 1))
    s["m2_name"] = s["algo"].apply(lambda a: label_for(a, 2))

    # сортуємо: повільні зверху
    s = s.sort_values("total_ms_mean", ascending=False)
    return s


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MCU Vision Report (CSV)")
        self.geometry("1250x750")

        self.df = None
        self.sumdf = None
        self.csv_path = None

        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=10, pady=8)

        self.path_var = tk.StringVar(value="")
        ttk.Label(top, text="CSV:").pack(side="left")
        ttk.Entry(top, textvariable=self.path_var, width=80).pack(side="left", padx=6)
        ttk.Button(top, text="Browse...", command=self.on_browse).pack(side="left")
        ttk.Button(top, text="Load", command=self.on_load).pack(side="left", padx=6)

        # metric selector
        ttk.Label(top, text="Plot:").pack(side="left", padx=(20, 4))
        self.plot_var = tk.StringVar(value="total_ms_mean")
        self.plot_combo = ttk.Combobox(
            top, textvariable=self.plot_var, width=18, state="readonly",
            values=[
                "total_ms_mean", "total_ms_p95", "tile_ms_mean",
                "tiles_mean", "tiles_max",
                "m0_mean", "m1_mean", "m2_mean",
            ]
        )
        self.plot_combo.pack(side="left")
        ttk.Button(top, text="Update plot", command=self.update_plot).pack(side="left", padx=6)

        main = ttk.Frame(self)
        main.pack(fill="both", expand=True, padx=10, pady=8)

        # Left: table
        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)

        cols = [
            "algo", "runs",
            "total_ms_mean", "tile_ms_mean",
            "tiles_mean", "tiles_max",
            "m0_mean", "m1_mean", "m2_mean",
            "m0_name", "m1_name", "m2_name"
        ]
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=22)
        for c in cols:
            self.tree.heading(c, text=c)
            if c in ("algo", "m0_name", "m1_name", "m2_name"):
                self.tree.column(c, width=150, anchor="w")
            else:
                self.tree.column(c, width=105, anchor="e")

        vsb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="left", fill="y")

        # Right: plot
        right = ttk.Frame(main)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))

        self.fig = Figure(figsize=(6.5, 5.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Load a CSV to see plot")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # bottom: info for selection
        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=10, pady=(0, 10))

        self.sel_var = tk.StringVar(value="Select a row to see details…")
        ttk.Label(bottom, textvariable=self.sel_var).pack(side="left")

        self.tree.bind("<<TreeviewSelect>>", self.on_select)

        # auto-load latest if exists
        latest = guess_latest_csv()
        if latest:
            self.path_var.set(latest)

    def on_browse(self):
        p = filedialog.askopenfilename(
            title="Choose CSV log",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if p:
            self.path_var.set(p)

    def on_load(self):
        p = self.path_var.get().strip()
        if not p:
            messagebox.showerror("Error", "Please choose a CSV file.")
            return
        try:
            df = load_csv(p)
            sumdf = summarize(df)
        except Exception as e:
            messagebox.showerror("Error loading CSV", str(e))
            return

        self.csv_path = p
        self.df = df
        self.sumdf = sumdf

        self.populate_table()
        self.update_plot()
        self.sel_var.set(f"Loaded: {p} | rows={len(df)} algos={sumdf.shape[0]}")

    def populate_table(self):
        for i in self.tree.get_children():
            self.tree.delete(i)

        if self.sumdf is None:
            return

        for _, r in self.sumdf.iterrows():
            vals = [
                r["algo"],
                int(r["runs"]),
                f"{r['total_ms_mean']:.2f}",
                f"{r['tile_ms_mean']:.3f}",
                f"{r['tiles_mean']:.2f}",
                int(r["tiles_max"]),
                f"{r['m0_mean']:.2f}",
                f"{r['m1_mean']:.2f}",
                f"{r['m2_mean']:.2f}",
                r["m0_name"], r["m1_name"], r["m2_name"]
            ]
            self.tree.insert("", "end", values=vals)

    def update_plot(self):
        if self.sumdf is None:
            return

        key = self.plot_var.get()
        if key not in self.sumdf.columns:
            messagebox.showerror("Plot error", f"Unknown plot key: {key}")
            return

        data = self.sumdf.copy()
        # for names columns: skip plot
        if data[key].dtype == object:
            return

        self.ax.clear()
        self.ax.set_title(f"{key} by algo")
        self.ax.set_xlabel("algo")
        self.ax.set_ylabel(key)

        # take top 15 for readability
        top = data.sort_values(key, ascending=False).head(15)
        self.ax.bar(top["algo"], top[key])
        self.ax.tick_params(axis="x", rotation=60)
        self.fig.tight_layout()
        self.canvas.draw()

    def on_select(self, _evt):
        if self.sumdf is None:
            return
        sel = self.tree.selection()
        if not sel:
            return
        item = self.tree.item(sel[0])
        vals = item["values"]
        # vals order matches insert: algo,runs,total_ms_mean,tile_ms_mean,tiles_mean,tiles_max,m0_mean,m1_mean,m2_mean,m0_name,m1_name,m2_name
        algo = vals[0]
        msg = (
            f"Algo={algo} | runs={vals[1]} | total_ms_mean={vals[2]} | tile_ms_mean={vals[3]} | "
            f"tiles_mean={vals[4]} | tiles_max={vals[5]} | "
            f"{vals[9]}={vals[6]}, {vals[10]}={vals[7]}, {vals[11]}={vals[8]}"
        )
        self.sel_var.set(msg)


if __name__ == "__main__":
    app = App()
    app.mainloop()