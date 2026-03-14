from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from currency_detector.detector import CurrencyDetector


class CurrencyDetectionApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Fake Currency Detection")
        self.root.geometry("1280x860")
        self.root.minsize(1080, 760)

        self.detector = CurrencyDetector()
        self.reference_path = ""
        self.test_path = ""
        self.image_refs: list[ImageTk.PhotoImage] = []

        self._build_layout()

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)

        header = ttk.Label(
            container,
            text="Counterfeit Currency Detection Using SSIM",
            font=("Segoe UI", 18, "bold"),
        )
        header.pack(anchor="w")

        subheader = ttk.Label(
            container,
            text="Compare a reference note against a test image using OpenCV preprocessing and structural similarity.",
            wraplength=900,
        )
        subheader.pack(anchor="w", pady=(4, 16))

        controls = ttk.Frame(container)
        controls.pack(fill="x", pady=(0, 16))

        ttk.Button(controls, text="Select Reference", command=self._pick_reference).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(controls, text="Select Test Image", command=self._pick_test).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(controls, text="Run Detection", command=self._run_detection).grid(row=0, column=2, padx=(0, 8))

        self.reference_label = ttk.Label(controls, text="Reference: not selected")
        self.reference_label.grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0))

        self.test_label = ttk.Label(controls, text="Test image: not selected")
        self.test_label.grid(row=2, column=0, columnspan=3, sticky="w")

        result_frame = ttk.LabelFrame(container, text="Detection Summary", padding=16)
        result_frame.pack(fill="x", pady=(0, 16))

        self.score_var = tk.StringVar(value="Similarity Score: -")
        self.decision_var = tk.StringVar(value="Decision: -")
        self.regions_var = tk.StringVar(value="Flagged Regions: -")
        self.message_var = tk.StringVar(value="Status: waiting for input")

        ttk.Label(result_frame, textvariable=self.score_var, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(result_frame, textvariable=self.decision_var, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(6, 0))
        ttk.Label(result_frame, textvariable=self.regions_var).pack(anchor="w", pady=(6, 0))
        ttk.Label(result_frame, textvariable=self.message_var, wraplength=1100).pack(anchor="w", pady=(6, 0))

        preview_frame = ttk.Frame(container)
        preview_frame.pack(fill="both", expand=True)

        self.preview_labels = []
        titles = ["Reference Regions", "Test Regions", "Difference Heatmap", "Threshold Mask"]
        for index, title in enumerate(titles):
            panel = ttk.LabelFrame(preview_frame, text=title, padding=8)
            panel.grid(row=index // 2, column=index % 2, sticky="nsew", padx=8, pady=8)
            preview = ttk.Label(panel, text="No image loaded", anchor="center")
            preview.pack(fill="both", expand=True)
            self.preview_labels.append(preview)

        for row in range(2):
            preview_frame.rowconfigure(row, weight=1)
        for column in range(2):
            preview_frame.columnconfigure(column, weight=1)

    def _pick_reference(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Reference Currency Image",
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")],
        )
        if path:
            self.reference_path = path
            self.reference_label.config(text=f"Reference: {path}")

    def _pick_test(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Test Currency Image",
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")],
        )
        if path:
            self.test_path = path
            self.test_label.config(text=f"Test image: {path}")

    def _run_detection(self) -> None:
        if not self.reference_path or not self.test_path:
            messagebox.showwarning("Missing images", "Select both a reference image and a test image.")
            return

        try:
            result = self.detector.detect(self.reference_path, self.test_path)
        except Exception as exc:
            messagebox.showerror("Detection failed", str(exc))
            return

        self.score_var.set(f"Similarity Score: {result.score:.4f}")
        self.decision_var.set(f"Decision: {result.decision}")
        self.regions_var.set(f"Flagged Regions: {result.differences_found}")
        self.message_var.set(f"Status: {result.message}")

        self._render_previews(
            [
                result.reference_preview,
                result.test_preview,
                result.diff_preview,
                result.mask_preview,
            ]
        )

    def _render_previews(self, images: list) -> None:
        self.image_refs.clear()

        for label, image in zip(self.preview_labels, images):
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image).resize((500, 220))
            tk_image = ImageTk.PhotoImage(pil_image)
            label.config(image=tk_image, text="")
            label.image = tk_image
            self.image_refs.append(tk_image)


def launch_app() -> None:
    root = tk.Tk()
    style = ttk.Style()
    style.theme_use("clam")
    CurrencyDetectionApp(root)
    root.mainloop()

