import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

# Import MobileNet context prediction dependencies
from model_config import MODEL_CONFIG_MOBILENET
from model_loader import load_all_models
from predictor import ImagePredictor


# =============================================================================
# 1. OPTIMIZED OPENCV QUALITY ASSESSMENT PIPELINE
# =============================================================================
class QualityAssessor:
    def __init__(self):
        # Balanced empirical thresholds for real-world & disaster imagery
        self.thresholds = {
            'blur_min': 2.50,           # Filters unusable motion blur
            'sharpness_min': 25.0,      # Forgiving lower bound for edge boundaries
            'clarity_max': 850.0,       # High upper cap to avoid false rejection of sharp rubble/trees
            'brightness_min': 40.0,     # Accepts low-light/shadow disaster scenes
            'brightness_max': 210.0,    # Rejects severely washed-out whiteouts
            'contrast_min': 18.0,       # Ensures sufficient dynamic range
            'noise_max': 32.0,          # Accommodates camera sensor noise
            'exposure_max': 0.45        # Max allowed ratio of clipped white pixels (>240)
        }

    def process(self, image_path):
        filename = os.path.basename(image_path)
        
        if not os.path.exists(image_path):
            return {
                "status": "REJECTED",
                "downstream_ready": False,
                "primary_issue": "File not found.",
                "all_issues": ["File path does not exist."],
                "metrics": {}
            }

        img = cv2.imread(image_path)
        if img is None:
            return {
                "status": "REJECTED",
                "downstream_ready": False,
                "primary_issue": "Corrupted or invalid image format.",
                "all_issues": ["Corrupt or unreadable image file."],
                "metrics": {}
            }

        # Standardize resolution for uniform evaluation
        resized = cv2.resize(img, (512, 512))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        # -----------------------------------------------------------------
        # METRIC CALCULATIONS
        # -----------------------------------------------------------------
        blur_val = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sharpness_val = float(np.mean(np.sqrt(sobelx**2 + sobely**2)))

        brightness_val = float(np.mean(gray))
        contrast_val = float(np.std(gray))
        exposure_val = float(np.sum(gray > 240) / (512.0 * 512.0))

        denoised = cv2.medianBlur(gray, 3)
        noise_val = float(np.mean(cv2.absdiff(gray, denoised)))

        # -----------------------------------------------------------------
        # EVALUATE QUALITY GATES
        # -----------------------------------------------------------------
        reasons = []

        if blur_val < self.thresholds['blur_min']:
            reasons.append(f"Excessive Blur (Blur: {blur_val:.2f} < Min: {self.thresholds['blur_min']})")

        if sharpness_val < self.thresholds['sharpness_min']:
            reasons.append(f"Low Edge Sharpness (Sharpness: {sharpness_val:.2f} < Min: {self.thresholds['sharpness_min']})")
        elif sharpness_val > self.thresholds['clarity_max']:
            reasons.append(f"Unnatural Clutter / Edge Noise (Sharpness: {sharpness_val:.2f} > Max: {self.thresholds['clarity_max']})")

        if brightness_val < self.thresholds['brightness_min']:
            reasons.append(f"Too Dark (Brightness: {brightness_val:.2f} < Min: {self.thresholds['brightness_min']})")
        elif brightness_val > self.thresholds['brightness_max']:
            reasons.append(f"Over-Exposed (Brightness: {brightness_val:.2f} > Max: {self.thresholds['brightness_max']})")

        if contrast_val < self.thresholds['contrast_min']:
            reasons.append(f"Low Contrast (Contrast: {contrast_val:.2f} < Min: {self.thresholds['contrast_min']})")

        if exposure_val > self.thresholds['exposure_max']:
            reasons.append(f"Severe Highlight Glare (Glare Ratio: {exposure_val:.2f} > Max: {self.thresholds['exposure_max']})")

        if noise_val > self.thresholds['noise_max']:
            reasons.append(f"High Sensor Noise (Noise: {noise_val:.2f} > Max: {self.thresholds['noise_max']})")

        if len(reasons) == 0:
            status = "ACCEPTED"
            primary_issue = "Passed quality gate. Suitable for Contextual MobileNet pipeline."
            downstream_ready = True
        else:
            status = "REJECTED"
            primary_issue = reasons[0]
            downstream_ready = False

        return {
            "status": status,
            "downstream_ready": downstream_ready,
            "primary_issue": primary_issue,
            "all_issues": reasons,
            "metrics": {
                "blur": round(blur_val, 2),
                "sharpness": round(sharpness_val, 2),
                "brightness": round(brightness_val, 2),
                "contrast": round(contrast_val, 2),
                "noise": round(noise_val, 2),
                "exposure": round(exposure_val, 2)
            }
        }


# =============================================================================
# 2. INTERACTIVE MULTI-PHOTO SELECTION WORKFLOW
# =============================================================================
def collect_user_images():
    temp_root = tk.Tk()
    temp_root.withdraw()
    temp_root.attributes('-topmost', True)

    image_paths = []
    while True:
        path = filedialog.askopenfilename(
            title=f"Select Photo #{len(image_paths) + 1}",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp *.tiff")]
        )

        if path:
            image_paths.append(path)
            add_more = messagebox.askyesno(
                "Add Another Photo?",
                f"Selected: {os.path.basename(path)}\n\nDo you want to add another photo?"
            )
            if not add_more:
                break
        else:
            break

    temp_root.destroy()
    return image_paths


# =============================================================================
# 3. ROW-BY-ROW SUBPLOT DASHBOARD (PHOTO | QUALITY | CONTEXT)
# =============================================================================
class RowSubplotDashboard:
    def __init__(self, results):
        self.root = tk.Tk()
        self.root.title("Multi-Assessment Subplot Dashboard")
        self.root.geometry("1250x750")

        # Scrollable container setup
        canvas = tk.Canvas(self.root, bg="#F1F5F9")
        scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Title Header
        header = tk.Label(
            scrollable_frame, 
            text="Disaster Image Assessment: Row-by-Row Subplot View", 
            font=("Arial", 16, "bold"), 
            fg="#0F172A", 
            bg="#F1F5F9"
        )
        header.grid(row=0, column=0, columnspan=3, sticky="w", padx=20, pady=(15, 10))

        # Table Column Headers
        th_photo = tk.Label(
            scrollable_frame, 
            text="PHOTO SUBPLOT", 
            font=("Arial", 11, "bold"), 
            bg="#CBD5E1", 
            fg="#1E293B", 
            width=22, 
            pady=6
        )
        th_photo.grid(row=1, column=0, padx=(20, 5), pady=5, sticky="ew")

        th_quality = tk.Label(
            scrollable_frame, 
            text="QUALITY ASSESSMENT SUBPLOT", 
            font=("Arial", 11, "bold"), 
            bg="#CBD5E1", 
            fg="#1E293B", 
            width=45, 
            pady=6
        )
        th_quality.grid(row=1, column=1, padx=5, pady=5, sticky="ew")

        th_context = tk.Label(
            scrollable_frame, 
            text="CONTEXT PREDICTION SUBPLOT", 
            font=("Arial", 11, "bold"), 
            bg="#CBD5E1", 
            fg="#1E293B", 
            width=55, 
            pady=6
        )
        th_context.grid(row=1, column=2, padx=(5, 20), pady=5, sticky="ew")

        # Render Rows Dynamically
        for idx, item in enumerate(results, start=2):
            # --- COLUMN 1: PHOTO ---
            cell_photo = tk.LabelFrame(scrollable_frame, bg="#FFFFFF", bd=1, relief="solid")
            cell_photo.grid(row=idx, column=0, padx=(20, 5), pady=8, sticky="nsew")

            fn_lbl = tk.Label(
                cell_photo, 
                text=item['filename'], 
                font=("Arial", 9, "bold"), 
                bg="#FFFFFF", 
                fg="#0F172A", 
                wraplength=160
            )
            fn_lbl.pack(padx=5, pady=(5, 2))

            try:
                pil_img = Image.open(item['path'])
                pil_img.thumbnail((160, 160))
                tk_img = ImageTk.PhotoImage(pil_img)
                img_lbl = tk.Label(cell_photo, image=tk_img, bg="#FFFFFF")
                img_lbl.image = tk_img
                img_lbl.pack(padx=5, pady=5)
            except Exception:
                err_lbl = tk.Label(cell_photo, text="[Image Error]", bg="#FEE2E2", fg="#991B1B", width=18, height=8)
                err_lbl.pack(padx=5, pady=5)

            # --- COLUMN 2: QUALITY SUBPLOT ---
            q = item['quality']
            status_color = "#15803D" if q['status'] == "ACCEPTED" else "#B91C1C"
            cell_quality = tk.LabelFrame(scrollable_frame, bg="#FFFFFF", bd=1, relief="solid")
            cell_quality.grid(row=idx, column=1, padx=5, pady=8, sticky="nsew")

            q_status = tk.Label(cell_quality, text=f"STATUS: {q['status']}", font=("Arial", 11, "bold"), fg=status_color, bg="#FFFFFF")
            q_status.pack(anchor="w", padx=10, pady=(10, 2))

            q_diag = tk.Label(cell_quality, text=f"Diagnosis: {q['primary_issue']}", font=("Arial", 9), fg="#334155", bg="#FFFFFF", wraplength=320, justify="left")
            q_diag.pack(anchor="w", padx=10, pady=(0, 8))

            if q['metrics']:
                m = q['metrics']
                m_text = (
                    f"Blur: {m.get('blur', 'N/A')}\n"
                    f"Sharpness: {m.get('sharpness', 'N/A')}\n"
                    f"Brightness: {m.get('brightness', 'N/A')}\n"
                    f"Contrast: {m.get('contrast', 'N/A')}\n"
                    f"Noise: {m.get('noise', 'N/A')}\n"
                    f"Glare Ratio: {m.get('exposure', 'N/A')}"
                )
                m_lbl = tk.Label(
                    cell_quality, 
                    text=m_text, 
                    font=("Consolas", 8), 
                    fg="#475569", 
                    bg="#F8FAFC", 
                    justify="left", 
                    relief="groove", 
                    bd=1, 
                    padx=6, 
                    pady=4
                )
                m_lbl.pack(anchor="w", padx=10, pady=(0, 10))

            # --- COLUMN 3: CONTEXT SUBPLOT ---
            cell_context = tk.LabelFrame(scrollable_frame, bg="#FFFFFF", bd=1, relief="solid")
            cell_context.grid(row=idx, column=2, padx=(5, 20), pady=8, sticky="nsew")

            if item['context'] is not None:
                ctx_lines = [f"• {k:<12}: Class {v['predicted_index']} ({v['confidence']*100:.1f}%)" for k, v in item['context'].items()]
                ctx_text = "\n".join(ctx_lines)
                c_lbl = tk.Label(cell_context, text=ctx_text, font=("Consolas", 9), fg="#0F172A", bg="#FFFFFF", justify="left")
                c_lbl.pack(anchor="w", padx=10, pady=10)
            else:
                skip_lbl = tk.Label(
                    cell_context, 
                    text="[!] CONTEXT SKIPPED\n\nPhoto was rejected by quality gate.", 
                    font=("Arial", 9, "bold"), 
                    fg="#991B1B", 
                    bg="#FEE2E2", 
                    justify="center", 
                    pady=15
                )
                skip_lbl.pack(fill="both", expand=True, padx=10, pady=10)

    def show(self):
        self.root.mainloop()


# =============================================================================
# 4. MAIN EXECUTION PIPELINE
# =============================================================================
def main():
    selected_paths = collect_user_images()

    if not selected_paths:
        print("No photos were selected.")
        return

    print("Loading MobileNet models...")
    models = load_all_models(
        MODEL_CONFIG_MOBILENET,
        models_dir=r"I:\EEE\FYP_EE405\Contextual_Study\Context_MobileNet_550\results",
        device="cpu"
    )
    context_predictor = ImagePredictor(models)
    quality_assessor = QualityAssessor()

    batch_results = []

    for path in selected_paths:
        filename = os.path.basename(path)
        
        # 1. Quality Gate Check
        q_res = quality_assessor.process(path)

        # 2. Context Prediction Pass (Triggered ONLY if Quality is ACCEPTED)
        if q_res['status'] == "ACCEPTED":
            c_res = context_predictor.predict(path)
        else:
            c_res = None

        batch_results.append({
            "filename": filename,
            "path": path,
            "quality": q_res,
            "context": c_res
        })

    # Launch GUI Subplot Dashboard
    dashboard = RowSubplotDashboard(batch_results)
    dashboard.show()


if __name__ == "__main__":
    main()