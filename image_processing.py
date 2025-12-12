import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import os, json
from datetime import datetime
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from PIL import Image

# ----------------------------------------------------------
# IMAGE FORGERY COMPARISON
# ----------------------------------------------------------
def compare_images(original_path, altered_path, out_dir="reports"):
    os.makedirs(out_dir, exist_ok=True)

    orig = cv2.imread(original_path)
    alt = cv2.imread(altered_path)

    if orig is None or alt is None:
        raise ValueError("Could not load images")

    if orig.shape != alt.shape:
        alt = cv2.resize(alt, (orig.shape[1], orig.shape[0]))

    gray_o = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    gray_a = cv2.cvtColor(alt, cv2.COLOR_BGR2GRAY)

    score, diff = ssim(gray_o, gray_a, full=True)
    diff = (diff * 255).astype("uint8")
    forg = (1 - score) * 100

    timestamp = str(datetime.now().timestamp())

    # ---------------- HEATMAP ----------------
    heat_path = os.path.join(out_dir, f"heat_{timestamp}.png")
    heat = cv2.applyColorMap(255 - diff, cv2.COLORMAP_JET)
    cv2.imwrite(heat_path, heat)

    # ---------------- FORGERY OUTLINE ----------------
    outline_path = os.path.join(out_dir, f"marked_{timestamp}.png")
    thresh = cv2.threshold(diff, 180, 255, cv2.THRESH_BINARY_INV)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    outline = orig.copy()

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Draw bounding box
        cv2.rectangle(outline, (x, y), (x + w, y + h), (0, 255, 0), 3)

        # Label the difference region
        cv2.putText(outline, "Difference", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Arrow pointing to the altered area
        cv2.arrowedLine(outline, (x - 20, y - 20), (x, y), (0, 255, 0), 2)

    cv2.imwrite(outline_path, outline)

    # Return paths in URL-friendly format (starting with /reports/)
    return (
        score > 0.90,
        f"/reports/{os.path.basename(heat_path)}",
        f"/reports/{os.path.basename(outline_path)}",
        score,
        forg
    )


# ----------------------------------------------------------
# PDF + JSON REPORT
# ----------------------------------------------------------
def create_report_and_save_json(roll, name, orig_path, altered_path,
                                 heat_path, outline_path,
                                 ssim_score, forgery_percent, deepfake_score,
                                 out_dir="reports"):

    os.makedirs(out_dir, exist_ok=True)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"report_{roll}_{ts_file}"

    pdf_file = f"{base}.pdf"
    json_file = f"{base}.json"

    pdf_path = os.path.join(out_dir, pdf_file)
    json_path = os.path.join(out_dir, json_file)

    c = canvas.Canvas(pdf_path, pagesize=A4)
    W, H = A4

    # --- Helper to add image (with RGBA/P to RGB fix) ---
    def add_img(label, path, x, y):
        # Determine the correct local path for opening
        if path.startswith('/reports/'):
            # Convert URL path to local file path
            real_path = path.replace("/reports/", f"{out_dir}/")
        else:
            # Assume it's already a local path (like static/uploads/...)
            real_path = path

        if not os.path.exists(real_path):
            return
            
        img = Image.open(real_path)
        img.thumbnail((250, 250))
        
        # 💥 FIX: Convert RGBA or P to RGB to avoid "cannot write mode ... as JPEG"
        if img.mode == 'RGBA' or img.mode == 'P': 
            img = img.convert('RGB')

        # Create a temporary filename, ensuring it's a JPEG
        temp_file_name = "tmp_" + os.path.basename(real_path).split('.')[0] + ".jpg"
        temp_path = os.path.join(out_dir, temp_file_name)
        
        img.save(temp_path) 

        c.setFont("Helvetica-Bold", 12)
        c.drawString(x, y + 260, label)
        c.drawImage(temp_path, x, y, width=250, height=250)
    # --- End Helper ---

    # Header
    c.setFont("Helvetica-Bold", 22)
    c.drawString(40, H - 40, "Image Forgery Detection Report")

    c.setFont("Helvetica", 10)
    c.drawString(40, H - 60, f"Generated On: {ts}")
    c.drawString(40, H - 75, f"Report ID: {base}")
    c.line(40, H - 85, W - 40, H - 85)

    # Student Info
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, H - 110, "Student Details")
    c.setFont("Helvetica", 12)
    c.drawString(60, H - 130, f"• Name: {name}")
    c.drawString(60, H - 150, f"• Roll No: {roll}")

    # Summary
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, H - 185, "Forgery Analysis Summary")
    c.setFont("Helvetica", 12)
    c.drawString(60, H - 205, f"• SSIM Score: {ssim_score:.4f}")
    c.drawString(60, H - 225, f"• Forgery Percentage: {forgery_percent:.2f}%")
    c.drawString(60, H - 245, f"• Deepfake Score: {deepfake_score:.3f}")

    # Insert images (Original Image and Submitted Image are local paths)
    add_img("Original Image", orig_path, 40, H - 560)
    add_img("Submitted Image", altered_path, 320, H - 560)

    c.showPage()

    # Page 2 visual analysis (Heatmap and Outline are /reports/ paths)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(40, H - 40, "Forgery Visual Analysis")

    add_img("Heatmap – Difference Intensity", heat_path, 40, H - 560)
    add_img("Marked Forged Regions", outline_path, 320, H - 560)

    c.save()

    # Save JSON
    metadata = {
        "roll": roll,
        "name": name,
        "timestamp": ts,
        "metrics": {
            "ssim": float(ssim_score),
            "forgery_percent": float(forgery_percent),
            "deepfake_score": float(deepfake_score)
        },
        "files": {
            "pdf": pdf_file,
            "json": json_file,
            "heatmap": heat_path,
            "outline": outline_path
        }
    }

    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return pdf_file, json_file


# ----------------------------------------------------------
# READ REPORT LIST
# ----------------------------------------------------------
def get_reports_list(out_dir="reports"):
    reports = []

    if not os.path.exists(out_dir):
        return []

    # Filter only PDF files
    for fname in sorted(os.listdir(out_dir), reverse=True):
        if fname.lower().endswith(".pdf"):
            full = os.path.join(out_dir, fname)
            # Check if the file exists before attempting to stat it
            if os.path.exists(full):
                 stat = os.stat(full)

                 reports.append({
                     "name": fname,
                     "size_kb": round(stat.st_size / 1024, 1),
                     "mtime": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                 })

    return reports