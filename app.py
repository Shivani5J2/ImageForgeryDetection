import os
import cv2
from flask import Flask, request, render_template, redirect, url_for, send_file, jsonify, send_from_directory
from image_processing import (
    compare_images,
    create_report_and_save_json,
    get_reports_list
)
from PIL import Image
import numpy as np
import face_recognition
import time

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
STUDENT_FOLDER = 'static/students'
REPORT_FOLDER = 'reports'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['STUDENT_FOLDER'] = STUDENT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STUDENT_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

students = {}  # roll → {name, photo_path}
MAX_STUDENTS = 40


# --------------------------
# HOME PAGE
# --------------------------
@app.route('/')
def index():
    return render_template('index.html', students=students)


# --------------------------
# REGISTER STUDENT
# --------------------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        roll = request.form['roll_no']
        photo = request.files['photo']

        if len(students) >= MAX_STUDENTS:
            return "Maximum student limit reached", 400

        if not photo:
            return "No photo uploaded", 400

        save_path = os.path.join(STUDENT_FOLDER, f"{roll}.jpg")
        photo.save(save_path)

        students[roll] = {'name': name, 'photo_path': save_path}

        return redirect('/')
    return render_template('register.html')


# --------------------------
# DETECT FORGERY
# --------------------------
@app.route('/detect', methods=['GET', 'POST'])
def detect():
    if request.method == 'POST':
        roll = request.form['roll_no']
        if roll not in students:
            return "Student not found", 400

        altered_img = request.files['altered_image']
        # The file extension should be handled to ensure it is always saved correctly
        # We enforce .jpg here, but the image_processing function will handle conversion if needed
        altered_path = os.path.join(UPLOAD_FOLDER, f"altered_{roll}.jpg")
        altered_img.save(altered_path)

        original_path = students[roll]['photo_path']

        # Pass the local paths and get back URL-friendly paths for heat/outline
        identical, heat_path, outline_path, ssim, forgery = compare_images(
            original_path, altered_path, out_dir=REPORT_FOLDER
        )

        pdf_name, json_name = create_report_and_save_json(
            roll, students[roll]['name'], original_path, altered_path,
            heat_path, outline_path, ssim, forgery, 0.0, REPORT_FOLDER
        )

        return render_template(
            "result.html",
            result="Match Found" if forgery < 10 else "Forgery Detected",
            ssim=round(ssim, 4),
            forgery=int(forgery),
            heat=heat_path,
            outline=outline_path,
            pdf=f"reports/{pdf_name}",
            report_json=f"reports/{json_name}"
        )

    return render_template('detect.html', students=students)


# --------------------------
# DELETE STUDENT
# --------------------------
@app.route('/delete/<roll>')
def delete_student(roll):
    if roll in students:
        path = students[roll]['photo_path']
        if os.path.exists(path):
            os.remove(path)
        del students[roll]
    return redirect('/')


# --------------------------
# VIEW STUDENT
# --------------------------
@app.route('/view/<roll>')
def view_student(roll):
    if roll not in students:
        return "Student not found", 404
    return render_template("view_student.html", roll=roll, student=students[roll])


# --------------------------
# EDIT STUDENT
# --------------------------
@app.route('/edit/<roll>', methods=['GET', 'POST'])
def edit_student(roll):
    if roll not in students:
        return "Student not found", 404

    if request.method == 'POST':
        students[roll]['name'] = request.form['name']

        new_photo = request.files.get('photo')
        if new_photo:
            save_path = os.path.join(STUDENT_FOLDER, f"{roll}.jpg")
            new_photo.save(save_path)
            students[roll]['photo_path'] = save_path

        return redirect('/')

    return render_template("edit_student.html", roll=roll, student=students[roll])


# --------------------------
# LIVE FACECAM
# --------------------------
@app.route('/facecam')
def facecam():
    return render_template('facecam.html', students=students)


@app.route('/compare_live_face', methods=['POST'])
def compare_live_face():
    try:
        roll = request.form['roll_no']
        img_file = request.files['image']

        if roll not in students:
            return jsonify({'match': False, 'error': 'Student not found'})

        registered = students[roll]['photo_path']

        # Save live snapshot
        live_path = os.path.join(UPLOAD_FOLDER, "live.jpg")
        img_file.save(live_path)

        # Load images
        reg_img = face_recognition.load_image_file(registered)
        live_img = face_recognition.load_image_file(live_path)

        reg_enc = face_recognition.face_encodings(reg_img)
        live_enc = face_recognition.face_encodings(live_img)

        if not reg_enc:
            return jsonify({'match': False, 'error': 'No face in registered image'})
        if not live_enc:
            return jsonify({'match': False, 'error': 'No face detected in live camera'})

        # Compare
        match = bool(face_recognition.compare_faces([reg_enc[0]], live_enc[0])[0])

        return jsonify({'match': match})

    except Exception as e:
        return jsonify({'match': False, 'error': str(e)})


def _dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def eye_aspect_ratio(eye_pts):
    # eye_pts: list of (x,y) 6 points (approx from face_recognition)
    # Use vertical / horizontal distances similar to EAR.
    # choose pairs by index (face_recognition ordering may vary but works practically)
    A = _dist(eye_pts[1], eye_pts[5])
    B = _dist(eye_pts[2], eye_pts[4])
    C = _dist(eye_pts[0], eye_pts[3])
    if C == 0: return 0.0
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(top_lip, bottom_lip):
    # approximate mouth open height / width
    top = np.mean(top_lip, axis=0)
    bottom = np.mean(bottom_lip, axis=0)
    left = np.array(top_lip[0])
    right = np.array(top_lip[-1])
    width = np.linalg.norm(right - left)
    height = np.linalg.norm(top - bottom)
    if width == 0: return 0.0
    return height / width

@app.route('/liveness_action', methods=['POST'])
def liveness_action():
    import face_recognition as fr
    import numpy as np
    from PIL import Image

    try:
        roll = request.form.get('roll_no', '').strip()
        action = request.form.get('action', 'BLINK').upper()

        if roll == '' or roll not in students:
            return jsonify({'success': False, 'error': 'Student not found'})

        # --- Collect uploaded frames ---
        files = []
        for key in ('image1', 'image2', 'image3'):
            f = request.files.get(key)
            if f:
                files.append(f)

        if not files:
            return jsonify({'success': False, 'error': 'No frames received'})

        # --- Convert PIL → numpy RGB exactly ---
        frames = []
        for f in files:
            img = Image.open(f.stream).convert('RGB')
            frames.append(np.array(img))  # KEEP RGB (face_recognition format)

        # --- Get landmarks from frame 1 ---
        lm_list = fr.face_landmarks(frames[0])
        if not lm_list:
            return jsonify({'success': False, 'error': 'No face detected'})
        lm = lm_list[0]

        debug = {}

        # ----------- Helper Functions (repeated, but needed here for scope) -------------
        def dist(a, b):
            return np.linalg.norm(np.array(a) - np.array(b))

        def eye_aspect_ratio(eye):
            if len(eye) < 6: return 0
            A = dist(eye[1], eye[5])
            B = dist(eye[2], eye[4])
            C = dist(eye[0], eye[3])
            if C == 0: return 0
            return (A+B) / (2*C)

        def mouth_aspect_ratio(top, bottom):
            if not top or not bottom:  
                return 0
            t = np.mean(top, axis=0)
            b = np.mean(bottom, axis=0)
            width = dist(top[0], top[-1])
            height = dist(t, b)
            if width == 0: return 0
            return height / width

        # -------------------------------------------
        #           MICRO MOVEMENT CHECK
        # -------------------------------------------
        nose_x = []
        for frm in frames:
            lms = fr.face_landmarks(frm)
            if not lms:
                nose_x.append(None)
                continue
            nb = lms[0].get('nose_bridge', [])
            nose_x.append(nb[-1][0] if nb else None)

        valid = [x for x in nose_x if x is not None]
        movement_ok = False
        movement_px = 0

        if len(valid) >= 2:
            movement_px = abs(max(valid) - min(valid))
            movement_ok = movement_px > 6    # 6 pixel threshold

        debug['nose_movement_px'] = movement_px

        # -------------------------------------------
        #              BLINK CHECK
        # -------------------------------------------
        ear_values = []
        for frm in frames:
            lms = fr.face_landmarks(frm)
            if not lms:
                ear_values.append(None)
                continue
            f_lm = lms[0]
            le = f_lm.get('left_eye', [])
            re = f_lm.get('right_eye', [])
            if not le or not re:
                ear_values.append(None)
                continue

            ear_val = (eye_aspect_ratio(le) + eye_aspect_ratio(re)) / 2
            ear_values.append(float(ear_val))

        debug['ear_values'] = ear_values

        blink_ok = False
        cleaned = [v for v in ear_values if v is not None]

        if len(cleaned) >= 2:
            min_ear = min(cleaned)
            max_ear = max(cleaned)
            if min_ear < 0.20 and (max_ear - min_ear) > 0.08:
                blink_ok = True

        # -------------------------------------------
        #            SMILE CHECK
        # -------------------------------------------
        mar_val = mouth_aspect_ratio(
            lm.get('top_lip', []),
            lm.get('bottom_lip', [])
        )
        smile_ok = mar_val > 0.22

        debug['mar'] = mar_val

        # -------------------------------------------
        #           FINAL DECISION LOGIC
        # -------------------------------------------
        success = False
        reasons = []

        if action == "BLINK":
            if blink_ok:
                success = True
                reasons.append("blink_detected")
            elif movement_ok:
                success = True
                reasons.append("movement_fallback")
            else:
                reasons.append("blink_not_detected")

        elif action == "SMILE":
            if smile_ok:
                success = True
                reasons.append("smile_detected")
            elif movement_ok:
                success = True
                reasons.append("movement_fallback")
            else:
                reasons.append("smile_not_detected")

        # Generic fallback
        if not success:
            if blink_ok or smile_ok or movement_ok:
                success = True
                reasons.append("fallback_live_detected")

        return jsonify({
            'success': success,
            'detail': reasons,
            'debug': debug
        })

    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'error': str(e),
            'trace': traceback.format_exc()
        })


# --------------------------
# REPORT LIST PAGE
# --------------------------
@app.route('/reports')
def reports_list():
    reports = get_reports_list(REPORT_FOLDER)
    return render_template("reports_list.html", reports=reports)


@app.route('/reports/view/<fname>')
def view_report(fname):
    # Send the PDF file for viewing
    return send_from_directory(REPORT_FOLDER, fname, as_attachment=False)

@app.route('/reports/download/<fname>')
def download_report(fname):
    # Send the PDF file for downloading
    return send_from_directory(REPORT_FOLDER, fname, as_attachment=True)

@app.route('/reports/delete/<fname>', methods=["POST"])
def delete_report(fname):
    path = os.path.join(REPORT_FOLDER, fname)
    if os.path.exists(path):
        os.remove(path)
    return redirect(url_for("reports_list"))

# Helper route to serve report images (heatmap/outline)
@app.route('/reports/<path:filename>')
def serve_reports(filename):
    return send_from_directory(REPORT_FOLDER, filename)


if __name__ == '__main__':
    # Use a secure key in production
    app.secret_key = 'super_secret_key' 
    app.run(debug=True)