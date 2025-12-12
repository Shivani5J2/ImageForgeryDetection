import csv
import os
from datetime import datetime, date

ATT_DIR = 'attendance'
os.makedirs(ATT_DIR, exist_ok=True)

def attendance_file_for_today():
    return os.path.join(ATT_DIR, f"attendance_{date.today().isoformat()}.csv")

def mark_attendance(roll_no, name):
    path = attendance_file_for_today()
    now = datetime.now().strftime("%H:%M:%S")
    exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["RollNo", "Name", "Time", "Verified"])
        writer.writerow([roll_no, name, now, "Yes"])
    return True

def get_today_attendance():
    path = attendance_file_for_today()
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows
