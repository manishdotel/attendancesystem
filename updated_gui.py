import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime
import re
import tkinter as tk
from tkinter import simpledialog, messagebox
from threading import Thread

# ===== CONFIGURATION =====
ADMIN_PASSWORD = "admin123"  # Set your admin password
DATASET_DIR     = "dataset"
TRAINER_FILE    = "trainer.yml"
NAME_MAP_FILE   = "name_map.txt"
ATTENDANCE_FILE = "attendance.csv"

os.makedirs(DATASET_DIR, exist_ok=True)

# ===== HELPER: parse filename =====
def parse_filename(filename):
    base = os.path.splitext(filename)[0]
    parts = base.split('_')
    name  = parts[0].lower() if parts else "unknown"

    image_date = "Unknown"
    m = re.match(r'(\d{4})(\d{2})(\d{2})', parts[1] if len(parts) > 1 else "")
    if m:
        image_date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return name, image_date

# ===== 1. ADD PERSON =====
def add_person(person=None):
    if person is None or person.strip() == "":
        print("Name cannot be empty.")
        return

    person = person.strip().lower()
    save_dir = os.path.join(DATASET_DIR, person)
    os.makedirs(save_dir, exist_ok=True)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                         "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera.")
        return

    print("\nFollow the instructions to capture 5 images:")
    poses = [
        ("Look straight into the camera", "straight"),
        ("Turn your face slightly to the LEFT", "left"),
        ("Turn your face slightly to the RIGHT", "right"),
        ("Tilt your face UPWARDS", "up"),
        ("Tilt your face DOWNWARDS", "down")
    ]

    captured = 0
    for instruction, label in poses:
        print(f"\n👉 {instruction}")
        print("   Press 's' to take photo | 'q' to quit early")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.putText(frame, instruction, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 0), 2)
            cv2.imshow("Add Person - Pose Capture", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s') and len(faces) > 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{person}_{label}_{timestamp}.jpg"
                filepath = os.path.join(save_dir, filename)
                cv2.imwrite(filepath, frame)
                print(f"✅ Saved: {filename}")
                captured += 1
                break
            elif key == ord('q'):
                print("Exiting pose capture early.")
                cap.release()
                cv2.destroyAllWindows()
                return

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n {captured} images captured for {person}.")

# ===== 2. TRAIN MODEL =====
def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector   = cv2.CascadeClassifier(cv2.data.haarcascades +
                                       "haarcascade_frontalface_default.xml")

    face_samples, ids = [], []
    name_map, image_dates = {}, {}
    current_id = 0

    valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
    for subdir, _, files in os.walk(DATASET_DIR):
        for filename in files:
            if not filename.lower().endswith(valid_ext):
                continue
            path  = os.path.join(subdir, filename)
            folder_name = os.path.basename(subdir).lower()
            name, img_date = parse_filename(filename)
            name = folder_name or name

            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            faces = detector.detectMultiScale(gray)

            if name not in name_map:
                name_map[name] = current_id
                image_dates[name] = img_date
                current_id += 1
            pid = name_map[name]

            for (x,y,w,h) in faces:
                face_samples.append(gray[y:y+h, x:x+w])
                ids.append(pid)

    if not face_samples:
        print("No face data found. Add persons first.")
        return

    recognizer.train(face_samples, np.array(ids))
    recognizer.save(TRAINER_FILE)

    with open(NAME_MAP_FILE, "w") as f:
        for n, i in name_map.items():
            f.write(f"{i}:{n}:{image_dates[n]}\n")

    print(f"✅ Model trained on {len(face_samples)} faces from {len(name_map)} people.")

# ===== 3. MARK ATTENDANCE =====
def mark_attendance(name, image_date):
    try:
        df = pd.read_csv(ATTENDANCE_FILE)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["Name", "Date", "Time", "ImageDate"])

    if name not in df['Name'].values:
        now = datetime.now()
        new_row = {
            "Name": name,
            "Date": now.strftime("%Y-%m-%d"),
            "Time": now.strftime("%H:%M:%S"),
            "ImageDate": image_date
        }
        df.loc[len(df)] = new_row
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"✔ Attendance marked for {name}")

# ===== 4. START ATTENDANCE =====
def recognize_faces():
    if not os.path.exists(TRAINER_FILE):
        print("⚠ Train the model first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)

    with open(NAME_MAP_FILE) as f:
        name_map, img_dates = {}, {}
        for line in f:
            pid, n, d = line.strip().split(':')
            name_map[int(pid)] = n
            img_dates[n] = d

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                         "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(0)
    print("📷 Press ‘q’ to quit attendance.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        for (x,y,w,h) in faces:
            pid, conf = recognizer.predict(gray[y:y+h, x:x+w])
            name = name_map.get(pid, "Unknown") if conf < 60 else "Unknown"
            imgd = img_dates.get(name, "Unknown") if name != "Unknown" else "Unknown"
            if name != "Unknown":
                mark_attendance(name, imgd)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(frame, name, (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255),2)

        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ===== GUI SETUP =====
def run_add_person():
    pwd = simpledialog.askstring("Admin Login", "Enter admin password:", show="*")
    if pwd != ADMIN_PASSWORD:
        messagebox.showerror("Access Denied", "Incorrect admin password.")
        return
    
    name = simpledialog.askstring("Add Person", "Enter new person's name:")
    if not name or name.strip() == "":
        messagebox.showerror("Invalid Name", "Person's name cannot be empty.")
        return

    Thread(target=add_person, args=(name.strip(),)).start()


def run_train_model():
    Thread(target=train_model).start()

def run_recognize_faces():
    Thread(target=recognize_faces).start()

def main_gui():
    root = tk.Tk()
    root.title("Face Attendance System")
    root.geometry("300x250")
    root.configure(bg="lightgray")

    tk.Label(root, text="Face Attendance System", font=("Arial", 16, "bold"), bg="#75de14").pack(pady=15)

    tk.Button(root, text="Add Person", width=25, command=run_add_person,bg="#af0f0f", fg="#5B10B0").pack(pady=10)
    tk.Button(root, text="Train Model", width=25, command=run_train_model).pack(pady=10)
    tk.Button(root, text="Start Attendance", width=25, command=run_recognize_faces).pack(pady=10)

    root.mainloop()

if __name__ == "__main__":
    main_gui()
