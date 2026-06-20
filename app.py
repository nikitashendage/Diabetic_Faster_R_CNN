from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import numpy as np
import torch
import timm
from torchvision import transforms
from PIL import Image, ImageOps
import os, datetime, smtplib
from email.message import EmailMessage
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from dotenv import load_dotenv
load_dotenv()
from google import genai

# ---------------- CONFIG ----------------
app = Flask(__name__)
app.secret_key = "super-secret-key"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
UPLOAD_FOLDER = "static/uploads"
REPORT_FOLDER = "static/reports"
GRADCAM_FOLDER = "static/gradcam"

IMG_SIZE = (224, 224)
# Create folders if not exist
os.makedirs("static/uploads", exist_ok=True)
os.makedirs("static/reports", exist_ok=True)
os.makedirs(GRADCAM_FOLDER, exist_ok=True)


EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASS = os.getenv("EMAIL_PASS")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError("❌ GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=GEMINI_API_KEY)

db = SQLAlchemy(app)

# ---------------- MODEL ----------------
# ---------------- PYTORCH MODEL ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "No_DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferate_DR"
]

model = timm.create_model(
    "efficientnet_b3",
    pretrained=False,
    num_classes=5
)

checkpoint = torch.load(
    "faster_rcnn_retinopathy.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()


label_map = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferate_DR"
}


# ---------------- DATABASE ----------------
class Doctor(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    clinic = db.Column(db.String(100))
    name = db.Column(db.String(100))
    email = db.Column(db.String(100), unique=True)
    mobile = db.Column(db.String(20))
    password = db.Column(db.String(200))

class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    doctor_id = db.Column(db.Integer)
    name = db.Column(db.String(100))
    email = db.Column(db.String(100))
    mobile = db.Column(db.String(20))

class Diagnosis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patient.id"))
    result = db.Column(db.String(50))
    image = db.Column(db.String(200))
    date = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    patient = db.relationship("Patient", backref="diagnoses")

# ---------------- HELPERS ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def preprocess_image_pytorch(img):
    img = img.convert("RGB")
    tensor = transform(img).unsqueeze(0)
    return tensor.to(device)

def gemini_suggestion(stage):
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-pro")
    prompt = f"Give medical suggestions for diabetic retinopathy stage: {stage}"
    return model.generate_content(prompt).text

from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def get_ai_suggestions(stage):
    prompt = f"""
You are a medical assistant.

Diagnosis: {stage}

Write a clean medical assessment in plain text.

Rules:
- No markdown
- No symbols
- No bullets
- Simple medical language
- Short sentences
- Max 12–14 lines

Format exactly like this:

Severity:
(one to two short sentences)

Medical Assessment:
(three to four short sentences explaining condition)

Lifestyle and Diet Advice:
(two to three short sentences)

Home Care Suggestions:
(three to four simple home remedies or foods)

Follow-up:
(one short sentence)
"""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        print("Gemini error:", e)
        return "Medical advice unavailable."

import re

def clean_ai_text(text):
    text = re.sub(r"[#*•]", "", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph, Frame
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def draw_medical_text(c, text, x, y, width):
    heading = ParagraphStyle(
        "Heading",
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        spaceAfter=6
    )

    body = ParagraphStyle(
        "Body",
        fontName="Helvetica",
        fontSize=10.5,
        leading=15,
        spaceAfter=8
    )

    elements = []

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue

        if line.endswith(":"):
            elements.append(Paragraph(line, heading))
        else:
            elements.append(Paragraph(line, body))

    frame = Frame(
        x,
        140,              # ⬅ keeps space for disclaimer
        width,
        y - 140,
        showBoundary=0
    )
    frame.addFromList(elements, c)

def generate_pdf(doctor, patient, stage, suggestions, image_path):
    filename = f"report_{patient.id}.pdf"
    path = os.path.join("static/reports", filename)

    c = canvas.Canvas(path, pagesize=A4)
    width, height = A4

    # ================= HEADER =================
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 50, doctor.clinic)

    c.setFont("Helvetica", 11)
    c.drawString(50, height - 80, f"Doctor: {doctor.name}")
    c.drawString(50, height - 95, f"Patient: {patient.name}")
    c.drawString(50, height - 110, f"Mobile: {patient.mobile}")
    c.drawString(50, height - 125, f"Email: {patient.email}")
    c.drawString(50, height - 140, f"Diagnosis: {stage}")

    # ================= IMAGE =================
    content_start_y = height - 180

    if image_path and os.path.exists(image_path):
        try:
            img = ImageReader(image_path)
            c.setFont("Helvetica-Bold", 12)
            c.drawString(50, content_start_y, "Retinal Fundus Image")

            c.drawImage(
                img,
                50,
                content_start_y - 260,
                width=250,
                height=250,
                preserveAspectRatio=True,
                mask="auto"
            )

            content_start_y = content_start_y - 280
        except Exception as e:
            print("Image error:", e)

    # ================= MEDICAL ASSESSMENT =================
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, content_start_y, "Medical Assessment")

    clean_text = clean_ai_text(suggestions)

    draw_medical_text(
        c,
        clean_text,
        x=50,
        y=content_start_y - 20,
        width=width - 100
    )

    # ================= DISCLAIMER (FIXED POSITION, NO OVERLAP) =================
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, 115, "Medical Disclaimer")

    c.setFont("Helvetica", 9.5)
    c.drawString(
        50,
        98,
        "This report is generated using AI for clinical assistance only."
    )
    c.drawString(
        50,
        84,
        "It does not replace professional medical examination or diagnosis."
    )
    c.drawString(
        50,
        70,
        "Final treatment decisions must be made by a qualified ophthalmologist."
    )

    c.save()
    return path

def send_email(patient_email, pdf_path):
    msg = EmailMessage()
    msg["Subject"] = "Diabetic Retinopathy Medical Report"
    msg["From"] = EMAIL_USER
    msg["To"] = patient_email

    msg.set_content(
        "Dear Patient,\n\nPlease find attached your medical report.\n\nRegards,\nClinic"
    )

    with open(pdf_path, "rb") as f:
        msg.add_attachment(
            f.read(),
            maintype="application",
            subtype="pdf",
            filename=os.path.basename(pdf_path)
        )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(EMAIL_USER, EMAIL_PASS)
        server.send_message(msg)

import cv2
import numpy as np
from torch.nn import functional as F

# ---------- GRAD-CAM ----------
features = []
gradients = []

def forward_hook(module, inp, out):
    features.clear()
    features.append(out)

def backward_hook(module, grad_in, grad_out):
    gradients.clear()
    gradients.append(grad_out[0])

# Hook EfficientNet last conv
model.conv_head.register_forward_hook(forward_hook)
model.conv_head.register_full_backward_hook(backward_hook)


def generate_gradcam(img_pil, save_path):
    # ---------- PREPROCESS ----------
    input_tensor = preprocess_image_pytorch(img_pil)

    # ---------- FORWARD ----------
    outputs = model(input_tensor)
    probs = torch.softmax(outputs, dim=1)
    conf, pred = torch.max(probs, 1)

    # ---------- BACKWARD ----------
    model.zero_grad()
    outputs[0, pred.item()].backward()

    # ---------- GRAD-CAM ----------
    fmap = features[0][0]     # [C,H,W]
    grads = gradients[0][0]   # [C,H,W]

    weights = grads.mean(dim=(1, 2))
    cam = torch.zeros(fmap.shape[1:], device=device)

    for i, w in enumerate(weights):
        cam += w * fmap[i]

    cam = torch.relu(cam)
    cam -= cam.min()
    if cam.max() != 0:
        cam /= cam.max()

    cam = cam.detach().cpu().numpy()

    # ---------- ORIGINAL IMAGE ----------
    original = np.array(img_pil.convert("RGB"))
    h, w, _ = original.shape

    cam = cv2.resize(cam, (w, h))

    # ---------- HEATMAP ----------
    heatmap = cv2.applyColorMap(
        np.uint8(255 * cam),
        cv2.COLORMAP_JET
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # ---------- OVERLAY (THIS IS THE KEY) ----------
    overlay = cv2.addWeighted(
        original, 0.6,
        heatmap, 0.4,
        0
    )

    # ---------- SAVE ----------
    cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return CLASS_NAMES[pred.item()], round(conf.item(), 3)


# ---------------- ROUTES ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        doc = Doctor.query.filter_by(email=request.form["email"]).first()
        if doc and check_password_hash(doc.password, request.form["password"]):
            session["doctor_id"] = doc.id
            return redirect("/dashboard")
        flash("Invalid credentials")
    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        doctor = Doctor(
            clinic=request.form["clinic"],
            name=request.form["name"],
            email=request.form["email"],
            mobile=request.form["mobile"],
            password=generate_password_hash(request.form["password"])
        )
        db.session.add(doctor)
        db.session.commit()
        return redirect("/")
    return render_template("register.html")

from datetime import datetime

@app.route("/dashboard")
def dashboard():
    if "doctor_id" not in session:
        return redirect("/")

    # FIXED: Use db.session.get() instead of .query.get()
    doctor = db.session.get(Doctor, session["doctor_id"])

    # 🔹 Total patients (unique)
    patients = Patient.query.filter_by(doctor_id=doctor.id).all()

    # 🔹 All diagnoses for this doctor
    diagnoses = (
        db.session.query(Diagnosis)
        .join(Patient)
        .filter(Patient.doctor_id == doctor.id)
        .all()
    )

    # 🔹 Stats based on ALL diagnoses
    stats = {
        "No_DR": 0,
        "Mild": 0,
        "Moderate": 0,
        "Severe": 0,
        "Proliferate_DR": 0
    }

    for d in diagnoses:
        if d.result in stats:
            stats[d.result] += 1

    # 🔹 Show each patient ONLY ONCE (latest diagnosis for display)
    dashboard_data = []
    for patient in patients:
        latest_diag = (
            Diagnosis.query.filter_by(patient_id=patient.id)
            .order_by(Diagnosis.date.desc())
            .first()
        )

        dashboard_data.append({
            "patient": patient,
            "diagnosis": latest_diag
        })

    return render_template(
        "dashboard.html",
        doctor=doctor,
        total=len(patients),   # ✅ unique patients
        stats=stats,           # ✅ all diagnoses counted
        dashboard_data=dashboard_data,
        now=datetime.now()     # ✅ Add this to fix the 'now' error
    )

@app.route("/add_patient", methods=["GET", "POST"])
def add_patient():
    if request.method == "POST":
        p = Patient(
            doctor_id=session["doctor_id"],
            name=request.form["name"],
            email=request.form["email"],
            mobile=request.form["mobile"]
        )
        db.session.add(p)
        db.session.commit()
        return redirect(url_for("predict", pid=p.id))
    return render_template("add_patient.html")

@app.route("/predict/<int:pid>", methods=["GET", "POST"])
def predict(pid):
    if "doctor_id" not in session:
        return redirect("/")

    patient = Patient.query.get(pid)

    if request.method == "POST":
        file = request.files.get("image")

        if not file or file.filename == "":
            flash("No file selected")
            return redirect(request.url)

        from werkzeug.utils import secure_filename
        import uuid

        filename = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex}_{filename}"

        img_path = os.path.join(UPLOAD_FOLDER, unique_name)
        gradcam_path = os.path.join(GRADCAM_FOLDER, unique_name)

        file.save(img_path)

        img = Image.open(img_path)

        # 🔥 Grad-CAM + Prediction
        stage, confidence = generate_gradcam(img, gradcam_path)

        # Save diagnosis
        new_diag = Diagnosis(
            patient_id=patient.id,
            result=stage,
            image=img_path
        )
        db.session.add(new_diag)
        db.session.commit()

        return render_template(
            "predict.html",
            patient=patient,
            stage=stage,
            confidence=confidence,
            gradcam_image=gradcam_path
        )

    return render_template("predict.html", patient=patient)

@app.route("/download_report/<int:pid>")
def download_report(pid):
    if "doctor_id" not in session:
        return redirect("/")

    patient = Patient.query.get(pid)
    doctor = Doctor.query.get(session["doctor_id"])

    # ✅ Get latest diagnosis
    diagnosis = Diagnosis.query.filter_by(patient_id=patient.id)\
        .order_by(Diagnosis.date.desc()).first()

    if not diagnosis:
        flash("No diagnosis available for this patient")
        return redirect(url_for("predict", pid=pid))

    ai_suggestions_text = get_ai_suggestions(diagnosis.result)

    pdf_path = generate_pdf(
        doctor,
        patient,
        diagnosis.result,
        ai_suggestions_text,
        diagnosis.image
    )

    return send_file(pdf_path, as_attachment=True)

@app.route("/send_report/<int:pid>")
def send_report(pid):
    if "doctor_id" not in session:
        return redirect("/")

    patient = Patient.query.get(pid)
    doctor = Doctor.query.get(session["doctor_id"])

    diagnosis = Diagnosis.query.filter_by(patient_id=patient.id)\
        .order_by(Diagnosis.date.desc()).first()

    if not diagnosis:
        flash("No diagnosis available for this patient")
        return redirect(url_for("predict", pid=pid))

    ai_suggestions_text = get_ai_suggestions(diagnosis.result)

    pdf_path = generate_pdf(
        doctor,
        patient,
        diagnosis.result,
        ai_suggestions_text,
        diagnosis.image
    )

    send_email(patient.email, pdf_path)

    flash("Report sent to patient email successfully")
    return redirect(url_for("predict", pid=pid))

@app.route("/patient_history/<int:pid>")
def patient_history(pid):
    if "doctor_id" not in session:
        return redirect("/")

    patient = Patient.query.get(pid)

    diagnoses = Diagnosis.query.filter_by(patient_id=pid)\
        .order_by(Diagnosis.date.desc()).all()

    return render_template(
        "patient_history.html",
        patient=patient,
        diagnoses=diagnoses
    )

@app.route("/history")
def history():
    if "doctor_id" not in session:
        return redirect("/")

    search = request.args.get("search", "")
    stage = request.args.get("stage", "")

    # 🔹 Base query: all diagnoses of this doctor
    query = (
        db.session.query(Diagnosis)
        .join(Patient)
        .filter(Patient.doctor_id == session["doctor_id"])
    )

    # 🔹 Search by patient name
    if search:
        query = query.filter(Patient.name.ilike(f"%{search}%"))

    # 🔹 Filter by stage
    if stage:
        query = query.filter(Diagnosis.result == stage)

    # 🔹 Order newest first
    diagnoses = query.order_by(Diagnosis.date.desc()).all()

    history_data = []

    for diag in diagnoses:
        history_data.append({
            "patient": diag.patient,
            "diagnosis": diag
        })

    return render_template(
        "history.html",
        history_data=history_data
    )

@app.route("/logout")
def logout():
    # Clear the doctor session
    session.pop("doctor_id", None)
    
    # Optional: Clear any other session variables
    session.clear()
    
    # Redirect to login page
    flash("You have been logged out successfully.", "info")
    return redirect("/")

# ---------------- RUN ----------------
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=False)
