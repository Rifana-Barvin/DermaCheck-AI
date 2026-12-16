import io, os, re, json, math, sqlite3, hashlib, hmac, html as _html, secrets as pysecrets, datetime as dt
import numpy as np
import pandas as pd
import cv2
import requests
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download
from streamlit_option_menu import option_menu
from content import LANGS, UI, GUIDE
from i18n import tr, install_i18n
import base64

# ================= SETTINGS (edit here) =================
BIN_REPO, BIN_FILE = "RifanaBarvin/DermaCheck-Binary-Classifier", "model (1).h5"
EFF_REPO = "adeIaide/skin-lesion-7class-efficientnet"
RES_REPO, RES_FILE = "miloszkrawczyk/skin-lesion-classifier", "resnet.pth"

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
FULL = {"akiec": "Actinic keratosis", "bcc": "Basal cell carcinoma",
        "bkl": "Benign keratosis-like lesion", "df": "Dermatofibroma",
        "mel": "Melanoma", "nv": "Melanocytic nevus", "vasc": "Vascular lesion"}
MALIGNANT = ["akiec", "bcc", "mel"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BIN_THRESHOLD = 0.30   # P(cancer) needed to go to stage 2 (provisional)
MAL_SOON = 0.20        # malignant score for "Soon" (provisional)
MAL_URGENT = 0.50      # malignant score for "Urgent" (provisional)
DB_PATH = "dermacheck.db"
GEMINI_MODEL = "gemini-2.0-flash"   # change if Google retires this name
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
COLORS = {"URGENT": "#dc2626", "SOON": "#f59e0b",
          "INCONCLUSIVE": "#6366f1", "ROUTINE": "#10b981"}
# ========================================================

# ---------------- college logo ----------------
# Put your college logo in the repo as  assets/college_logo.png  (or .jpg / .jpeg / .webp).
APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_logo():
    for ext in ("png", "jpg", "jpeg", "webp"):
        pth = os.path.join(APP_DIR, "assets", f"college_logo.{ext}")
        if os.path.exists(pth):
            return pth
    return None


def data_uri(raw, mime):
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


LOGO_PATH = _find_logo()
LOGO_URI = None
if LOGO_PATH:
    with open(LOGO_PATH, "rb") as _f:
        _ext = LOGO_PATH.rsplit(".", 1)[-1].lower()
        LOGO_URI = data_uri(_f.read(), "image/jpeg" if _ext in ("jpg", "jpeg") else f"image/{_ext}")
try:
    COLLEGE_NAME = str(st.secrets.get("COLLEGE_NAME", "") or "")
except Exception:
    COLLEGE_NAME = os.environ.get("COLLEGE_NAME", "")

st.set_page_config(page_title="DermaCheck AI", page_icon=(LOGO_PATH or "🩺"), layout="wide")
install_i18n()   # makes the whole app follow the chosen language (see i18n.py)

st.markdown("""<style>
.block-container{padding-top:1rem;}
.hero{background:linear-gradient(135deg,#0F766E,#0e7490 60%,#1d4ed8);color:white;
      padding:1.1rem 1.5rem;border-radius:16px;margin-bottom:.6rem;display:flex;align-items:center;gap:1rem}
.hero-logo{height:68px;width:auto;max-width:140px;object-fit:contain;background:white;border-radius:12px;padding:6px}
.side-logo{text-align:center;margin-bottom:.4rem}
.side-logo img{max-width:100%;max-height:90px;object-fit:contain}
.side-college{font-weight:700;font-size:.95rem;margin-top:.2rem}
.side-app{font-weight:800;font-size:1.15rem;text-align:center;margin:.2rem 0 .6rem 0}
.profile-card{display:flex;align-items:center;gap:.7rem;padding:.7rem;border-radius:14px;
              border:1px solid rgba(128,128,128,.3);background:rgba(128,128,128,.07);margin-bottom:.6rem}
.avatar{width:56px;height:56px;border-radius:50%;object-fit:cover;flex:0 0 56px;border:2px solid #0F766E}
.avatar-fallback{width:56px;height:56px;border-radius:50%;flex:0 0 56px;background:#0F766E;color:white;
                 display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1.4rem}
.pname{font-weight:700;line-height:1.2;word-break:break-word}
.psub{font-size:.8rem;opacity:.8}
.hero h1{margin:0;color:white;font-size:1.8rem}
.hero p{margin:.2rem 0 0 0;opacity:.92}
.card{border:1px solid rgba(128,128,128,.3);border-radius:14px;padding:1rem;
      background:rgba(128,128,128,.07);height:100%}
.badge{display:inline-block;color:white;font-weight:700;padding:.35rem .9rem;
       border-radius:999px;margin-bottom:.5rem;font-size:1.1rem}
</style>""", unsafe_allow_html=True)

# ---------------- translations (English + Tamil) ----------------
T = {
    "en": {
        "nav_home": "Home", "nav_screen": "Screening", "nav_history": "History",
        "nav_dashboard": "Dashboard", "nav_assistant": "Assistant",
        "nav_hospitals": "Hospitals", "nav_doctor": "Doctor", "nav_eval": "Evaluation",
        "sub": "AI skin-lesion screening support, supervised by doctors",
        "disclaimer": "This is a screening aid, not a diagnosis. A doctor must confirm any result.",
        "lbl_URGENT": "URGENT", "lbl_SOON": "SOON",
        "lbl_INCONCLUSIVE": "INCONCLUSIVE", "lbl_ROUTINE": "ROUTINE",
        "msg_URGENT": "The AI sees a high chance of a malignant class. See a dermatologist as soon as possible.",
        "msg_SOON": "This may be a malignant or precancerous lesion. Book a dermatologist review soon.",
        "msg_INCONCLUSIVE": "The result is not clear. A doctor must review this image.",
        "msg_ROUTINE": "The first-stage AI did not flag cancer. This is not a clearance. A doctor should confirm, and any changing or worrying spot needs a dermatologist.",
        "listen": "Listen to result",
    },
    "ta": {
        "nav_home": "முகப்பு", "nav_screen": "பரிசோதனை", "nav_history": "வரலாறு",
        "nav_dashboard": "டாஷ்போர்டு", "nav_assistant": "உதவியாளர்",
        "nav_hospitals": "மருத்துவமனைகள்", "nav_doctor": "மருத்துவர்", "nav_eval": "மதிப்பீடு",
        "sub": "மருத்துவர்களின் மேற்பார்வையில் AI தோல் பரிசோதனை உதவி",
        "disclaimer": "இது ஒரு திரையிடல் உதவி மட்டுமே, நோயறிதல் அல்ல. எந்த முடிவையும் மருத்துவர் உறுதிப்படுத்த வேண்டும்.",
        "lbl_URGENT": "அவசரம்", "lbl_SOON": "விரைவில்",
        "lbl_INCONCLUSIVE": "உறுதியற்றது", "lbl_ROUTINE": "வழக்கமானது",
        "msg_URGENT": "புற்றுநோய் வகையின் அதிக வாய்ப்பை AI காண்கிறது. விரைவில் தோல் மருத்துவரைச் சந்தியுங்கள்.",
        "msg_SOON": "இது புற்றுநோய் அல்லது முன்-புற்றுநோய் புண்ணாக இருக்கலாம். விரைவில் தோல் மருத்துவரிடம் பரிசோதனை செய்யுங்கள்.",
        "msg_INCONCLUSIVE": "முடிவு தெளிவாக இல்லை. மருத்துவர் இந்தப் படத்தைப் பார்க்க வேண்டும்.",
        "msg_ROUTINE": "முதல் நிலை AI புற்றுநோயைக் கண்டறியவில்லை. இது முழுமையான உறுதி அல்ல. மருத்துவர் உறுதிப்படுத்த வேண்டும்; மாறும் அல்லது கவலைக்குரிய புள்ளிக்கு தோல் மருத்துவரைப் பாருங்கள்.",
        "listen": "முடிவைக் கேளுங்கள்",
    },
}


def t(key):
    lang = st.session_state.get("lang", "en")
    return UI.get(lang, UI["en"]).get(key, UI["en"].get(key, key))


# ---------------- database (SQLite) ----------------
def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def q(sql, params=(), one=False, commit=False):
    con = db()
    try:
        cur = con.execute(sql, params)
        if commit:
            con.commit()
            return cur.lastrowid
        rows = cur.fetchall()
        return (rows[0] if rows else None) if one else rows
    finally:
        con.close()


def add_col(table, col, decl):
    cols = [r["name"] for r in q(f"PRAGMA table_info({table})")]
    if col not in cols:
        q(f"ALTER TABLE {table} ADD COLUMN {col} {decl}", commit=True)


def init_db():
    q("""CREATE TABLE IF NOT EXISTS patients(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INTEGER, sex TEXT,
        phone TEXT, email TEXT, consent_at TEXT, created_at TEXT)""", commit=True)
    q("""CREATE TABLE IF NOT EXISTS screenings(
        id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, created_at TEXT,
        triage TEXT, p_cancer REAL, mal REAL, top_class TEXT, eff_class TEXT,
        res_class TEXT, probs TEXT, abcde INTEGER, status TEXT, doctor_note TEXT,
        thumb BLOB)""", commit=True)
    q("""CREATE TABLE IF NOT EXISTS skin_areas(
        id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL,
        label TEXT, body_site TEXT, created_at TEXT)""", commit=True)
    # columns added after the first version (safe to run on an existing database)
    for col, decl in [("pw_hash", "TEXT"), ("photo", "BLOB"), ("town", "TEXT"),
                      ("skin_type", "TEXT"), ("family_history", "TEXT"),
                      ("prev_skin_cancer", "TEXT"), ("sun_exposure", "TEXT"),
                      ("allergies", "TEXT"), ("emergency_name", "TEXT"),
                      ("emergency_phone", "TEXT"), ("failed_logins", "INTEGER DEFAULT 0"),
                      ("locked_until", "TEXT"), ("height_cm", "REAL"), ("weight_kg", "REAL"),
                      ("blood_group", "TEXT"), ("conditions", "TEXT"), ("report_lang", "TEXT"),
                      ("auto_send", "TEXT")]:
        add_col("patients", col, decl)
    add_col("screenings", "area_id", "INTEGER")
    add_col("screenings", "size_mm", "REAL")
    add_col("screenings", "duration", "TEXT")
    add_col("screenings", "symptoms", "TEXT")
    q("""CREATE TABLE IF NOT EXISTS consults(
        id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL, screening_id INTEGER,
        message TEXT, preferred_time TEXT, status TEXT, doctor_reply TEXT,
        created_at TEXT, updated_at TEXT)""", commit=True)
    q("CREATE INDEX IF NOT EXISTS idx_scr_patient ON screenings(patient_id, area_id)", commit=True)
    try:   # one account per phone number
        q("CREATE UNIQUE INDEX IF NOT EXISTS idx_patient_phone ON patients(phone)", commit=True)
    except sqlite3.IntegrityError:
        pass   # old database with duplicate phone numbers; registration still checks in code


def now():
    return dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M")


def secret(name, default=None):
    """Reads .streamlit/secrets.toml (or Streamlit Cloud Secrets), then environment variables."""
    try:
        v = st.secrets[name]
        if v not in (None, ""):
            return v
    except Exception:
        pass
    v = os.environ.get(name)
    return v if v else default


# ---------------- passwords and accounts ----------------
PBKDF2_ITERS = 600_000
MAX_FAILS, LOCK_MINUTES = 5, 10
DUMMY_HASH = f"pbkdf2_sha256${PBKDF2_ITERS}${'00' * 16}${'00' * 32}"   # for equal timing on unknown phones
DT_FMT = "%Y-%m-%d %H:%M:%S"


def hash_password(pw):
    salt = pysecrets.token_bytes(16)
    h = hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), salt, PBKDF2_ITERS)
    return f"pbkdf2_sha256${PBKDF2_ITERS}${salt.hex()}${h.hex()}"


def verify_password(pw, stored):
    try:
        _, iters, salt, h = stored.split("$")
        calc = hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), bytes.fromhex(salt), int(iters))
        return hmac.compare_digest(calc.hex(), h)
    except Exception:
        return False


def norm_phone(raw):
    d = re.sub(r"\D", "", raw or "")
    if len(d) > 10 and d.startswith("91"):
        d = d[-10:]
    if len(d) == 11 and d.startswith("0"):
        d = d[1:]
    return d


def valid_phone(d):
    return len(d) == 10 and d[0] in "6789"


def process_profile_photo(file):
    """Centre-crop to a 400x400 JPEG. Re-encoding also strips EXIF/GPS data."""
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    img = ImageOps.fit(img, (400, 400), Image.LANCZOS)
    b = io.BytesIO()
    img.save(b, "JPEG", quality=88)
    return b.getvalue()


SEXES = ["Female", "Male", "Other"]
BLOOD = ["Not known", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
CONDITIONS = ["Diabetes", "High blood pressure", "Thyroid problem", "Heart disease",
              "Weak immunity (or taking steroid / immunity medicines)", "Organ transplant"]
AUTO = {"Do not send automatically": "none", "Email me": "email", "SMS me": "sms", "Email and SMS": "both"}
DURATIONS = ["Just noticed (less than 1 month)", "1 to 6 months", "6 to 12 months",
             "More than a year", "Since birth"]
SYMPTOMS = ["Itching", "Bleeding", "Pain or tenderness", "Oozing or crusting", "Has grown bigger",
            "Has changed colour"]
SKIN_TYPES = ["Always burns, never tans (very fair)", "Burns easily, tans slightly (fair)",
              "Burns sometimes, tans gradually (medium)", "Rarely burns, tans easily (olive / light brown)",
              "Very rarely burns (brown)", "Never burns (dark brown / black)", "Not sure"]
YNN = ["No", "Yes", "Not sure"]
SUN = ["Mostly indoors", "Some time outdoors", "Mostly outdoors (farming, construction, etc.)"]
SITES = ["Face", "Scalp", "Neck", "Chest", "Abdomen", "Back", "Upper arm", "Forearm", "Hand",
         "Thigh", "Lower leg", "Foot", "Other"]


def pick(options, value):
    return options.index(value) if value in options else 0


def try_login(phone, pw):
    """Returns an error message, or None after a successful login."""
    generic = "Incorrect phone number or password."
    ph = norm_phone(phone)
    row = q("SELECT * FROM patients WHERE phone=?", (ph,), one=True) if ph else None
    if row is None:
        verify_password(pw, DUMMY_HASH)
        return generic
    stamp = dt.datetime.now(IST).strftime(DT_FMT)
    if row["locked_until"] and row["locked_until"] > stamp:
        return f"Too many failed attempts. Try again in about {LOCK_MINUTES} minutes."
    if row["pw_hash"] and verify_password(pw, row["pw_hash"]):
        q("UPDATE patients SET failed_logins=0, locked_until=NULL WHERE id=?", (row["id"],), commit=True)
        st.session_state["pid"] = row["id"]
        return None
    fails = (row["failed_logins"] or 0) + 1
    locked = None
    if fails >= MAX_FAILS:
        locked = (dt.datetime.now(IST) + dt.timedelta(minutes=LOCK_MINUTES)).strftime(DT_FMT)
        fails = 0
    q("UPDATE patients SET failed_logins=?, locked_until=? WHERE id=?", (fails, locked, row["id"]), commit=True)
    return generic


# ---------------- models ----------------
@st.cache_resource(show_spinner="Loading binary model...")
def load_binary():
    import tensorflow as tf
    path = hf_hub_download(BIN_REPO, BIN_FILE)
    return tf.keras.models.load_model(path, compile=False)


@st.cache_resource(show_spinner="Loading EfficientNet model...")
def load_effnet():
    import torch.nn as nn
    from torchvision import models
    from safetensors.torch import load_file

    class Net(nn.Module):
        def __init__(self, n, drop):
            super().__init__()
            b = models.efficientnet_b0(weights=None)
            dim = b.classifier[1].in_features
            self.encoder = nn.Sequential(b.features, b.avgpool, nn.Flatten(1))
            self.dropout = nn.Dropout(drop)
            self.classifier = nn.Linear(dim, n)

        def forward(self, x):
            return self.classifier(self.dropout(self.encoder(x)))

    cfg = json.load(open(hf_hub_download(EFF_REPO, "config.json")))
    net = Net(cfg["num_classes"], cfg["dropout"])
    net.load_state_dict(load_file(hf_hub_download(EFF_REPO, "model.safetensors")))
    return net.eval(), cfg


@st.cache_resource(show_spinner="Loading ResNet model...")
def load_resnet():
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18
    m = resnet18()
    m.fc = nn.Linear(m.fc.in_features, 7)
    m.load_state_dict(torch.load(hf_hub_download(RES_REPO, RES_FILE), map_location="cpu"))
    return m.eval()


def torch_probs(model, img, size, mean, std):
    import torch
    from torchvision import transforms as T_
    tf = T_.Compose([T_.Resize((size, size)), T_.ToTensor(), T_.Normalize(mean, std)])
    with torch.inference_mode():
        return torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0].numpy()


def analyse(img, bin_thr, force_stage2):
    x = np.asarray(img.resize((224, 224)), dtype="float32") / 255.0
    p_non = float(load_binary().predict(x[None], verbose=0)[0][0])   # 0 = cancerous
    res = {"p_cancer": 1.0 - p_non, "stage2": False}
    if res["p_cancer"] < bin_thr and not force_stage2:
        return res
    eff, cfg = load_effnet()
    pe = torch_probs(eff, img, cfg["image_size"],
                     cfg["normalization"]["mean"], cfg["normalization"]["std"])
    pe = np.array([pe[cfg["class_names"].index(c.upper())] for c in CLASSES])
    pr = torch_probs(load_resnet(), img, 224, MEAN, STD)
    ens = (pe + pr) / 2
    res.update(stage2=True, eff=pe, res=pr, ens=ens,
               mal=float(sum(ens[CLASSES.index(c)] for c in MALIGNANT)))
    return res


def triage_key(r, flags):
    if not r["stage2"]:
        key = "ROUTINE"
    elif r["mal"] >= MAL_URGENT:
        key = "URGENT"
    elif r["mal"] >= MAL_SOON:
        key = "SOON"
    else:
        key = "INCONCLUSIVE"
    if flags >= 2 and key in ("ROUTINE", "INCONCLUSIVE"):
        key = "SOON"          # two or more ABCDE warning signs raise the priority
    return key


# ---------------- image check ----------------
@st.cache_resource
def load_face_detector():
    name = "haarcascade_frontalface_default.xml"
    paths = []
    try:
        paths.append(cv2.data.haarcascades + name)
    except Exception:
        pass
    paths.append(os.path.join(os.path.dirname(cv2.__file__), "data", name))
    for p in paths:
        try:
            if os.path.exists(p):
                det = cv2.CascadeClassifier(p)
                if not det.empty():
                    return det
        except Exception:
            pass
    try:
        url = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/" + name
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        p = os.path.join("/tmp", name)
        with open(p, "wb") as f:
            f.write(r.content)
        det = cv2.CascadeClassifier(p)
        if not det.empty():
            return det
    except Exception:
        pass
    return None


def check_image(img):
    problems, warnings = [], []
    w, h = img.size
    if min(w, h) < 200:
        problems.append(f"The image is too small ({w}x{h}). Use at least 200 pixels on each side.")
    gray = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    scale = 512 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    brightness, contrast = float(gray.mean()), float(gray.std())
    if brightness < 40:
        problems.append("The image is too dark. Retake it in good, even light.")
    elif brightness > 220:
        problems.append("The image is too bright or washed out. Avoid flash glare.")
    if contrast < 12:
        problems.append("The image has almost no detail. Move closer to the lesion.")
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 60:
        warnings.append("The image looks blurry. Hold the camera steady and focus on the lesion.")
    det = load_face_detector()
    if det is None:
        warnings.append("The face check is unavailable right now. Make sure the photo is not a portrait.")
    elif len(det.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))) > 0:
        problems.append("A face was detected. Please upload a close-up of the skin lesion only, not a portrait.")
    return problems, warnings


# ---------------- saving, PDF, voice ----------------
def thumb_bytes(img):
    t_ = img.copy()
    t_.thumbnail((384, 384))
    b = io.BytesIO()
    t_.save(b, "JPEG", quality=85)
    return b.getvalue()


def save_screening(pid, r, img, area_id=None, size_mm=None, duration=None, symptoms=None):
    top = eff_c = res_c = probs = mal = None
    if r["stage2"]:
        top = CLASSES[int(r["ens"].argmax())]
        eff_c = CLASSES[int(r["eff"].argmax())]
        res_c = CLASSES[int(r["res"].argmax())]
        probs = json.dumps([float(p) for p in r["ens"]])
        mal = r["mal"]
    return q("""INSERT INTO screenings(patient_id,created_at,triage,p_cancer,mal,top_class,
        eff_class,res_class,probs,abcde,status,doctor_note,thumb,area_id,size_mm,duration,symptoms)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
             (pid, now(), r["triage"], r["p_cancer"], mal, top, eff_c, res_c, probs,
              r["abcde"], "Pending review", "", thumb_bytes(img), area_id, size_mm,
              duration, symptoms), commit=True)


def safe(s):
    return str(s).encode("latin-1", "replace").decode("latin-1")


def make_pdf(p, s):
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()

    def line(txt, size=11, style=""):
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(0, 6, safe(txt), new_x="LMARGIN", new_y="NEXT")

    line("DermaCheck AI - Screening Report", 18, "B")
    line(f"Screening ID: DC-{s['id']:05d}    Date: {s['created_at']}")
    line(f"Patient: {p['name']}    Age: {p['age']}    Sex: {p['sex']}")
    line(f"Height: {p['height_cm'] or '-'} cm    Weight: {p['weight_kg'] or '-'} kg    "
         f"Blood group: {p['blood_group'] or '-'}")
    if p["conditions"]:
        line(f"Health conditions: {p['conditions']}")
    pdf.ln(2)
    if s["thumb"]:
        pdf.image(io.BytesIO(s["thumb"]), w=60)
        pdf.ln(3)
    status = "Reviewed and approved by a doctor" if s["status"] == "Approved" \
        else "PRELIMINARY - not yet reviewed by a doctor"
    line(f"Status: {status}", 12, "B")
    line(f"Priority: {s['triage']}", 12, "B")
    line(f"Binary model, probability of cancer: {s['p_cancer']:.0%}")
    if s["mal"] is not None:
        line(f"Malignant-group score (akiec + bcc + mel): {s['mal']:.0%}")
        line(f"Most likely class: {FULL[s['top_class']]}")
        line(f"EfficientNet: {FULL[s['eff_class']]}    ResNet18: {FULL[s['res_class']]}")
    else:
        line("The 7-class models were not run (first-stage AI did not flag cancer).")
    line(f"ABCDE warning signs reported: {s['abcde']} of 5")
    g = GUIDE["en"][concern_class(s)]
    pdf.ln(2)
    line("AI finding: " + g["name"], 11, "B")
    line(g["what"])
    line("What to do next:", 11, "B")
    for n, step in enumerate(g["steps"], 1):
        line(f"{n}. {step}")
    if s["doctor_note"]:
        pdf.ln(2)
        line("Doctor's note:", 11, "B")
        line(s["doctor_note"])
    pdf.ln(4)
    line("Important: This is an AI screening aid and not a diagnosis. The models were trained on "
         "dermoscopy images and their accuracy on phone photos is unknown. A qualified doctor "
         "must confirm any result. See a dermatologist for any spot that changes, bleeds or "
         "does not heal.", 9, "I")
    return bytes(pdf.output())


def speak(text, lang):
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang=lang).write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


def current_patient():
    pid = st.session_state.get("pid")
    return q("SELECT * FROM patients WHERE id=?", (pid,), one=True) if pid else None


def logout():
    keep = {"lang", "lang_code"}
    for k in list(st.session_state.keys()):
        if k not in keep:
            del st.session_state[k]
    st.rerun()


def bmi_text(h, w):
    if not h or not w:
        return "not given"
    b = w / ((h / 100) ** 2)
    cat = "underweight" if b < 18.5 else "healthy weight" if b < 25 else "overweight" if b < 30 else "obese"
    return f"{b:.1f} ({cat})"


def country_code():
    return str(secret("SMS_COUNTRY_CODE", "+91"))


def details_fields(p=None):
    """The health-details questions, used for both registration and editing."""
    def g(k, d=None):
        return p[k] if (p is not None and p[k] not in (None, "")) else d
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age", 1, 120, int(g("age", 30)))
    sex = c2.selectbox("Sex", SEXES, index=pick(SEXES, g("sex")))
    town = c3.text_input("Town / village", value=g("town", ""))
    c1, c2, c3 = st.columns(3)
    height = c1.number_input("Height (cm)", 50.0, 250.0, float(g("height_cm", 160.0)), 1.0)
    weight = c2.number_input("Weight (kg)", 10.0, 300.0, float(g("weight_kg", 60.0)), 0.5)
    blood = c3.selectbox("Blood group", BLOOD, index=pick(BLOOD, g("blood_group")))
    skin_type = st.selectbox("How does your skin react to the sun?", SKIN_TYPES,
                             index=pick(SKIN_TYPES, g("skin_type")))
    c1, c2, c3 = st.columns(3)
    family = c1.selectbox("Anyone in your family had skin cancer?", YNN, index=pick(YNN, g("family_history")))
    prev = c2.selectbox("Have you had skin cancer before?", YNN, index=pick(YNN, g("prev_skin_cancer")))
    sun = c3.selectbox("Time spent in the sun", SUN, index=pick(SUN, g("sun_exposure")))
    have = [c for c in (g("conditions", "") or "").split(", ") if c in CONDITIONS]
    conds = st.multiselect("Do you have any of these health conditions?", CONDITIONS, default=have)
    allergies = st.text_input("Allergies or medicines you take (optional)", value=g("allergies", ""))
    c1, c2 = st.columns(2)
    em_name = c1.text_input("Emergency contact name (optional)", value=g("emergency_name", ""))
    em_phone = c2.text_input("Emergency contact phone (optional)", value=g("emergency_phone", ""))
    st.markdown("**Getting your report**")
    c1, c2 = st.columns(2)
    codes = list(LANGS)
    rlang = c1.selectbox("Language for my reports", codes, index=pick(codes, g("report_lang", "en")),
                         format_func=lambda c: LANGS[c][2])
    cur = {v: k for k, v in AUTO.items()}.get(g("auto_send", "none"), "Do not send automatically")
    auto_lbl = c2.selectbox("Send my report after each check", list(AUTO), index=pick(list(AUTO), cur))
    return dict(age=int(age), sex=sex, town=town.strip(), height_cm=float(height), weight_kg=float(weight),
                blood_group=blood, skin_type=skin_type, family_history=family, prev_skin_cancer=prev,
                sun_exposure=sun, conditions=", ".join(conds), allergies=allergies.strip(),
                emergency_name=em_name.strip(), emergency_phone=norm_phone(em_phone),
                report_lang=rlang, auto_send=AUTO[auto_lbl])


def register_form():
    st.subheader("Create your account")
    with st.form("reg_form"):
        st.markdown("**Your login**")
        name = st.text_input("Full name")
        c1, c2 = st.columns(2)
        phone = c1.text_input("Mobile number (10 digits). You will log in with this.")
        email = c2.text_input("Email (needed if you want reports by email)")
        c1, c2 = st.columns(2)
        pw = c1.text_input("Choose a password (at least 8 characters)", type="password")
        pw2 = c2.text_input("Type the password again", type="password")

        st.markdown("**Your photograph** (a clear photo of your face, so your record is yours)")
        up = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"], key="reg_photo")
        cam = st.camera_input("...or take one now", key="reg_cam")

        st.markdown("**About you**")
        d = details_fields()
        consent = st.checkbox("I agree that my photos and details are stored and used for my skin check, "
                              "and that a doctor may review them. I understand this app does not give a diagnosis.")
        ok = st.form_submit_button("Create my account", type="primary")
    if not ok:
        return
    errors = []
    ph = norm_phone(phone)
    if not name.strip():
        errors.append("Please enter your full name.")
    if not valid_phone(ph):
        errors.append("Please enter a valid 10-digit mobile number.")
    if len(pw) < 8:
        errors.append("The password must be at least 8 characters.")
    elif pw != pw2:
        errors.append("The two passwords do not match.")
    if d["auto_send"] in ("email", "both") and "@" not in email:
        errors.append("Add your email address, or choose a different way to get your report.")
    photo_file = up or cam
    if photo_file is None:
        errors.append("Please add your photograph.")
    if not consent:
        errors.append("Please tick the agreement box to continue.")
    if valid_phone(ph) and q("SELECT id FROM patients WHERE phone=?", (ph,), one=True):
        errors.append("This phone number already has an account. Please log in instead.")
    photo = None
    if photo_file is not None:
        try:
            photo = process_profile_photo(photo_file)
        except Exception:
            errors.append("The photograph could not be read. Please try a different one.")
    if errors:
        for e in errors:
            st.error(e)
        return
    row = dict(name=name.strip(), phone=ph, email=email.strip(), consent_at=now(), created_at=now(),
               pw_hash=hash_password(pw), photo=photo, **d)
    cols = list(row)
    try:
        pid = q(f"INSERT INTO patients({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                tuple(row.values()), commit=True)
    except sqlite3.IntegrityError:
        st.error("This phone number already has an account. Please log in instead.")
        return
    st.session_state["pid"] = pid
    st.rerun()


def login_form():
    st.subheader("Patient login")
    with st.form("login_form"):
        phone = st.text_input("Phone number")
        pw = st.text_input("Password", type="password")
        ok = st.form_submit_button("Log in", type="primary")
    if ok:
        err = try_login(phone, pw)
        if err:
            st.error(err)
        else:
            st.rerun()


def auth_tabs():
    tl, tr = st.tabs(["Log in", "Register"])
    with tl:
        login_form()
    with tr:
        register_form()


def require_login():
    """Every patient page starts with this. Returns the logged-in patient or None."""
    p = current_patient()
    if p is None:
        st.warning("Please log in or register to see this page.")
        auth_tabs()
    return p


# ---------------- result display ----------------
def concern_class(s):
    """Which guidance to show: a class code, or 'routine' / 'inconclusive'."""
    key = s["triage"]
    if s["probs"] is None:
        return "routine" if key == "ROUTINE" else "inconclusive"
    if key in ("ROUTINE", "INCONCLUSIVE"):
        return key.lower()
    pr = json.loads(s["probs"])
    top = CLASSES[int(np.argmax(pr))]
    if key in ("URGENT", "SOON") and top not in MALIGNANT:
        top = max(MALIGNANT, key=lambda c: pr[CLASSES.index(c)])
    return top


# ---------------- sending the report (email and SMS) ----------------
REPORT_L = {
    "en": {"title": "DermaCheck skin check report", "patient": "Patient", "date": "Date",
           "level": "Risk level", "note": "Doctor's note", "pdf": "A PDF copy (in English) is attached."},
    "ta": {"title": "DermaCheck தோல் பரிசோதனை அறிக்கை", "patient": "நோயாளி", "date": "தேதி",
           "level": "ஆபத்து நிலை", "note": "மருத்துவரின் குறிப்பு", "pdf": "PDF நகல் (ஆங்கிலத்தில்) இணைக்கப்பட்டுள்ளது."},
    "hi": {"title": "DermaCheck त्वचा जाँच रिपोर्ट", "patient": "मरीज़", "date": "तारीख़",
           "level": "जोखिम स्तर", "note": "डॉक्टर का नोट", "pdf": "PDF प्रति (अंग्रेज़ी में) संलग्न है।"},
    "te": {"title": "DermaCheck చర్మ పరీక్ష నివేదిక", "patient": "రోగి", "date": "తేదీ",
           "level": "ప్రమాద స్థాయి", "note": "వైద్యుని గమనిక", "pdf": "PDF కాపీ (ఇంగ్లీష్‌లో) జతచేయబడింది."},
    "ml": {"title": "DermaCheck ചർമ്മ പരിശോധന റിപ്പോർട്ട്", "patient": "രോഗി", "date": "തീയതി",
           "level": "അപകടനില", "note": "ഡോക്ടറുടെ കുറിപ്പ്", "pdf": "PDF പകർപ്പ് (ഇംഗ്ലീഷിൽ) ഘടിപ്പിച്ചിരിക്കുന്നു."},
}


def ui_text(lang, key):
    return UI.get(lang, {}).get(key) or UI["en"].get(key, key)


def email_ready():
    return bool(secret("SMTP_USER") and secret("SMTP_PASSWORD"))


def sms_provider():
    """'fast2sms', 'twilio' or None. Choose with SMS_PROVIDER, otherwise whichever keys are present."""
    has_f2s = bool(secret("FAST2SMS_API_KEY"))
    has_tw = bool(secret("TWILIO_SID") and secret("TWILIO_TOKEN")
                  and (secret("TWILIO_FROM") or secret("TWILIO_MESSAGING_SERVICE_SID")))
    want = str(secret("SMS_PROVIDER", "") or "").lower()
    if want == "fast2sms":
        return "fast2sms" if has_f2s else None
    if want == "twilio":
        return "twilio" if has_tw else None
    return "fast2sms" if has_f2s else ("twilio" if has_tw else None)


def sms_ready():
    return sms_provider() is not None


def missing_settings():
    miss = []
    if not email_ready():
        miss += [n for n in ("SMTP_USER", "SMTP_PASSWORD") if not secret(n)]
    if not sms_ready():
        miss.append("FAST2SMS_API_KEY / TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM")
    return miss


def report_parts(p, s, lang):
    R = REPORT_L.get(lang, REPORT_L["en"])
    guide = GUIDE.get(lang, GUIDE["en"])[concern_class(s)]
    key = s["triage"]
    status = ui_text(lang, "approved") if s["status"] == "Approved" else ui_text(lang, "prelim")
    return R, guide, key, status


def report_html(p, s, lang):
    R, guide, key, status = report_parts(p, s, lang)
    e = _html.escape
    steps = "".join(f"<li>{e(x)}</li>" for x in guide["steps"])
    note = f"<p><b>{e(R['note'])}:</b> {e(s['doctor_note'])}</p>" if s["doctor_note"] else ""
    return (f"<div style='font-family:Arial,Helvetica,sans-serif;max-width:560px'>"
            f"<h2 style='color:#0F766E'>{e(R['title'])}</h2>"
            f"<p>{e(R['patient'])}: <b>{e(p['name'])}</b><br>{e(R['date'])}: {e(s['created_at'])}</p>"
            f"<p style='background:{COLORS[key]};color:white;display:inline-block;padding:6px 14px;"
            f"border-radius:20px'><b>{e(R['level'])}: {e(ui_text(lang, 'lbl_' + key))}</b></p>"
            f"<p>{e(ui_text(lang, 'msg_' + key))}</p><p><i>{e(status)}</i></p>{note}"
            f"<h3>{e(guide['name'])}</h3><p>{e(guide['what'])}</p>"
            f"<h4>{e(ui_text(lang, 'h_steps'))}</h4><ol>{steps}</ol>"
            f"<p style='color:#555'>{e(ui_text(lang, 'not_dx'))}</p>"
            f"<p style='color:#555'>{e(R['pdf'])}</p></div>")


def report_text(p, s, lang):
    R, guide, key, status = report_parts(p, s, lang)
    lines = [R["title"], f"{R['patient']}: {p['name']}   {R['date']}: {s['created_at']}",
             f"{R['level']}: {ui_text(lang, 'lbl_' + key)}", ui_text(lang, "msg_" + key), status, "",
             guide["name"], guide["what"], "", ui_text(lang, "h_steps")]
    lines += [f"{n}. {x}" for n, x in enumerate(guide["steps"], 1)]
    if s["doctor_note"]:
        lines += ["", f"{R['note']}: {s['doctor_note']}"]
    lines += ["", ui_text(lang, "not_dx")]
    return "\n".join(lines)


def report_sms(p, s, lang):
    R, guide, key, status = report_parts(p, s, lang)
    first = guide["steps"][0] if guide["steps"] else ""
    return (f"DermaCheck: {R['level']}: {ui_text(lang, 'lbl_' + key)}. {ui_text(lang, 'msg_' + key)} "
            f"{first} {status}")[:600]


def send_email(to, subject, html_body, text_body, pdf_bytes, filename):
    import smtplib, ssl
    from email.message import EmailMessage
    host = str(secret("SMTP_HOST", "smtp.gmail.com")).strip()
    user = str(secret("SMTP_USER")).strip()
    pwd = str(secret("SMTP_PASSWORD")).replace(" ", "")      # Gmail shows App Passwords with spaces
    port = int(secret("SMTP_PORT", 587))
    msg = EmailMessage()
    msg["Subject"], msg["To"] = subject, to
    msg["From"] = secret("SMTP_FROM", user)
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")
    if pdf_bytes:
        msg.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename=filename)
    ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=30) as srv:
            srv.login(user, pwd)
            srv.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=30) as srv:
            srv.ehlo()
            srv.starttls(context=ctx)
            srv.ehlo()
            srv.login(user, pwd)
            srv.send_message(msg)


def send_sms(phone10, body):
    prov = sms_provider()
    if prov == "fast2sms":
        unicode_text = any(ord(ch) > 127 for ch in body)          # Tamil / Hindi etc.
        r = requests.post(
            "https://www.fast2sms.com/dev/bulkV2",
            headers={"authorization": str(secret("FAST2SMS_API_KEY")), "Content-Type": "application/json"},
            json={"route": str(secret("FAST2SMS_ROUTE", "q")), "message": body,
                  "language": "unicode" if unicode_text else "english", "flash": 0, "numbers": phone10},
            timeout=20)
        try:
            data = r.json()
        except Exception:
            data = {}
        if not (r.ok and data.get("return") is True):
            m = data.get("message")
            m = " ".join(m) if isinstance(m, list) else (m or r.text[:160])
            raise RuntimeError(f"Fast2SMS: {m}")
        return
    if prov == "twilio":
        form = {"To": country_code() + phone10, "Body": body}
        if secret("TWILIO_MESSAGING_SERVICE_SID"):
            form["MessagingServiceSid"] = secret("TWILIO_MESSAGING_SERVICE_SID")
        else:
            form["From"] = secret("TWILIO_FROM")
        r = requests.post(
            f"https://api.twilio.com/2010-04-01/Accounts/{secret('TWILIO_SID')}/Messages.json",
            data=form, auth=(secret("TWILIO_SID"), secret("TWILIO_TOKEN")), timeout=20)
        if not r.ok:
            try:
                m = r.json().get("message", r.text[:160])
            except Exception:
                m = r.text[:160]
            raise RuntimeError(f"Twilio: {m}")
        return
    raise RuntimeError("No SMS provider is set up.")


def why_failed(ex):
    """A short, plain reason a person (or the app owner) can act on."""
    import smtplib
    if isinstance(ex, smtplib.SMTPAuthenticationError):
        return ("The email login was refused. For Gmail, turn on 2-Step Verification and use a "
                "16-character App Password in SMTP_PASSWORD (not your normal password).")
    if isinstance(ex, smtplib.SMTPRecipientsRefused):
        return "The receiving address was refused. Check the email address on the profile."
    if isinstance(ex, smtplib.SMTPException):
        return f"({type(ex).__name__}) {str(ex)[:140]}"
    if isinstance(ex, OSError):
        return "Could not reach the mail server. Check SMTP_HOST and SMTP_PORT (Gmail: smtp.gmail.com, 587)."
    return f"({type(ex).__name__}) {str(ex)[:160]}"


def channels_for(auto):
    return {"email": ["email"], "sms": ["sms"], "both": ["email", "sms"]}.get(auto or "none", [])


def deliver_report(p, s, lang, channels):
    """Sends a report to the patient's OWN email / phone only. Returns [(channel, ok, message)]."""
    out = []
    for ch in channels:
        if ch == "email":
            if not p["email"]:
                out.append(("Email", False, "There is no email address on your profile."))
            elif not email_ready():
                out.append(("Email", False, "Email sending is not switched on yet. Please download the PDF instead."))
            else:
                try:
                    R = REPORT_L.get(lang, REPORT_L["en"])
                    try:
                        pdf = make_pdf(p, s)
                    except Exception:
                        pdf = None
                    send_email(p["email"], f"{R['title']} - {s['created_at'][:10]}", report_html(p, s, lang),
                               report_text(p, s, lang), pdf, f"DermaCheck_DC-{s['id']:05d}.pdf")
                    out.append(("Email", True, f"Report sent to {p['email']}."))
                except Exception as ex:
                    out.append(("Email", False, f"The email could not be sent. {why_failed(ex)}"))
        elif ch == "sms":
            if not sms_ready():
                out.append(("SMS", False, "SMS sending is not switched on yet. Please download the PDF instead."))
            else:
                try:
                    send_sms(p["phone"], report_sms(p, s, lang))
                    out.append(("SMS", True, f"Summary sent to {country_code()}{p['phone']}."))
                except Exception as ex:
                    out.append(("SMS", False, f"The SMS could not be sent. {why_failed(ex)}"))
    return out


def delivery_check_ui(p):
    """Lets the person (or the app owner) test email / SMS without running a screening."""
    with st.expander("Check email / SMS setup"):
        (st.success if email_ready() else st.warning)("Email is set up." if email_ready() else "Email is NOT set up yet.")
        (st.success if sms_ready() else st.warning)("SMS is set up." if sms_ready() else "SMS is NOT set up yet.")
        miss = missing_settings()
        if miss:
            st.caption("Missing settings: " + ", ".join(miss))
        c1, c2 = st.columns(2)
        msg = "Test message from DermaCheck AI. If you can read this, sending works."
        if c1.button("Send a test email", key="test_mail", disabled=not (email_ready() and p["email"])):
            try:
                send_email(p["email"], "DermaCheck AI test", f"<p>{_html.escape(msg)}</p>", msg, None, "")
                st.success(f"Test email sent to {p['email']}.")
            except Exception as ex:
                st.error(f"The email could not be sent. {why_failed(ex)}")
        if c2.button("Send a test SMS", key="test_sms", disabled=not sms_ready()):
            try:
                send_sms(p["phone"], "DermaCheck AI: " + msg)
                st.success(f"Test SMS sent to {country_code()}{p['phone']}.")
            except Exception as ex:
                st.error(f"The SMS could not be sent. {why_failed(ex)}")


def show_delivery(results):
    for ch, ok, msg in results:
        (st.success if ok else st.warning)(msg)


def send_report_ui(p, s, ctx):
    with st.expander("Send this report to me"):
        codes = list(LANGS)
        k = f"{ctx}{s['id']}"
        lang = st.selectbox("Language", codes, index=pick(codes, p["report_lang"] or "en"),
                            format_func=lambda c: LANGS[c][2], key=f"sl_{k}")
        opts = []
        if p["email"]:
            opts.append(f"Email ({p['email']})")
        opts.append(f"SMS ({country_code()} {p['phone']})")
        chosen = st.multiselect("Send it to", opts, default=opts[:1], key=f"sc_{k}")
        st.caption("Reports are only sent to the email address and phone number on your own profile.")
        if st.button("Send now", key=f"sn_{k}", disabled=not chosen):
            chans = ["email" if c.startswith("Email") else "sms" for c in chosen]
            with st.spinner("Sending..."):
                show_delivery(deliver_report(p, s, lang, chans))


def show_result(sid, ctx=""):
    me = st.session_state.get("pid")
    if not me:
        return
    # a patient can only ever open their own screenings
    s = q("SELECT * FROM screenings WHERE id=? AND patient_id=?", (sid, me), one=True)
    if s is None:
        return
    p = q("SELECT * FROM patients WHERE id=?", (me,), one=True)
    lang = st.session_state.get("lang", "en")
    key = s["triage"]
    st.markdown(f"<div class='badge' style='background:{COLORS[key]}'>{t('lbl_' + key)}</div>",
                unsafe_allow_html=True)
    st.write(t("msg_" + key))
    if s["status"] == "Approved":
        st.success(t("approved") + " " + (s["doctor_note"] or ""))
    else:
        st.warning(t("prelim"))

    gkey = concern_class(s)
    guide = GUIDE.get(lang, GUIDE["en"])[gkey]
    if gkey in CLASSES:
        title = t("finding") if gkey == s["top_class"] else t("main_concern")
        st.markdown(f"### {title}: {guide['name']}")
    else:
        st.markdown(f"### {guide['name']}")
    st.markdown(f"**{t('h_what')}**")
    st.write(guide["what"])
    st.markdown(f"**{t('h_steps')}**")
    for n, step in enumerate(guide["steps"], 1):
        st.write(f"{n}. {step}")
    st.info(t("not_dx"))
    st.caption("Want to speak to a doctor about this? Open the **Doctor** tab and ask for a call-back.")

    b1, b2 = st.columns(2)
    try:
        b1.download_button(t("pdf_btn"), make_pdf(p, s),
                           file_name=f"DermaCheck_DC-{s['id']:05d}.pdf",
                           mime="application/pdf", key=f"pdf{ctx}{sid}")
    except Exception as e:
        b1.error(f"PDF could not be created: {e}")
    if b2.button(t("listen"), key=f"voice{ctx}{sid}"):
        name = guide["name"] if lang == "en" else re.sub(r"\s*\([A-Za-z \-]+\)\s*$", "", guide["name"])
        text = " ".join([t("lbl_" + key) + ".", t("msg_" + key), name + ".", guide["what"]]
                        + guide["steps"] + [t("not_dx")])
        audio = speak(text, lang)
        if audio:
            st.audio(audio, format="audio/mp3")
        else:
            st.warning("Voice output is unavailable right now.")
    send_report_ui(p, s, ctx)

    with st.expander("Technical details (mainly for doctors)"):
        c1, c2, c3 = st.columns(3)
        c1.metric(t("m_binary"), f"{s['p_cancer']:.0%}")
        if s["mal"] is not None:
            c2.metric(t("m_mal"), f"{s['mal']:.0%}")
            c3.metric(t("m_class"), FULL[s["top_class"]])
            pr = json.loads(s["probs"])
            dfp = pd.DataFrame({"Class": [FULL[c] for c in CLASSES],
                                "Probability": pr}).sort_values("Probability")
            fig = px.bar(dfp, x="Probability", y="Class", orientation="h", range_x=[0, 1],
                         text=dfp["Probability"].map(lambda v: f"{v:.0%}"))
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, key=f"bar{ctx}{sid}")
            st.caption(f"EfficientNet: {FULL[s['eff_class']]}  |  ResNet18: {FULL[s['res_class']]}")
    show_comparison(s, ctx)


RANK = {"ROUTINE": 0, "INCONCLUSIVE": 1, "SOON": 2, "URGENT": 3}


def parse_dt(x):
    return dt.datetime.strptime(x, "%Y-%m-%d %H:%M")


def area_timeline(area_id, pid, key):
    rows = q("SELECT created_at,p_cancer,mal FROM screenings WHERE area_id=? AND patient_id=? "
             "ORDER BY id", (area_id, pid))
    if len(rows) < 2:
        return
    df = pd.DataFrame([dict(r) for r in rows]).rename(
        columns={"created_at": "Date", "p_cancer": "AI concern score",
                 "mal": "Detailed risk score"})
    long = df.melt("Date", var_name="Score", value_name="Value").dropna()
    fig = px.line(long, x="Date", y="Value", color="Score", markers=True, range_y=[0, 1])
    fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), yaxis_tickformat=".0%",
                      legend=dict(orientation="h", y=-0.3))
    st.plotly_chart(fig, key=key)


def show_comparison(s, ctx=""):
    """Compare a screening with the previous screening of the same skin area."""
    if not s["area_id"]:
        return
    area = q("SELECT * FROM skin_areas WHERE id=? AND patient_id=?",
             (s["area_id"], s["patient_id"]), one=True)
    if area is None:
        return
    st.divider()
    st.markdown(f"### How this spot has changed: {area['label']} ({area['body_site']})")
    prev = q("SELECT * FROM screenings WHERE area_id=? AND patient_id=? AND id<? "
             "ORDER BY id DESC LIMIT 1", (s["area_id"], s["patient_id"], s["id"]), one=True)
    if prev is None:
        st.info("This is the first check saved for this spot. Check the same spot again in a few weeks "
                "and DermaCheck will compare the two photos for you.")
        return

    days = (parse_dt(s["created_at"]) - parse_dt(prev["created_at"])).days
    a, b = st.columns(2)
    a.image(prev["thumb"], caption=f"Previous: {prev['created_at']}  ({prev['triage']})")
    b.image(s["thumb"], caption=f"This screening: {s['created_at']}  ({s['triage']})")

    dp = s["p_cancer"] - prev["p_cancer"]
    dm = (s["mal"] - prev["mal"]) if (s["mal"] is not None and prev["mal"] is not None) else None
    psz, nsz = prev["size_mm"] or 0, s["size_mm"] or 0
    m1, m2, m3 = st.columns(3)
    m1.metric("Time between photos", f"{days} day{'s' if days != 1 else ''}")
    m2.metric("AI concern score", f"{s['p_cancer']:.0%}", f"{dp * 100:+.0f} points", delta_color="inverse")
    if psz > 0 and nsz > 0:
        m3.metric("Size you entered", f"{nsz:g} mm", f"{nsz - psz:+g} mm", delta_color="inverse")
    else:
        m3.metric("Size you entered", f"{nsz:g} mm" if nsz else "not entered")

    signals = []
    if RANK[s["triage"]] > RANK[prev["triage"]]:
        signals.append(f"The risk level went up, from {prev['triage']} to {s['triage']}.")
    if dp >= 0.15:
        signals.append(f"The AI concern score went up by {dp * 100:.0f} points.")
    if dm is not None and dm >= 0.10:
        signals.append(f"The detailed risk score went up by {dm * 100:.0f} points.")
    if (s["abcde"] or 0) > (prev["abcde"] or 0):
        signals.append(f"You reported more ABCDE warning signs ({prev['abcde']} before, {s['abcde']} now).")
    if psz > 0 and nsz > 0 and (nsz - psz >= 1 or nsz >= psz * 1.2):
        signals.append(f"The size you entered grew from {psz:g} mm to {nsz:g} mm.")
    if signals:
        st.warning("**This spot may have changed since your last check.** Please show it to a skin doctor.")
        for x in signals:
            st.write("- " + x)
    else:
        st.success("No big change since your previous check.")
    st.caption("Scores can shift with lighting, distance and focus, so compare the two photos yourself too. "
               "This is not a diagnosis. Any spot that grows, changes colour, bleeds or itches needs a "
               "dermatologist, whatever the scores say.")
    area_timeline(s["area_id"], s["patient_id"], key=f"tl{ctx}{s['id']}")


# ---------------- pages ----------------
def page_home():
    p = current_patient()
    if p is None:
        st.markdown("## Welcome to DermaCheck")
        st.write("Check a spot on your skin, keep a record of how it changes, and ask a doctor to look at it.")
        auth_tabs()
        with st.expander("How does it work?"):
            for h, b_ in [("1. Create an account", "Use your mobile number, a password and your photo."),
                          ("2. Check a spot", "Take a close-up photo of one spot. The app tells you how urgent it looks."),
                          ("3. Keep track", "Check the same spot again later. The app shows what changed."),
                          ("4. Talk to a doctor", "Ask for a call-back. A doctor reviews your result."),
                          ("5. Get your report", "Download it, or get it by email or SMS in your own language.")]:
                st.markdown(f"**{h}** - {b_}")
        st.info(t("disclaimer"))
        return
    st.success(f"Welcome back, {p['name']}. Open **Dashboard** to check a spot, see your past checks "
               "or update your profile.")
    st.markdown("### What you can do here")
    st.write("Check a skin spot with your camera, track changes in the same spot over time, "
             "download or receive your report in your language, listen to the result, "
             "ask a doctor to call you, and find a hospital near you.")
    st.info(t("disclaimer"))


def abcde_form():
    items = ["Asymmetry: one half looks different from the other",
             "Border: the edges are irregular, ragged or blurred",
             "Colour: more than one colour (brown, black, red, white, blue)",
             "Diameter: bigger than about 6 mm (a pencil eraser)",
             "Evolving: it changed in size, shape or colour, or itches or bleeds"]
    with st.expander("A few questions about your spot (makes the result more reliable)"):
        return sum(st.checkbox(txt, key=f"abcde{n}") for n, txt in enumerate(items))


def page_screen(ctx="s"):
    p = require_login()
    if p is None:
        return
    st.info(f"👤 {p['name']}  |  Age {p['age']}  |  {p['sex']}")

    # --- which spot is this photo of?
    areas = q("SELECT * FROM skin_areas WHERE patient_id=? ORDER BY id DESC", (p["id"],))
    by_id = {a["id"]: a for a in areas}
    area_id = st.selectbox(
        "Which spot are you checking?", [0] + list(by_id), key=f"{ctx}_area",
        format_func=lambda i: "➕ A new spot" if i == 0 else f"{by_id[i]['label']} ({by_id[i]['body_site']})")
    new_label = new_site = None
    if area_id == 0:
        c1, c2 = st.columns(2)
        new_label = c1.text_input("Give this spot a name", placeholder="e.g. Mole on left forearm",
                                  max_chars=60, key=f"{ctx}_lbl")
        new_site = c2.selectbox("Where on your body?", SITES, key=f"{ctx}_site")
    else:
        last = q("SELECT created_at,triage,thumb FROM screenings WHERE area_id=? AND patient_id=? "
                 "ORDER BY id DESC LIMIT 1", (area_id, p["id"]), one=True)
        if last:
            c1, c2 = st.columns([1, 4])
            c1.image(last["thumb"], width=110)
            c2.write(f"You last checked this spot on **{last['created_at']}**. The new photo will be "
                     "compared with it, so try to use similar light and distance.")
        else:
            st.caption("You have not saved a check for this spot yet.")
    c1, c2 = st.columns(2)
    duration = c1.selectbox("How long have you noticed it?", DURATIONS, key=f"{ctx}_dur")
    size_mm = c2.number_input("About how wide is it, in mm? (optional)", 0.0, 100.0, 0.0, 0.5, key=f"{ctx}_size")
    symptoms = st.multiselect("Does the spot do any of these?", SYMPTOMS, key=f"{ctx}_sym")
    bin_thr, force2 = BIN_THRESHOLD, False

    tab_up, tab_cam = st.tabs(["Upload a photo of the spot", "Use camera"])
    with tab_up:
        f1 = st.file_uploader("Photo of the spot", type=["jpg", "jpeg", "png"], key=f"{ctx}_up")
    with tab_cam:
        f2 = st.camera_input("Take a photo of the spot", key=f"{ctx}_cam")
    file = f1 or f2
    if not file:
        st.write("Upload or take a close-up photo of one spot on your skin to begin.")
        return

    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    key = f"{file.name}-{file.size}"
    if st.session_state.get("key") != key:
        st.session_state["key"] = key
        st.session_state.pop("scr_id", None)
        st.session_state.pop("send_msgs", None)

    c1, c2 = st.columns([1, 2])
    c1.image(img, caption="Your photo", width="stretch")
    with c2:
        problems, warnings = check_image(img)
        for msg in warnings:
            st.warning(msg)
        for msg in problems:
            st.error(msg)
        confirmed = st.checkbox("This is a close-up photo of one spot on my skin", key=f"{ctx}_conf")
        flags = abcde_form()
        need_name = area_id == 0 and not (new_label or "").strip()
        if need_name:
            st.caption("Give the spot a name above to continue.")
        if st.button("Check my skin", type="primary", key=f"{ctx}_go",
                     disabled=bool(problems) or not confirmed or need_name):
            with st.spinner("Checking... the first time can take a minute"):
                r = analyse(img, bin_thr, force2)
                r["triage"] = triage_key(r, flags)
                r["abcde"] = flags
                aid = area_id
                if aid == 0:
                    aid = q("INSERT INTO skin_areas(patient_id,label,body_site,created_at) VALUES(?,?,?,?)",
                            (p["id"], new_label.strip(), new_site, now()), commit=True)
                elif aid not in by_id:   # never save into someone else's area
                    st.error("That spot does not belong to your account.")
                    return
                sid = save_screening(p["id"], r, img, aid, float(size_mm) if size_mm else None,
                                     duration, ", ".join(symptoms))
                st.session_state["scr_id"] = sid
                if channels_for(p["auto_send"]):
                    s_new = q("SELECT * FROM screenings WHERE id=?", (sid,), one=True)
                    st.session_state["send_msgs"] = deliver_report(
                        p, s_new, p["report_lang"] or "en", channels_for(p["auto_send"]))
    if st.session_state.get("scr_id"):
        st.divider()
        show_delivery(st.session_state.get("send_msgs", []))
        show_result(st.session_state["scr_id"], ctx)


def page_history(ctx="h"):
    p = require_login()
    if p is None:
        return
    st.subheader(f"Your past checks, {p['name']}")
    areas = q("SELECT * FROM skin_areas WHERE patient_id=? ORDER BY id DESC", (p["id"],))
    by_id = {a["id"]: a for a in areas}
    total = q("SELECT COUNT(*) c FROM screenings WHERE patient_id=?", (p["id"],), one=True)["c"]
    if not total:
        st.write("You have not checked anything yet. Use the New screening tab to check your first spot.")
        return
    unassigned = q("SELECT COUNT(*) c FROM screenings WHERE patient_id=? AND area_id IS NULL",
                   (p["id"],), one=True)["c"]
    options = ["all"] + list(by_id) + (["none"] if unassigned else [])

    def fmt(o):
        if o == "all":
            return "All my spots"
        if o == "none":
            return "Older checks (no spot name)"
        return f"{by_id[o]['label']} ({by_id[o]['body_site']})"

    choice = st.selectbox("Show", options, format_func=fmt, key=f"{ctx}_filter")
    sql = "SELECT id,created_at,triage,status,area_id FROM screenings WHERE patient_id=?"
    params = [p["id"]]
    if choice == "none":
        sql += " AND area_id IS NULL"
    elif choice != "all":
        sql += " AND area_id=?"
        params.append(choice)
        area_timeline(choice, p["id"], key=f"{ctx}_tl{choice}")
    rows = q(sql + " ORDER BY id DESC", tuple(params))
    for r in rows:
        where = f"  |  {by_id[r['area_id']]['label']}" if r["area_id"] in by_id else ""
        state = "Doctor reviewed" if r["status"] == "Approved" else "Waiting for doctor"
        with st.expander(f"{r['created_at']}  |  {t('lbl_' + r['triage'])}  |  {state}{where}"):
            show_result(r["id"], ctx)


def profile_tab(p):
    c1, c2 = st.columns([1, 3])
    if p["photo"]:
        c1.image(p["photo"], width=160)
    with c2:
        st.write(f"**{p['name']}**  |  Mobile {p['phone']}  |  {p['email'] or 'no email added'}")
        st.write(f"Age {p['age']}  |  {p['sex']}  |  {p['town'] or 'town not given'}  |  "
                 f"Blood group {p['blood_group'] or 'not known'}")
        st.write(f"Height {p['height_cm'] or '-'} cm  |  Weight {p['weight_kg'] or '-'} kg  |  "
                 f"BMI {bmi_text(p['height_cm'], p['weight_kg'])}")
        st.write(f"Health conditions: {p['conditions'] or 'none given'}")
        st.write(f"Skin and sun: {p['skin_type'] or 'not given'}  |  Family skin cancer: "
                 f"{p['family_history'] or 'not given'}  |  Had skin cancer: {p['prev_skin_cancer'] or 'not given'}")
        st.write(f"Allergies / medicines: {p['allergies'] or 'none given'}")
        st.write(f"Emergency contact: {p['emergency_name'] or 'none given'} {p['emergency_phone'] or ''}")
        st.write(f"Report language: {LANGS.get(p['report_lang'] or 'en', LANGS['en'])[2]}  |  "
                 f"Automatic sending: {({v: k for k, v in AUTO.items()}).get(p['auto_send'] or 'none')}")

    with st.expander("Edit my details"):
        with st.form("edit_profile"):
            email = st.text_input("Email", value=p["email"] or "")
            d = details_fields(p)
            new_photo = st.file_uploader("Replace my photograph (optional)", type=["jpg", "jpeg", "png"],
                                         key="edit_photo")
            saved = st.form_submit_button("Save changes", type="primary")
        if saved:
            photo = p["photo"]
            if new_photo is not None:
                try:
                    photo = process_profile_photo(new_photo)
                except Exception:
                    st.error("The photograph could not be read.")
                    return
            if d["auto_send"] in ("email", "both") and "@" not in email:
                st.error("Add your email address, or choose a different way to get your report.")
                return
            row = dict(email=email.strip(), photo=photo, **d)
            q(f"UPDATE patients SET {', '.join(k + '=?' for k in row)} WHERE id=?",
              tuple(row.values()) + (p["id"],), commit=True)
            st.success("Saved.")
            st.rerun()

    with st.expander("Change my password"):
        with st.form("change_pw"):
            old = st.text_input("Current password", type="password")
            new = st.text_input("New password (at least 8 characters)", type="password")
            new2 = st.text_input("Type the new password again", type="password")
            go = st.form_submit_button("Change password")
        if go:
            if not (p["pw_hash"] and verify_password(old, p["pw_hash"])):
                st.error("The current password is not correct.")
            elif len(new) < 8:
                st.error("The new password must be at least 8 characters.")
            elif new != new2:
                st.error("The two new passwords do not match.")
            else:
                q("UPDATE patients SET pw_hash=? WHERE id=?", (hash_password(new), p["id"]), commit=True)
                st.success("Password changed.")

    delivery_check_ui(p)


def overview_tab(p):
    rows = q("SELECT id,created_at,triage,status,area_id,doctor_note FROM screenings "
             "WHERE patient_id=? ORDER BY id DESC", (p["id"],))
    areas = q("SELECT * FROM skin_areas WHERE patient_id=? ORDER BY id DESC", (p["id"],))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Checks done", len(rows))
    m2.metric("Spots you track", len(areas))
    m3.metric("Waiting for doctor", sum(1 for r in rows if r["status"] == "Pending review"))
    m4.metric("Last check", rows[0]["created_at"][:10] if rows else "none yet")
    if not rows:
        st.info("You have not checked anything yet. Open the **New screening** tab to start.")
        return
    st.markdown("#### Your spots")
    table = []
    for a in areas:
        sc = [r for r in rows if r["area_id"] == a["id"]]
        if not sc:
            continue
        flag = ""
        if len(sc) >= 2 and RANK[sc[0]["triage"]] > RANK[sc[1]["triage"]]:
            flag = "Risk level went up"
        table.append({"Spot": f"{a['label']} ({a['body_site']})", "Checks": len(sc),
                      "Last checked": sc[0]["created_at"], "Latest risk level": sc[0]["triage"],
                      "Change": flag or ("-" if len(sc) < 2 else "No change in risk level")})
    if table:
        st.dataframe(pd.DataFrame(table), hide_index=True)
    notes = [r for r in rows if r["status"] == "Approved" and r["doctor_note"]]
    if notes:
        st.markdown("#### Latest doctor note")
        st.write(f"{notes[0]['created_at']} (DC-{notes[0]['id']:05d}): {notes[0]['doctor_note']}")


def page_dashboard():
    p = require_login()
    if p is None:
        return
    c1, c2, c3 = st.columns([1, 5, 1.4])
    if p["photo"]:
        c1.image(p["photo"], width=90)
    c2.markdown(f"### Welcome, {p['name']}")
    c2.caption("You can only see your own information on this page.")
    if c3.button("Log out", key="logout_dash"):
        logout()
    t1, t2, t3, t4 = st.tabs(["Overview", "New screening", "History", "My profile"])
    with t1:
        overview_tab(p)
    with t2:
        page_screen("ds")
    with t3:
        page_history("dh")
    with t4:
        profile_tab(p)


def page_analytics():
    st.subheader("Analytics (all screenings, no personal details)")
    con = db()
    df = pd.read_sql_query("SELECT created_at,triage,status,top_class,p_cancer FROM screenings", con)
    con.close()
    if df.empty:
        st.info("No data yet. Run a screening first.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total", len(df))
    c2.metric("Pending review", int((df["status"] == "Pending review").sum()))
    c3.metric("Urgent", int((df["triage"] == "URGENT").sum()))
    c4.metric("Average cancer probability", f"{df['p_cancer'].mean():.0%}")
    left, right = st.columns(2)
    pie = px.pie(df, names="triage", hole=0.5, color="triage", color_discrete_map=COLORS,
                 title="Priority levels")
    left.plotly_chart(pie, key="an_pie")
    tc = df["top_class"].dropna().map(FULL).value_counts().reset_index()
    tc.columns = ["Class", "Count"]
    if not tc.empty:
        right.plotly_chart(px.bar(tc, x="Class", y="Count", title="Most likely class"), key="an_bar")
    df["day"] = df["created_at"].str[:10]
    per_day = df.groupby("day").size().reset_index(name="Screenings")
    st.plotly_chart(px.line(per_day, x="day", y="Screenings", markers=True,
                            title="Screenings per day"), key="an_line")


# ---------------- assistant (RAG-lite) ----------------
KB = [
    {"title": "Melanoma", "text": "Melanoma is the most serious common skin cancer because it can spread to other organs. It often looks like a dark, uneven or changing mole. Found early it is usually curable by surgery. Anyone with a suspicious lesion should see a dermatologist urgently. Only a biopsy can confirm it."},
    {"title": "Basal cell carcinoma", "text": "Basal cell carcinoma is the most common skin cancer. It grows slowly and rarely spreads, but it can damage nearby skin if left alone. It often looks like a pearly bump or a sore that does not heal. Treatment is usually surgery, and a dermatologist decides the best option."},
    {"title": "Actinic keratosis", "text": "Actinic keratosis is a rough, scaly patch caused by long-term sun damage. It is precancerous, meaning a small number can turn into squamous cell carcinoma. A dermatologist may treat it with freezing or creams. Daily sun protection lowers the risk."},
    {"title": "Benign keratosis-like lesions", "text": "Benign keratosis-like lesions, including seborrheic keratosis, are non-cancerous growths that look waxy or stuck on. They usually need no treatment. They can be removed if they are irritated or for cosmetic reasons. Any that change or bleed should be checked."},
    {"title": "Dermatofibroma", "text": "A dermatofibroma is a harmless firm bump, often on the legs. It usually needs no treatment. It can be removed if it is painful or bothersome."},
    {"title": "Melanocytic nevus (mole)", "text": "A melanocytic nevus is a common mole and is usually harmless. Check moles regularly with the ABCDE rules and photograph them every few months to notice changes. See a dermatologist if one changes."},
    {"title": "Vascular lesions", "text": "Vascular lesions, such as cherry angiomas, are made of small blood vessels and are usually harmless. A dermatologist can confirm the type. Laser treatment is available if the person wants them removed."},
    {"title": "ABCDE warning signs", "text": "ABCDE stands for Asymmetry, Border irregularity, Colour variation, Diameter larger than about 6 mm, and Evolving (changing). Two or more signs mean the spot should be checked by a dermatologist."},
    {"title": "Sun safety", "text": "Use broad-spectrum sunscreen of SPF 30 or higher, wear a hat and long sleeves, seek shade in the middle of the day, and avoid tanning beds. Examine your skin once a month, including hard-to-see areas."},
    {"title": "When to see a doctor", "text": "See a doctor for a spot that is new, changing, bleeding, itching, painful, or a sore that does not heal within about four weeks. Do not wait for a screening app to confirm a worrying spot."},
    {"title": "About DermaCheck AI", "text": "DermaCheck AI is a screening aid. Its models were trained on dermoscopy images, and accuracy on phone photos is unknown. It cannot diagnose skin cancer. A doctor must review every result."},
]
STOP = set("the a an is are of to in and or for what how do does can i my me it this that with on be".split())


def retrieve(query, k=3):
    words = set(re.findall(r"[a-z]+", query.lower())) - STOP
    scored = []
    for i, d in enumerate(KB):
        doc = set(re.findall(r"[a-z]+", (d["title"] + " " + d["text"]).lower()))
        scored.append((len(words & doc), i))
    scored.sort(reverse=True)
    if not scored or scored[0][0] == 0:
        return list(range(len(KB)))       # no keyword match (for example a Tamil question): use all
    return [i for s, i in scored[:k] if s > 0]


def ask_gemini(prompt):
    key = secret("GEMINI_API_KEY")
    if not key:
        return None
    try:
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
            headers={"x-goog-api-key": key}, timeout=40,
            json={"contents": [{"parts": [{"text": prompt}]}]})
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return None


def page_assistant():
    st.subheader("Skin health assistant")
    st.caption("Answers only from a small knowledge base. It cannot diagnose or advise on medicines.")
    hist = st.session_state.setdefault("chat", [])
    for m in hist:
        st.chat_message(m["role"]).write(m["content"])
    question = st.chat_input("Ask about a lesion type, ABCDE, sun safety...")
    if not question:
        return
    hist.append({"role": "user", "content": question})
    st.chat_message("user").write(question)
    idx = retrieve(question)
    sources = "\n".join(f"[{n + 1}] {KB[i]['title']}: {KB[i]['text']}" for n, i in enumerate(idx))
    report = ""
    p = current_patient()
    if p:
        s = q("SELECT * FROM screenings WHERE patient_id=? ORDER BY id DESC", (p["id"],), one=True)
        if s:
            report = (f"PATIENT REPORT: priority {s['triage']}, status {s['status']}, "
                      f"most likely class {FULL.get(s['top_class'], 'not run')}, "
                      f"doctor note: {s['doctor_note'] or 'none'}.")
    lang = LANGS[st.session_state.get("lang", "en")][0]
    prompt = (f"You are the DermaCheck assistant. Answer ONLY from the SOURCES and PATIENT REPORT. "
              f"Never diagnose and never give drug doses. If the answer is not covered, say you do "
              f"not know and advise seeing a dermatologist. Cite sources like [1]. "
              f"Reply in {lang} in under 150 words.\n\nSOURCES:\n{sources}\n\n{report}\n\n"
              f"QUESTION: {question}")
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            ans = ask_gemini(prompt)
        if ans is None:
            ans = ("The AI answer service is not set up, so here are the most relevant passages "
                   "from the knowledge base:\n\n" + sources)
        st.write(ans)
        st.caption("Sources: " + ", ".join(f"[{n + 1}] {KB[i]['title']}" for n, i in enumerate(idx)))
    hist.append({"role": "assistant", "content": ans})


# ---------------- hospital finder ----------------
def haversine(la1, lo1, la2, lo2):
    r = 6371.0
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def page_hospitals():
    st.subheader("Hospital finder")
    place = st.text_input("Town or city", placeholder="Enter your nearest town or city")
    radius = st.slider("Search radius (km)", 5, 50, 15)
    if st.button("Find hospitals") and place.strip():
        hdr = {"User-Agent": "DermaCheckAI/1.0 (student project)"}
        try:
            g = requests.get("https://nominatim.openstreetmap.org/search",
                             params={"q": place, "format": "json", "limit": 1},
                             headers=hdr, timeout=20).json()
            if not g:
                st.warning("Place not found. Try a bigger town name.")
                return
            lat, lon = float(g[0]["lat"]), float(g[0]["lon"])
            rad = radius * 1000
            query = (f'[out:json][timeout:25];(node["amenity"="hospital"](around:{rad},{lat},{lon});'
                     f'way["amenity"="hospital"](around:{rad},{lat},{lon}););out center 40;')
            data = requests.post("https://overpass-api.de/api/interpreter",
                                 data={"data": query}, headers=hdr, timeout=40).json()
            rows = []
            for e in data.get("elements", []):
                tags = e.get("tags", {})
                la = e.get("lat") or e.get("center", {}).get("lat")
                lo = e.get("lon") or e.get("center", {}).get("lon")
                if la is None or lo is None:
                    continue
                rows.append({"Hospital": tags.get("name", "(unnamed)"), "lat": la, "lon": lo,
                             "Phone": tags.get("phone", ""),
                             "Distance (km)": round(haversine(lat, lon, la, lo), 1)})
            if not rows:
                st.warning("No hospitals found in OpenStreetMap for this area. Try a larger radius.")
                return
            df = pd.DataFrame(rows).sort_values("Distance (km)")
            st.map(df[["lat", "lon"]])
            st.dataframe(df[["Hospital", "Distance (km)", "Phone"]])
            st.caption("Data comes from OpenStreetMap and may be incomplete. It does not show whether "
                       "a dermatology department is available, so call ahead.")
        except Exception as e:
            st.error(f"The hospital search failed. Please try again later. ({e})")


# ---------------- doctor page ----------------
def tel_link(phone10):
    return f"tel:{country_code()}{phone10}"


def patient_summary(p):
    st.write(f"**{p['name']}**, age {p['age']}, {p['sex']}  |  Mobile: [{p['phone']}]({tel_link(p['phone'])})")
    st.write(f"Height {p['height_cm'] or '-'} cm, weight {p['weight_kg'] or '-'} kg, BMI "
             f"{bmi_text(p['height_cm'], p['weight_kg'])}, blood group {p['blood_group'] or '-'}")
    st.write(f"Conditions: {p['conditions'] or 'none given'}  |  Allergies / medicines: {p['allergies'] or 'none given'}")
    st.write(f"Skin: {p['skin_type'] or '-'}  |  Family skin cancer: {p['family_history'] or '-'}  |  "
             f"Had skin cancer: {p['prev_skin_cancer'] or '-'}  |  Sun: {p['sun_exposure'] or '-'}")


def patient_consult_ui():
    st.markdown("### Talk to a doctor")
    phone = secret("DOCTOR_PHONE")
    who = secret("DOCTOR_NAME", "the clinic")
    if phone:
        st.markdown(f"To speak to {who} now, call: **[{phone}](tel:{phone})**")
    else:
        st.caption("The clinic's phone number has not been added yet. You can still ask for a call-back below.")
    p = require_login()
    if p is None:
        return
    rows = q("SELECT id,created_at,triage FROM screenings WHERE patient_id=? ORDER BY id DESC LIMIT 10", (p["id"],))
    opts = [0] + [r["id"] for r in rows]
    lab = {r["id"]: f"{r['created_at']} ({t('lbl_' + r['triage'])})" for r in rows}
    open_n = q("SELECT COUNT(*) c FROM consults WHERE patient_id=? AND status='Open'", (p["id"],), one=True)["c"]
    st.markdown("#### Ask a doctor to call you")
    if open_n >= 3:
        st.info("You already have 3 requests waiting. Please wait for the doctor to reply.")
    else:
        with st.form("consult_form"):
            sid = st.selectbox("Is this about one of your checks?", opts,
                               format_func=lambda i: "No, a general question" if i == 0 else lab[i])
            msg = st.text_area("What would you like to ask the doctor?", max_chars=600)
            when = st.selectbox("Best time to call you", ["Morning", "Afternoon", "Evening", "Any time"])
            st.caption(f"The doctor will call {country_code()} {p['phone']}.")
            go = st.form_submit_button("Request a call-back", type="primary")
        if go:
            q("INSERT INTO consults(patient_id,screening_id,message,preferred_time,status,created_at,updated_at) "
              "VALUES(?,?,?,?,?,?,?)", (p["id"], sid or None, msg.strip(), when, "Open", now(), now()), commit=True)
            st.success("Your request was sent. A doctor will call you.")
            st.rerun()
    mine = q("SELECT * FROM consults WHERE patient_id=? ORDER BY id DESC", (p["id"],))
    if mine:
        st.markdown("#### Your requests")
        names = {"Open": "Waiting for the doctor", "Called": "The doctor has called you", "Closed": "Finished"}
        for c in mine:
            with st.expander(f"{c['created_at']}  |  {names.get(c['status'], c['status'])}"):
                st.write(c["message"] or "(no message)")
                st.caption(f"Best time: {c['preferred_time']}")
                if c["doctor_reply"]:
                    st.success("Doctor's reply: " + c["doctor_reply"])


def doctor_login():
    code = secret("DOCTOR_PASSCODE")
    if not code:
        st.info("Doctor login is switched off. The app owner turns it on by adding a line "
                "`DOCTOR_PASSCODE = \"choose-a-passcode\"` in the app's Secrets "
                "(Streamlit Cloud: Manage app > Settings > Secrets).")
        return
    if st.session_state.get("doc_fail", 0) >= 5:
        st.error("Too many wrong passcodes. Reload the page and try again later.")
        return
    with st.form("doc_login"):
        entered = st.text_input("Doctor passcode", type="password")
        ok = st.form_submit_button("Enter")
    if ok:
        if hmac.compare_digest(entered.encode(), str(code).encode()):
            st.session_state["doc_ok"] = True
            st.rerun()
        st.session_state["doc_fail"] = st.session_state.get("doc_fail", 0) + 1
        st.error("Wrong passcode.")


def doctor_requests():
    flt = st.radio("Show", ["Open", "Called", "Closed", "All"], horizontal=True, key="cr_flt")
    sql = "SELECT * FROM consults" + ("" if flt == "All" else " WHERE status=?") + " ORDER BY id DESC"
    rows = q(sql, () if flt == "All" else (flt,))
    if not rows:
        st.write("No requests here.")
    for c in rows:
        p = q("SELECT * FROM patients WHERE id=?", (c["patient_id"],), one=True)
        if p is None:
            continue
        with st.expander(f"{c['created_at']}  |  {p['name']}  |  {c['status']}  |  best time: {c['preferred_time']}"):
            patient_summary(p)
            st.write("**Patient's message:** " + (c["message"] or "(none)"))
            if c["screening_id"]:
                sc = q("SELECT * FROM screenings WHERE id=?", (c["screening_id"],), one=True)
                if sc:
                    a, b = st.columns([1, 3])
                    a.image(sc["thumb"], width=120)
                    b.write(f"Related check: {sc['created_at']}, AI risk level **{sc['triage']}**. "
                            f"Reported: {sc['duration'] or '-'}; {sc['symptoms'] or 'no symptoms ticked'}.")
            reply = st.text_area("Reply or note for the patient", value=c["doctor_reply"] or "", key=f"cr_r{c['id']}")
            status = st.selectbox("Status", ["Open", "Called", "Closed"],
                                  index=["Open", "Called", "Closed"].index(c["status"]), key=f"cr_s{c['id']}")
            if st.button("Save", key=f"cr_b{c['id']}"):
                q("UPDATE consults SET doctor_reply=?, status=?, updated_at=? WHERE id=?",
                  (reply.strip(), status, now(), c["id"]), commit=True)
                st.rerun()


def page_doctor():
    if not st.session_state.get("doc_ok"):
        tp, td = st.tabs(["Talk to a doctor", "Doctor login"])
        with tp:
            patient_consult_ui()
        with td:
            doctor_login()
        return
    a, b = st.columns([5, 1])
    a.subheader("Doctor area")
    if b.button("Doctor log out", key="doc_logout"):
        st.session_state["doc_ok"] = False
        st.rerun()
    n_open = q("SELECT COUNT(*) c FROM consults WHERE status='Open'", one=True)["c"]
    n_pend = q("SELECT COUNT(*) c FROM screenings WHERE status='Pending review'", one=True)["c"]
    t1, t2, t3, t4 = st.tabs([f"Call-back requests ({n_open})", f"Checks to review ({n_pend})",
                              "Analytics", "Model details"])
    with t1:
        doctor_requests()
    with t2:
        doctor_review()
    with t3:
        page_analytics()
    with t4:
        page_eval()


def doctor_review():
    if st.session_state.get("doc_notice"):
        st.success(st.session_state.pop("doc_notice"))
    flt = st.radio("Show", ["Pending review", "Approved", "All"], horizontal=True)
    sql = "SELECT id,created_at,triage,status FROM screenings"
    rows = q(sql + (" ORDER BY id DESC" if flt == "All"
                    else " WHERE status=? ORDER BY id DESC"), () if flt == "All" else (flt,))
    if not rows:
        st.write("Nothing to show.")
        return
    labels = {f"DC-{r['id']:05d} | {r['created_at']} | {r['triage']} | {r['status']}": r["id"]
              for r in rows}
    sid = labels[st.selectbox("Select a screening", list(labels))]
    s = q("SELECT * FROM screenings WHERE id=?", (sid,), one=True)
    p = q("SELECT * FROM patients WHERE id=?", (s["patient_id"],), one=True)
    c1, c2 = st.columns([1, 2])
    c1.image(s["thumb"], caption=f"{p['name']}, {p['age']}, {p['sex']}")
    if s["area_id"]:
        ar = q("SELECT label,body_site FROM skin_areas WHERE id=?", (s["area_id"],), one=True)
        if ar:
            c1.caption(f"Area: {ar['label']} ({ar['body_site']})")
    with c2:
        st.write(f"AI priority: **{s['triage']}**  |  Binary cancer probability: **{s['p_cancer']:.0%}**")
        if s["mal"] is not None:
            st.write(f"Malignant score {s['mal']:.0%}. Top class **{FULL[s['top_class']]}** "
                     f"(EfficientNet: {FULL[s['eff_class']]}, ResNet18: {FULL[s['res_class']]})")
        st.write(f"ABCDE signs reported: {s['abcde']} of 5. Noticed for: {s['duration'] or '-'}. "
                 f"Symptoms: {s['symptoms'] or 'none ticked'}.")
        patient_summary(p)
        final = st.selectbox("Final priority", list(COLORS),
                             index=list(COLORS).index(s["triage"]))
        note = st.text_area("Doctor's note", value=s["doctor_note"] or "")
        if st.button("Approve and release", type="primary"):
            q("UPDATE screenings SET triage=?, doctor_note=?, status='Approved' WHERE id=?",
              (final, note, sid), commit=True)
            note_txt = "Approved. The patient will see the reviewed result."
            if channels_for(p["auto_send"]):
                s2 = q("SELECT * FROM screenings WHERE id=?", (sid,), one=True)
                res = deliver_report(p, s2, p["report_lang"] or "en", channels_for(p["auto_send"]))
                note_txt += " " + " ".join(m for _, _, m in res)
            st.session_state["doc_notice"] = note_txt
            st.rerun()


# ---------------- evaluation page ----------------
def page_eval():
    st.subheader("Model evaluation and limitations")
    st.caption("Honest numbers. Figures marked 'self-reported' come from the model authors, not from us.")
    rows = [
        ["Binary classifier (RifanaBarvin)", "Stage 1", "About 75% validation accuracy in training. In our test on 105 images, 31-36% of akiec/bcc/mel images were missed at thresholds 0.3-0.6.", "Our test"],
        ["EfficientNet-B0 (adeIaide)", "Stage 2", "Accuracy 86.4%, balanced accuracy 79.6%, macro-F1 0.764 on 2,026 images split by lesion.", "Self-reported"],
        ["ResNet18 (miloszkrawczyk)", "Stage 2", "Malignant recall 92% at threshold 0.15, but 383 of 1,194 benign images flagged. Top-class accuracy 74.9%.", "Self-reported"],
        ["Original 7-class model (dhanush-06)", "Not used", "Predicted 'df' for almost every image in our test. Treated as broken.", "Our test"],
        ["Third model (dhanush-06)", "Not used", "Outputs showed no class pattern. Treated as unusable.", "Our test"],
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Model", "Role", "Result", "Source"]))
    st.markdown("### Known limitations")
    st.write("- All models were trained on dermoscopy images. Accuracy on phone photos, and on darker skin tones, is unknown.")
    st.write("- The models give an answer for any image. The image check only blocks portraits, dark, bright, tiny or detail-free photos.")
    st.write("- If the first-stage model misses a cancer, the 7-class models never see it. The 'Always run the 7-class models' option reduces this risk.")
    st.write("- Test results from the Kaggle images are optimistic because the models may have seen similar images in training.")
    st.write("- Thresholds for priority levels are provisional and not clinically validated.")


# ---------------- main layout ----------------
init_db()

PAGES = ["home", "dashboard", "screen", "history", "assistant", "hospitals", "doctor"]
ICONS = ["house", "person-circle", "camera", "clock-history", "chat-dots", "hospital", "person-badge"]

with st.sidebar:
    # 1) college logo + app name
    side_top = ""
    if LOGO_URI:
        side_top += f"<div class='side-logo'><img src='{LOGO_URI}' alt='logo'>"
        if COLLEGE_NAME:
            side_top += f"<div class='side-college'>{_html.escape(COLLEGE_NAME)}</div>"
        side_top += "</div>"
    side_top += "<div class='side-app'>🩺 DermaCheck AI</div>"
    st.markdown(side_top, unsafe_allow_html=True)

    # 2) profile card (filled in after the language is known, but shown here at the top)
    profile_box = st.container()

    # 3) language
    st.session_state["lang"] = st.session_state.get("lang_code", "en")   # so this label is translated too
    code = st.selectbox("Language", list(LANGS), format_func=lambda c: LANGS[c][2], key="lang_code")
    st.session_state["lang"] = code

    _me = current_patient()
    with profile_box:
        if _me is not None:
            if _me["photo"]:
                av = f"<img class='avatar' src='{data_uri(_me['photo'], 'image/jpeg')}' alt='profile'>"
            else:
                av = f"<div class='avatar-fallback'>{_html.escape((_me['name'] or '?')[:1].upper())}</div>"
            st.markdown(f"<div class='profile-card'>{av}<div><div class='pname'>{_html.escape(_me['name'])}</div>"
                        f"<div class='psub'>{tr('Mobile')} {_html.escape(str(_me['phone']))}</div>"
                        f"<div class='psub'>✅ {tr('Logged in')}</div></div></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='profile-card'><div class='avatar-fallback'>👤</div><div>"
                        f"<div class='pname'>{tr('Not logged in')}</div>"
                        f"<div class='psub'>{tr('Log in or register to start')}</div></div></div>",
                        unsafe_allow_html=True)

    # 4) navigation (all pages)
    default_idx = min(st.session_state.get("nav_idx", 0), len(PAGES) - 1)
    labels = [t("nav_" + pg) for pg in PAGES]
    sel = option_menu(None, labels, icons=ICONS, orientation="vertical", default_index=default_idx,
                      styles={"nav-link": {"font-size": "15px", "text-align": "left"},
                              "nav-link-selected": {"background-color": "#0F766E"}})

    # 5) log out + disclaimer
    if _me is not None:
        if st.button("Log out", key="logout_side", width="stretch"):
            logout()
    st.caption(t("disclaimer"))

st.session_state["nav_idx"] = labels.index(sel)
page = PAGES[labels.index(sel)]

_who = (" | " + tr("Logged in") + ": " + _html.escape(_me["name"])) if _me is not None else ""
_logo_html = f"<img class='hero-logo' src='{LOGO_URI}' alt='college logo'>" if LOGO_URI else ""
st.markdown(f"<div class='hero'>{_logo_html}<div><h1>🩺 DermaCheck AI</h1><p>{t('sub')}{_who}</p></div></div>",
            unsafe_allow_html=True)

{"home": page_home, "screen": page_screen, "history": page_history,
 "dashboard": page_dashboard, "assistant": page_assistant, "hospitals": page_hospitals,
 "doctor": page_doctor}[page]()

st.divider()
st.caption(t("disclaimer"))
