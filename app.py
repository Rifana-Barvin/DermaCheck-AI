import io, os, re, json, math, sqlite3, datetime as dt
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

st.set_page_config(page_title="DermaCheck AI", page_icon="🩺", layout="wide")

st.markdown("""<style>
.block-container{padding-top:1rem;}
.hero{background:linear-gradient(135deg,#0F766E,#0e7490 60%,#1d4ed8);color:white;
      padding:1.1rem 1.5rem;border-radius:16px;margin-bottom:.6rem}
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


def init_db():
    q("""CREATE TABLE IF NOT EXISTS patients(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INTEGER, sex TEXT,
        phone TEXT, email TEXT, consent_at TEXT, created_at TEXT)""", commit=True)
    q("""CREATE TABLE IF NOT EXISTS screenings(
        id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, created_at TEXT,
        triage TEXT, p_cancer REAL, mal REAL, top_class TEXT, eff_class TEXT,
        res_class TEXT, probs TEXT, abcde INTEGER, status TEXT, doctor_note TEXT,
        thumb BLOB)""", commit=True)


def now():
    return dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M")


def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return default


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


def save_screening(pid, r, img):
    top = eff_c = res_c = probs = mal = None
    if r["stage2"]:
        top = CLASSES[int(r["ens"].argmax())]
        eff_c = CLASSES[int(r["eff"].argmax())]
        res_c = CLASSES[int(r["res"].argmax())]
        probs = json.dumps([float(p) for p in r["ens"]])
        mal = r["mal"]
    return q("""INSERT INTO screenings(patient_id,created_at,triage,p_cancer,mal,top_class,
        eff_class,res_class,probs,abcde,status,doctor_note,thumb)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
             (pid, now(), r["triage"], r["p_cancer"], mal, top, eff_c, res_c, probs,
              r["abcde"], "Pending review", "", thumb_bytes(img)), commit=True)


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


def show_result(sid):
    s = q("SELECT * FROM screenings WHERE id=?", (sid,), one=True)
    if s is None:
        return
    p = q("SELECT * FROM patients WHERE id=?", (s["patient_id"],), one=True)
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
        pr = json.loads(s["probs"])
        title = t("finding") if gkey == s["top_class"] else t("main_concern")
        st.markdown(f"### {title}: {guide['name']}")
        st.caption(f"{pr[CLASSES.index(gkey)]:.0%}")
    else:
        st.markdown(f"### {guide['name']}")
    st.markdown(f"**{t('h_what')}**")
    st.write(guide["what"])
    st.markdown(f"**{t('h_steps')}**")
    for n, step in enumerate(guide["steps"], 1):
        st.write(f"{n}. {step}")
    st.info(t("not_dx"))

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
        st.plotly_chart(fig)
        st.caption(f"EfficientNet: {FULL[s['eff_class']]}  |  ResNet18: {FULL[s['res_class']]}")

    b1, b2 = st.columns(2)
    try:
        b1.download_button(t("pdf_btn"), make_pdf(p, s),
                           file_name=f"DermaCheck_DC-{s['id']:05d}.pdf",
                           mime="application/pdf", key=f"pdf{sid}")
    except Exception as e:
        b1.error(f"PDF could not be created: {e}")
    if b2.button(t("listen"), key=f"voice{sid}"):
        name = guide["name"] if lang == "en" else re.sub(r"\s*\([A-Za-z \-]+\)\s*$", "", guide["name"])
        text = " ".join([t("lbl_" + key) + ".", t("msg_" + key), name + ".", guide["what"]]
                        + guide["steps"] + [t("not_dx")])
        audio = speak(text, lang)
        if audio:
            st.audio(audio, format="audio/mp3")
        else:
            st.warning("Voice output is unavailable right now.")

# ---------------- pages ----------------
def page_home():
    total = q("SELECT COUNT(*) c FROM screenings", one=True)["c"]
    pend = q("SELECT COUNT(*) c FROM screenings WHERE status='Pending review'", one=True)["c"]
    urg = q("SELECT COUNT(*) c FROM screenings WHERE triage='URGENT'", one=True)["c"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Screenings", total)
    m2.metric("Waiting for doctor", pend)
    m3.metric("Urgent cases", urg)
    st.markdown("### How it works")
    cols = st.columns(4)
    steps = [("1. Register", "Add patient details and give consent."),
             ("2. Upload", "A close-up photo of one skin lesion passes an automatic image check."),
             ("3. AI screening", "A binary model screens first. Two 7-class models then look at flagged images."),
             ("4. Doctor review", "A doctor confirms the result before it is treated as final.")]
    for c, (h, b) in zip(cols, steps):
        c.markdown(f"<div class='card'><b>{h}</b><br>{b}</div>", unsafe_allow_html=True)
    st.markdown("### Features")
    st.write("Image-quality check, ABCDE questionnaire, priority levels, PDF report, "
             "English and Tamil with voice, doctor review, dashboard, assistant, "
             "and a hospital finder.")
    st.info(t("disclaimer"))


def register_form():
    st.subheader("Patient registration")
    with st.form("reg"):
        name = st.text_input("Full name")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", 1, 120, 30)
        sex = c2.selectbox("Sex", ["Female", "Male", "Other"])
        phone = st.text_input("Phone number")
        email = st.text_input("Email (optional)")
        consent = st.checkbox("I consent to my image and details being processed for screening "
                              "and reviewed by a doctor. I understand this is not a diagnosis.")
        ok = st.form_submit_button("Register / continue")
    if ok:
        if not name.strip() or not phone.strip():
            st.error("Name and phone number are required.")
        elif not consent:
            st.error("Consent is required to continue.")
        else:
            row = q("SELECT id FROM patients WHERE lower(name)=? AND phone=?",
                    (name.strip().lower(), phone.strip()), one=True)
            if row:
                st.session_state["pid"] = row["id"]
            else:
                st.session_state["pid"] = q(
                    "INSERT INTO patients(name,age,sex,phone,email,consent_at,created_at) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (name.strip(), int(age), sex, phone.strip(), email.strip(), now(), now()),
                    commit=True)
            st.rerun()


def abcde_form():
    items = ["Asymmetry: one half looks different from the other",
             "Border: the edges are irregular, ragged or blurred",
             "Colour: more than one colour (brown, black, red, white, blue)",
             "Diameter: bigger than about 6 mm (a pencil eraser)",
             "Evolving: it changed in size, shape or colour, or itches or bleeds"]
    with st.expander("ABCDE questionnaire (improves the priority level)"):
        return sum(st.checkbox(txt, key=f"abcde{n}") for n, txt in enumerate(items))


def page_screen():
    p = current_patient()
    if p is None:
        register_form()
        return
    a, b = st.columns([4, 1])
    a.info(f"👤 {p['name']}  |  Age {p['age']}  |  {p['sex']}")
    if b.button("Switch patient"):
        st.session_state["pid"] = None
        st.session_state.pop("scr_id", None)
        st.rerun()

    with st.expander("Screening settings"):
        bin_thr = st.slider("Binary threshold (P(cancer))", 0.05, 0.9, BIN_THRESHOLD, 0.05)
        force2 = st.checkbox("Always run the 7-class models (safer)", value=False)

    tab_up, tab_cam = st.tabs(["Upload image", "Use camera"])
    with tab_up:
        f1 = st.file_uploader("Skin image", type=["jpg", "jpeg", "png"])
    with tab_cam:
        f2 = st.camera_input("Take a photo")
    file = f1 or f2
    if not file:
        st.write("Upload or capture a close-up photo of one skin lesion to begin.")
        return

    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    key = f"{file.name}-{file.size}"
    if st.session_state.get("key") != key:
        st.session_state["key"] = key
        st.session_state.pop("scr_id", None)

    c1, c2 = st.columns([1, 2])
    c1.image(img, caption="Your image", use_container_width=True)
    with c2:
        problems, warnings = check_image(img)
        for msg in warnings:
            st.warning(msg)
        for msg in problems:
            st.error(msg)
        confirmed = st.checkbox("This is a close-up photo of one skin lesion")
        flags = abcde_form()
        if st.button("Analyse", type="primary", disabled=bool(problems) or not confirmed):
            with st.spinner("Analysing... the first run loads the models and takes longer"):
                r = analyse(img, bin_thr, force2)
                r["triage"] = triage_key(r, flags)
                r["abcde"] = flags
                st.session_state["scr_id"] = save_screening(p["id"], r, img)
    if st.session_state.get("scr_id"):
        st.divider()
        show_result(st.session_state["scr_id"])


def page_history():
    p = current_patient()
    if p is None:
        st.info("Register or select a patient on the Screening page first.")
        return
    rows = q("SELECT id,created_at,triage,status FROM screenings WHERE patient_id=? "
             "ORDER BY id DESC", (p["id"],))
    st.subheader(f"Screening history for {p['name']}")
    if not rows:
        st.write("No screenings yet.")
    for r in rows:
        with st.expander(f"DC-{r['id']:05d}  |  {r['created_at']}  |  {r['triage']}  |  {r['status']}"):
            show_result(r["id"])


def page_dashboard():
    st.subheader("Dashboard (all screenings, no personal details)")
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
    left.plotly_chart(pie)
    tc = df["top_class"].dropna().map(FULL).value_counts().reset_index()
    tc.columns = ["Class", "Count"]
    if not tc.empty:
        right.plotly_chart(px.bar(tc, x="Class", y="Count", title="Most likely class"))
    df["day"] = df["created_at"].str[:10]
    per_day = df.groupby("day").size().reset_index(name="Screenings")
    st.plotly_chart(px.line(per_day, x="day", y="Screenings", markers=True,
                            title="Screenings per day"))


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
def page_doctor():
    st.subheader("Doctor review")
    code = secret("DOCTOR_PASSCODE")
    if not code:
        st.info("Doctor access is disabled. The app owner must add DOCTOR_PASSCODE in the app Secrets.")
        return
    if not st.session_state.get("doc_ok"):
        entered = st.text_input("Doctor passcode", type="password")
        if st.button("Enter") and entered == str(code):
            st.session_state["doc_ok"] = True
            st.rerun()
        elif entered:
            st.caption("Press Enter to the passcode check.")
        return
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
    with c2:
        st.write(f"AI priority: **{s['triage']}**  |  Binary cancer probability: **{s['p_cancer']:.0%}**")
        if s["mal"] is not None:
            st.write(f"Malignant score {s['mal']:.0%}. Top class **{FULL[s['top_class']]}** "
                     f"(EfficientNet: {FULL[s['eff_class']]}, ResNet18: {FULL[s['res_class']]})")
        st.write(f"ABCDE signs reported: {s['abcde']} of 5. Phone: {p['phone']}")
        final = st.selectbox("Final priority", list(COLORS),
                             index=list(COLORS).index(s["triage"]))
        note = st.text_area("Doctor's note", value=s["doctor_note"] or "")
        if st.button("Approve and release", type="primary"):
            q("UPDATE screenings SET triage=?, doctor_note=?, status='Approved' WHERE id=?",
              (final, note, sid), commit=True)
            st.success("Approved. The patient will see the reviewed result.")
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

h1, h2 = st.columns([4, 1])
with h2:
    code = st.selectbox("Language", list(LANGS), format_func=lambda c: LANGS[c][2],
                        key="lang_code")
st.session_state["lang"] = code
with h1:
    st.markdown(f"<div class='hero'><h1>🩺 DermaCheck AI</h1><p>{t('sub')}</p></div>",
                unsafe_allow_html=True)

PAGES = ["home", "screen", "history", "dashboard", "assistant", "hospitals", "doctor", "eval"]
labels = [t("nav_" + pg) for pg in PAGES]
sel = option_menu(None, labels,
                  icons=["house", "camera", "clock-history", "bar-chart", "chat-dots",
                         "hospital", "person-badge", "clipboard-data"],
                  orientation="horizontal", default_index=st.session_state.get("nav_idx", 0))
st.session_state["nav_idx"] = labels.index(sel)
page = PAGES[labels.index(sel)]

{"home": page_home, "screen": page_screen, "history": page_history,
 "dashboard": page_dashboard, "assistant": page_assistant, "hospitals": page_hospitals,
 "doctor": page_doctor, "eval": page_eval}[page]()

st.divider()
st.caption(t("disclaimer"))
