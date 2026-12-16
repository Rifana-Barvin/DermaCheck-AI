diff --git a/.gitignore b/.gitignore
index e45c250..a76b96c 100644
--- a/.gitignore
+++ b/.gitignore
@@ -7,3 +7,7 @@ __pycache__/
 *.safetensors
 .env
 .streamlit/secrets.toml
+
+# patient data must never be committed
+dermacheck.db
+*.db
diff --git a/README.md b/README.md
index fe2724e..e4435f8 100644
--- a/README.md
+++ b/README.md
@@ -1 +1,40 @@
-# DermaCheck-AI
\ No newline at end of file
+# DermaCheck AI
+
+AI-assisted skin-lesion screening support (Streamlit), supervised by doctors.
+This is a screening aid, not a diagnosis.
+
+## Patient accounts
+- **Register** with name, 10-digit phone number, password (8+ characters), a photograph and
+  personal / skin-health details. Consent is required.
+- **Log in** with phone number + password. Passwords are stored only as salted PBKDF2-SHA256
+  hashes (600,000 iterations). Five wrong attempts lock the account for 10 minutes.
+- Every patient page (Dashboard, Screening, History) needs a login. A patient can only read
+  their own screenings, skin areas and profile; every database query is filtered by the
+  logged-in patient's id.
+
+## Dashboard
+Overview, New screening, History, My profile (edit details, replace photo, change password)
+and a Log out button.
+
+## Skin-area tracking
+Each lesion photo belongs to a named **skin area** (for example "Mole on left forearm").
+A new screening of the same area is compared with the previous one: both photos side by side,
+change in AI scores, priority level, ABCDE signs and optional size, plus a trend chart.
+The app flags a *possible change* when scores, priority, ABCDE count or size rise.
+
+## Photos
+- **Profile photograph**: centre-cropped to 400x400 and stored with the patient record.
+- **Skin-lesion photographs**: checked for quality (and rejected if they are portraits),
+  then stored as a thumbnail with each screening.
+
+## Run
+```
+pip install -r requirements.txt
+streamlit run app.py
+```
+Optional secrets (`.streamlit/secrets.toml`): `DOCTOR_PASSCODE`, `GEMINI_API_KEY`.
+
+## Notes
+- Data is kept in `dermacheck.db` (SQLite, git-ignored). On hosts with temporary disks
+  (e.g. Streamlit Community Cloud) it is wiped on restart; use persistent storage for real use.
+- A login lasts for the browser session; refreshing the page logs the patient out.
diff --git a/app.py b/app.py
index feeb148..e9c03b9 100644
--- a/app.py
+++ b/app.py
@@ -1,4 +1,4 @@
-import io, os, re, json, math, sqlite3, datetime as dt
+import io, os, re, json, math, sqlite3, hashlib, hmac, html as _html, secrets as pysecrets, datetime as dt
 import numpy as np
 import pandas as pd
 import cv2
@@ -103,6 +103,12 @@ def q(sql, params=(), one=False, commit=False):
         con.close()
 
 
+def add_col(table, col, decl):
+    cols = [r["name"] for r in q(f"PRAGMA table_info({table})")]
+    if col not in cols:
+        q(f"ALTER TABLE {table} ADD COLUMN {col} {decl}", commit=True)
+
+
 def init_db():
     q("""CREATE TABLE IF NOT EXISTS patients(
         id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INTEGER, sex TEXT,
@@ -112,6 +118,24 @@ def init_db():
         triage TEXT, p_cancer REAL, mal REAL, top_class TEXT, eff_class TEXT,
         res_class TEXT, probs TEXT, abcde INTEGER, status TEXT, doctor_note TEXT,
         thumb BLOB)""", commit=True)
+    q("""CREATE TABLE IF NOT EXISTS skin_areas(
+        id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL,
+        label TEXT, body_site TEXT, created_at TEXT)""", commit=True)
+    # columns added after the first version (safe to run on an existing database)
+    for col, decl in [("pw_hash", "TEXT"), ("photo", "BLOB"), ("town", "TEXT"),
+                      ("skin_type", "TEXT"), ("family_history", "TEXT"),
+                      ("prev_skin_cancer", "TEXT"), ("sun_exposure", "TEXT"),
+                      ("allergies", "TEXT"), ("emergency_name", "TEXT"),
+                      ("emergency_phone", "TEXT"), ("failed_logins", "INTEGER DEFAULT 0"),
+                      ("locked_until", "TEXT")]:
+        add_col("patients", col, decl)
+    add_col("screenings", "area_id", "INTEGER")
+    add_col("screenings", "size_mm", "REAL")
+    q("CREATE INDEX IF NOT EXISTS idx_scr_patient ON screenings(patient_id, area_id)", commit=True)
+    try:   # one account per phone number
+        q("CREATE UNIQUE INDEX IF NOT EXISTS idx_patient_phone ON patients(phone)", commit=True)
+    except sqlite3.IntegrityError:
+        pass   # old database with duplicate phone numbers; registration still checks in code
 
 
 def now():
@@ -125,6 +149,87 @@ def secret(name, default=None):
         return default
 
 
+# ---------------- passwords and accounts ----------------
+PBKDF2_ITERS = 600_000
+MAX_FAILS, LOCK_MINUTES = 5, 10
+DUMMY_HASH = f"pbkdf2_sha256${PBKDF2_ITERS}${'00' * 16}${'00' * 32}"   # for equal timing on unknown phones
+DT_FMT = "%Y-%m-%d %H:%M:%S"
+
+
+def hash_password(pw):
+    salt = pysecrets.token_bytes(16)
+    h = hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), salt, PBKDF2_ITERS)
+    return f"pbkdf2_sha256${PBKDF2_ITERS}${salt.hex()}${h.hex()}"
+
+
+def verify_password(pw, stored):
+    try:
+        _, iters, salt, h = stored.split("$")
+        calc = hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), bytes.fromhex(salt), int(iters))
+        return hmac.compare_digest(calc.hex(), h)
+    except Exception:
+        return False
+
+
+def norm_phone(raw):
+    d = re.sub(r"\D", "", raw or "")
+    if len(d) > 10 and d.startswith("91"):
+        d = d[-10:]
+    if len(d) == 11 and d.startswith("0"):
+        d = d[1:]
+    return d
+
+
+def valid_phone(d):
+    return len(d) == 10 and d[0] in "6789"
+
+
+def process_profile_photo(file):
+    """Centre-crop to a 400x400 JPEG. Re-encoding also strips EXIF/GPS data."""
+    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
+    img = ImageOps.fit(img, (400, 400), Image.LANCZOS)
+    b = io.BytesIO()
+    img.save(b, "JPEG", quality=88)
+    return b.getvalue()
+
+
+SKIN_TYPES = ["Always burns, never tans (very fair)", "Burns easily, tans slightly (fair)",
+              "Burns sometimes, tans gradually (medium)", "Rarely burns, tans easily (olive / light brown)",
+              "Very rarely burns (brown)", "Never burns (dark brown / black)", "Not sure"]
+YNN = ["No", "Yes", "Not sure"]
+SUN = ["Mostly indoors", "Some time outdoors", "Mostly outdoors (farming, construction, etc.)"]
+SITES = ["Face", "Scalp", "Neck", "Chest", "Abdomen", "Back", "Upper arm", "Forearm", "Hand",
+         "Thigh", "Lower leg", "Foot", "Other"]
+
+
+def pick(options, value):
+    return options.index(value) if value in options else 0
+
+
+def try_login(phone, pw):
+    """Returns an error message, or None after a successful login."""
+    generic = "Incorrect phone number or password."
+    ph = norm_phone(phone)
+    row = q("SELECT * FROM patients WHERE phone=?", (ph,), one=True) if ph else None
+    if row is None:
+        verify_password(pw, DUMMY_HASH)
+        return generic
+    stamp = dt.datetime.now(IST).strftime(DT_FMT)
+    if row["locked_until"] and row["locked_until"] > stamp:
+        return f"Too many failed attempts. Try again in about {LOCK_MINUTES} minutes."
+    if row["pw_hash"] and verify_password(pw, row["pw_hash"]):
+        q("UPDATE patients SET failed_logins=0, locked_until=NULL WHERE id=?", (row["id"],), commit=True)
+        st.session_state["pid"] = row["id"]
+        return None
+    fails = (row["failed_logins"] or 0) + 1
+    locked = None
+    if fails >= MAX_FAILS:
+        locked = (dt.datetime.now(IST) + dt.timedelta(minutes=LOCK_MINUTES)).strftime(DT_FMT)
+        fails = 0
+    q("UPDATE patients SET failed_logins=?, locked_until=? WHERE id=?", (fails, locked, row["id"]), commit=True)
+    return generic
+
+
 # ---------------- models ----------------
 @st.cache_resource(show_spinner="Loading binary model...")
 def load_binary():
@@ -275,7 +380,7 @@ def thumb_bytes(img):
     return b.getvalue()
 
 
-def save_screening(pid, r, img):
+def save_screening(pid, r, img, area_id=None, size_mm=None):
     top = eff_c = res_c = probs = mal = None
     if r["stage2"]:
         top = CLASSES[int(r["ens"].argmax())]
@@ -284,10 +389,10 @@ def save_screening(pid, r, img):
         probs = json.dumps([float(p) for p in r["ens"]])
         mal = r["mal"]
     return q("""INSERT INTO screenings(patient_id,created_at,triage,p_cancer,mal,top_class,
-        eff_class,res_class,probs,abcde,status,doctor_note,thumb)
-        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
+        eff_class,res_class,probs,abcde,status,doctor_note,thumb,area_id,size_mm)
+        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
              (pid, now(), r["triage"], r["p_cancer"], mal, top, eff_c, res_c, probs,
-              r["abcde"], "Pending review", "", thumb_bytes(img)), commit=True)
+              r["abcde"], "Pending review", "", thumb_bytes(img), area_id, size_mm), commit=True)
 
 
 def safe(s):
@@ -357,6 +462,122 @@ def current_patient():
     return q("SELECT * FROM patients WHERE id=?", (pid,), one=True) if pid else None
 
 
+def logout():
+    keep = {"lang", "lang_code"}
+    for k in list(st.session_state.keys()):
+        if k not in keep:
+            del st.session_state[k]
+    st.rerun()
+
+
+def register_form():
+    st.subheader("New patient registration")
+    with st.form("reg_form"):
+        st.markdown("**Account**")
+        name = st.text_input("Full name")
+        c1, c2 = st.columns(2)
+        phone = c1.text_input("Phone number (10 digits, used to log in)")
+        email = c2.text_input("Email (optional)")
+        c1, c2 = st.columns(2)
+        pw = c1.text_input("Password (at least 8 characters)", type="password")
+        pw2 = c2.text_input("Confirm password", type="password")
+
+        st.markdown("**Your photograph** (a clear photo of your face, used to identify your record)")
+        up = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"], key="reg_photo")
+        cam = st.camera_input("...or take one now", key="reg_cam")
+
+        st.markdown("**Personal details**")
+        c1, c2, c3 = st.columns(3)
+        age = c1.number_input("Age", 1, 120, 30)
+        sex = c2.selectbox("Sex", ["Female", "Male", "Other"])
+        town = c3.text_input("Town / village")
+        skin_type = st.selectbox("Skin type (how your skin reacts to sun)", SKIN_TYPES)
+        c1, c2, c3 = st.columns(3)
+        family = c1.selectbox("Family history of skin cancer", YNN)
+        prev = c2.selectbox("Had skin cancer before", YNN)
+        sun = c3.selectbox("Sun exposure", SUN)
+        allergies = st.text_input("Allergies or current skin medicines (optional)")
+        c1, c2 = st.columns(2)
+        em_name = c1.text_input("Emergency contact name (optional)")
+        em_phone = c2.text_input("Emergency contact phone (optional)")
+
+        consent = st.checkbox("I consent to my photographs and details being stored and processed for "
+                              "screening and reviewed by a doctor. I understand this is not a diagnosis.")
+        ok = st.form_submit_button("Create account", type="primary")
+    if not ok:
+        return
+    errors = []
+    ph = norm_phone(phone)
+    if not name.strip():
+        errors.append("Full name is required.")
+    if not valid_phone(ph):
+        errors.append("Enter a valid 10-digit mobile number.")
+    if len(pw) < 8:
+        errors.append("Password must be at least 8 characters.")
+    elif pw != pw2:
+        errors.append("The two passwords do not match.")
+    photo_file = up or cam
+    if photo_file is None:
+        errors.append("A photograph is required.")
+    if not consent:
+        errors.append("Consent is required to continue.")
+    if valid_phone(ph) and q("SELECT id FROM patients WHERE phone=?", (ph,), one=True):
+        errors.append("An account with this phone number already exists. Please log in.")
+    photo = None
+    if photo_file is not None:
+        try:
+            photo = process_profile_photo(photo_file)
+        except Exception:
+            errors.append("The photograph could not be read. Try a different image.")
+    if errors:
+        for e in errors:
+            st.error(e)
+        return
+    try:
+        pid = q("""INSERT INTO patients(name,age,sex,phone,email,consent_at,created_at,pw_hash,photo,
+                   town,skin_type,family_history,prev_skin_cancer,sun_exposure,allergies,
+                   emergency_name,emergency_phone) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
+                (name.strip(), int(age), sex, ph, email.strip(), now(), now(), hash_password(pw), photo,
+                 town.strip(), skin_type, family, prev, sun, allergies.strip(),
+                 em_name.strip(), norm_phone(em_phone)), commit=True)
+    except sqlite3.IntegrityError:
+        st.error("An account with this phone number already exists. Please log in.")
+        return
+    st.session_state["pid"] = pid
+    st.rerun()
+
+
+def login_form():
+    st.subheader("Patient login")
+    with st.form("login_form"):
+        phone = st.text_input("Phone number")
+        pw = st.text_input("Password", type="password")
+        ok = st.form_submit_button("Log in", type="primary")
+    if ok:
+        err = try_login(phone, pw)
+        if err:
+            st.error(err)
+        else:
+            st.rerun()
+
+
+def auth_tabs():
+    tl, tr = st.tabs(["Log in", "Register"])
+    with tl:
+        login_form()
+    with tr:
+        register_form()
+
+
+def require_login():
+    """Every patient page starts with this. Returns the logged-in patient or None."""
+    p = current_patient()
+    if p is None:
+        st.warning("Please log in or register to see this page.")
+        auth_tabs()
+    return p
+
+
 # ---------------- result display ----------------
 def concern_class(s):
     """Which guidance to show: a class code, or 'routine' / 'inconclusive'."""
@@ -372,11 +593,15 @@ def concern_class(s):
     return top
 
 
-def show_result(sid):
-    s = q("SELECT * FROM screenings WHERE id=?", (sid,), one=True)
+def show_result(sid, ctx=""):
+    me = st.session_state.get("pid")
+    if not me:
+        return
+    # a patient can only ever open their own screenings
+    s = q("SELECT * FROM screenings WHERE id=? AND patient_id=?", (sid, me), one=True)
     if s is None:
         return
-    p = q("SELECT * FROM patients WHERE id=?", (s["patient_id"],), one=True)
+    p = q("SELECT * FROM patients WHERE id=?", (me,), one=True)
     lang = st.session_state.get("lang", "en")
     key = s["triage"]
     st.markdown(f"<div class='badge' style='background:{COLORS[key]}'>{t('lbl_' + key)}</div>",
@@ -414,17 +639,17 @@ def show_result(sid):
         fig = px.bar(dfp, x="Probability", y="Class", orientation="h", range_x=[0, 1],
                      text=dfp["Probability"].map(lambda v: f"{v:.0%}"))
         fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
-        st.plotly_chart(fig)
+        st.plotly_chart(fig, key=f"bar{ctx}{sid}")
         st.caption(f"EfficientNet: {FULL[s['eff_class']]}  |  ResNet18: {FULL[s['res_class']]}")
 
     b1, b2 = st.columns(2)
     try:
         b1.download_button(t("pdf_btn"), make_pdf(p, s),
                            file_name=f"DermaCheck_DC-{s['id']:05d}.pdf",
-                           mime="application/pdf", key=f"pdf{sid}")
+                           mime="application/pdf", key=f"pdf{ctx}{sid}")
     except Exception as e:
         b1.error(f"PDF could not be created: {e}")
-    if b2.button(t("listen"), key=f"voice{sid}"):
+    if b2.button(t("listen"), key=f"voice{ctx}{sid}"):
         name = guide["name"] if lang == "en" else re.sub(r"\s*\([A-Za-z \-]+\)\s*$", "", guide["name"])
         text = " ".join([t("lbl_" + key) + ".", t("msg_" + key), name + ".", guide["what"]]
                         + guide["steps"] + [t("not_dx")])
@@ -433,62 +658,117 @@ def show_result(sid):
             st.audio(audio, format="audio/mp3")
         else:
             st.warning("Voice output is unavailable right now.")
+    show_comparison(s, ctx)
+
+RANK = {"ROUTINE": 0, "INCONCLUSIVE": 1, "SOON": 2, "URGENT": 3}
+
+
+def parse_dt(x):
+    return dt.datetime.strptime(x, "%Y-%m-%d %H:%M")
+
+
+def area_timeline(area_id, pid, key):
+    rows = q("SELECT created_at,p_cancer,mal FROM screenings WHERE area_id=? AND patient_id=? "
+             "ORDER BY id", (area_id, pid))
+    if len(rows) < 2:
+        return
+    df = pd.DataFrame([dict(r) for r in rows]).rename(
+        columns={"created_at": "Date", "p_cancer": "Cancer probability (stage 1)",
+                 "mal": "Malignant-group score (stage 2)"})
+    long = df.melt("Date", var_name="Score", value_name="Value").dropna()
+    fig = px.line(long, x="Date", y="Value", color="Score", markers=True, range_y=[0, 1])
+    fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), yaxis_tickformat=".0%",
+                      legend=dict(orientation="h", y=-0.3))
+    st.plotly_chart(fig, key=key)
+
+
+def show_comparison(s, ctx=""):
+    """Compare a screening with the previous screening of the same skin area."""
+    if not s["area_id"]:
+        return
+    area = q("SELECT * FROM skin_areas WHERE id=? AND patient_id=?",
+             (s["area_id"], s["patient_id"]), one=True)
+    if area is None:
+        return
+    st.divider()
+    st.markdown(f"### Change tracking: {area['label']} ({area['body_site']})")
+    prev = q("SELECT * FROM screenings WHERE area_id=? AND patient_id=? AND id<? "
+             "ORDER BY id DESC LIMIT 1", (s["area_id"], s["patient_id"], s["id"]), one=True)
+    if prev is None:
+        st.info("This is the first screening saved for this area. Screen the same area again in "
+                "a few weeks and DermaCheck will compare the two photos and scores.")
+        return
+
+    days = (parse_dt(s["created_at"]) - parse_dt(prev["created_at"])).days
+    a, b = st.columns(2)
+    a.image(prev["thumb"], caption=f"Previous: {prev['created_at']}  ({prev['triage']})")
+    b.image(s["thumb"], caption=f"This screening: {s['created_at']}  ({s['triage']})")
+
+    dp = s["p_cancer"] - prev["p_cancer"]
+    dm = (s["mal"] - prev["mal"]) if (s["mal"] is not None and prev["mal"] is not None) else None
+    m1, m2, m3, m4 = st.columns(4)
+    m1.metric("Time between photos", f"{days} day{'s' if days != 1 else ''}")
+    m2.metric("Cancer probability", f"{s['p_cancer']:.0%}", f"{dp * 100:+.0f} points", delta_color="inverse")
+    if dm is not None:
+        m3.metric("Malignant-group score", f"{s['mal']:.0%}", f"{dm * 100:+.0f} points", delta_color="inverse")
+    else:
+        m3.metric("Malignant-group score", "n/a", help="Stage 2 did not run on one of the two screenings.")
+    psz, nsz = prev["size_mm"] or 0, s["size_mm"] or 0
+    if psz > 0 and nsz > 0:
+        m4.metric("Size you entered", f"{nsz:g} mm", f"{nsz - psz:+g} mm", delta_color="inverse")
+    else:
+        m4.metric("Size you entered", f"{nsz:g} mm" if nsz else "not entered")
+
+    signals = []
+    if RANK[s["triage"]] > RANK[prev["triage"]]:
+        signals.append(f"The priority level went up, from {prev['triage']} to {s['triage']}.")
+    if dp >= 0.15:
+        signals.append(f"The stage 1 cancer probability rose by {dp * 100:.0f} points.")
+    if dm is not None and dm >= 0.10:
+        signals.append(f"The malignant-group score rose by {dm * 100:.0f} points.")
+    if (s["abcde"] or 0) > (prev["abcde"] or 0):
+        signals.append(f"You reported more ABCDE warning signs ({prev['abcde']} before, {s['abcde']} now).")
+    if psz > 0 and nsz > 0 and (nsz - psz >= 1 or nsz >= psz * 1.2):
+        signals.append(f"The size you entered grew from {psz:g} mm to {nsz:g} mm.")
+    if signals:
+        st.warning("**Possible change since the last screening.** Please show this area to a dermatologist.")
+        for x in signals:
+            st.write("- " + x)
+    else:
+        st.success("No marked change in the AI scores since the previous screening.")
+    st.caption("Scores can shift with lighting, distance and focus, so compare the two photos yourself too. "
+               "This is not a diagnosis. Any spot that grows, changes colour, bleeds or itches needs a "
+               "dermatologist, whatever the scores say.")
+    area_timeline(s["area_id"], s["patient_id"], key=f"tl{ctx}{s['id']}")
+
 
 # ---------------- pages ----------------
 def page_home():
-    total = q("SELECT COUNT(*) c FROM screenings", one=True)["c"]
-    pend = q("SELECT COUNT(*) c FROM screenings WHERE status='Pending review'", one=True)["c"]
-    urg = q("SELECT COUNT(*) c FROM screenings WHERE triage='URGENT'", one=True)["c"]
-    m1, m2, m3 = st.columns(3)
-    m1.metric("Screenings", total)
-    m2.metric("Waiting for doctor", pend)
-    m3.metric("Urgent cases", urg)
-    st.markdown("### How it works")
-    cols = st.columns(4)
-    steps = [("1. Register", "Add patient details and give consent."),
-             ("2. Upload", "A close-up photo of one skin lesion passes an automatic image check."),
-             ("3. AI screening", "A binary model screens first. Two 7-class models then look at flagged images."),
-             ("4. Doctor review", "A doctor confirms the result before it is treated as final.")]
-    for c, (h, b) in zip(cols, steps):
-        c.markdown(f"<div class='card'><b>{h}</b><br>{b}</div>", unsafe_allow_html=True)
+    p = current_patient()
+    if p is None:
+        left, right = st.columns([3, 2])
+        with right:
+            auth_tabs()
+        with left:
+            st.markdown("### How it works")
+            steps = [("1. Register", "Create an account with your phone number, a password and your photo."),
+                     ("2. Screen a skin area", "Upload a close-up of one lesion. It passes an automatic image check."),
+                     ("3. AI screening", "A binary model screens first. Two 7-class models look at flagged images."),
+                     ("4. Track changes", "Each skin area keeps its own history, so new photos are compared with the last one."),
+                     ("5. Doctor review", "A doctor confirms the result before it is treated as final.")]
+            for h, b_ in steps:
+                st.markdown(f"<div class='card' style='margin-bottom:.5rem'><b>{h}</b><br>{b_}</div>",
+                            unsafe_allow_html=True)
+        st.info(t("disclaimer"))
+        return
+    st.success(f"Welcome back, {p['name']}. Open the Dashboard to screen a skin area, see your history or edit your profile.")
     st.markdown("### Features")
-    st.write("Image-quality check, ABCDE questionnaire, priority levels, PDF report, "
-             "English and Tamil with voice, doctor review, dashboard, assistant, "
-             "and a hospital finder.")
+    st.write("Individual patient accounts, image-quality check, ABCDE questionnaire, priority levels, "
+             "skin-area tracking with change comparison, PDF report, five languages with voice, "
+             "doctor review, assistant, and a hospital finder.")
     st.info(t("disclaimer"))
 
 
-def register_form():
-    st.subheader("Patient registration")
-    with st.form("reg"):
-        name = st.text_input("Full name")
-        c1, c2 = st.columns(2)
-        age = c1.number_input("Age", 1, 120, 30)
-        sex = c2.selectbox("Sex", ["Female", "Male", "Other"])
-        phone = st.text_input("Phone number")
-        email = st.text_input("Email (optional)")
-        consent = st.checkbox("I consent to my image and details being processed for screening "
-                              "and reviewed by a doctor. I understand this is not a diagnosis.")
-        ok = st.form_submit_button("Register / continue")
-    if ok:
-        if not name.strip() or not phone.strip():
-            st.error("Name and phone number are required.")
-        elif not consent:
-            st.error("Consent is required to continue.")
-        else:
-            row = q("SELECT id FROM patients WHERE lower(name)=? AND phone=?",
-                    (name.strip().lower(), phone.strip()), one=True)
-            if row:
-                st.session_state["pid"] = row["id"]
-            else:
-                st.session_state["pid"] = q(
-                    "INSERT INTO patients(name,age,sex,phone,email,consent_at,created_at) "
-                    "VALUES(?,?,?,?,?,?,?)",
-                    (name.strip(), int(age), sex, phone.strip(), email.strip(), now(), now()),
-                    commit=True)
-            st.rerun()
-
-
 def abcde_form():
     items = ["Asymmetry: one half looks different from the other",
              "Border: the edges are irregular, ragged or blurred",
@@ -499,27 +779,46 @@ def abcde_form():
         return sum(st.checkbox(txt, key=f"abcde{n}") for n, txt in enumerate(items))
 
 
-def page_screen():
-    p = current_patient()
+def page_screen(ctx="s"):
+    p = require_login()
     if p is None:
-        register_form()
         return
-    a, b = st.columns([4, 1])
-    a.info(f"👤 {p['name']}  |  Age {p['age']}  |  {p['sex']}")
-    if b.button("Switch patient"):
-        st.session_state["pid"] = None
-        st.session_state.pop("scr_id", None)
-        st.rerun()
+    st.info(f"👤 {p['name']}  |  Age {p['age']}  |  {p['sex']}")
+
+    # --- which skin area is this photo of?
+    areas = q("SELECT * FROM skin_areas WHERE patient_id=? ORDER BY id DESC", (p["id"],))
+    by_id = {a["id"]: a for a in areas}
+    area_id = st.selectbox(
+        "Skin area being screened", [0] + list(by_id), key=f"{ctx}_area",
+        format_func=lambda i: "➕ A new skin area" if i == 0 else f"{by_id[i]['label']} ({by_id[i]['body_site']})")
+    new_label = new_site = None
+    if area_id == 0:
+        c1, c2 = st.columns(2)
+        new_label = c1.text_input("Give this area a name", placeholder="e.g. Mole on left forearm",
+                                  max_chars=60, key=f"{ctx}_lbl")
+        new_site = c2.selectbox("Body site", SITES, key=f"{ctx}_site")
+    else:
+        last = q("SELECT created_at,triage,thumb FROM screenings WHERE area_id=? AND patient_id=? "
+                 "ORDER BY id DESC LIMIT 1", (area_id, p["id"]), one=True)
+        if last:
+            c1, c2 = st.columns([1, 4])
+            c1.image(last["thumb"], width=110)
+            c2.write(f"Last screened on **{last['created_at']}** with priority **{last['triage']}**. "
+                     "The new photo will be compared with this one. Try to use similar lighting and distance.")
+        else:
+            st.caption("No screening has been saved for this area yet.")
+    size_mm = st.number_input("Approximate width of the spot in mm (optional, 0 = not measured)",
+                              0.0, 100.0, 0.0, 0.5, key=f"{ctx}_size")
 
     with st.expander("Screening settings"):
-        bin_thr = st.slider("Binary threshold (P(cancer))", 0.05, 0.9, BIN_THRESHOLD, 0.05)
-        force2 = st.checkbox("Always run the 7-class models (safer)", value=False)
+        bin_thr = st.slider("Binary threshold (P(cancer))", 0.05, 0.9, BIN_THRESHOLD, 0.05, key=f"{ctx}_thr")
+        force2 = st.checkbox("Always run the 7-class models (safer)", value=False, key=f"{ctx}_f2")
 
-    tab_up, tab_cam = st.tabs(["Upload image", "Use camera"])
+    tab_up, tab_cam = st.tabs(["Upload lesion photo", "Use camera"])
     with tab_up:
-        f1 = st.file_uploader("Skin image", type=["jpg", "jpeg", "png"])
+        f1 = st.file_uploader("Skin lesion image", type=["jpg", "jpeg", "png"], key=f"{ctx}_up")
     with tab_cam:
-        f2 = st.camera_input("Take a photo")
+        f2 = st.camera_input("Take a photo of the lesion", key=f"{ctx}_cam")
     file = f1 or f2
     if not file:
         st.write("Upload or capture a close-up photo of one skin lesion to begin.")
@@ -532,43 +831,200 @@ def page_screen():
         st.session_state.pop("scr_id", None)
 
     c1, c2 = st.columns([1, 2])
-    c1.image(img, caption="Your image", use_container_width=True)
+    c1.image(img, caption="Your image", width="stretch")
     with c2:
         problems, warnings = check_image(img)
         for msg in warnings:
             st.warning(msg)
         for msg in problems:
             st.error(msg)
-        confirmed = st.checkbox("This is a close-up photo of one skin lesion")
+        confirmed = st.checkbox("This is a close-up photo of one skin lesion", key=f"{ctx}_conf")
         flags = abcde_form()
-        if st.button("Analyse", type="primary", disabled=bool(problems) or not confirmed):
+        need_name = area_id == 0 and not (new_label or "").strip()
+        if need_name:
+            st.caption("Name the new skin area above to enable Analyse.")
+        if st.button("Analyse", type="primary", key=f"{ctx}_go",
+                     disabled=bool(problems) or not confirmed or need_name):
             with st.spinner("Analysing... the first run loads the models and takes longer"):
                 r = analyse(img, bin_thr, force2)
                 r["triage"] = triage_key(r, flags)
                 r["abcde"] = flags
-                st.session_state["scr_id"] = save_screening(p["id"], r, img)
+                aid = area_id
+                if aid == 0:
+                    aid = q("INSERT INTO skin_areas(patient_id,label,body_site,created_at) VALUES(?,?,?,?)",
+                            (p["id"], new_label.strip(), new_site, now()), commit=True)
+                elif aid not in by_id:   # never save into someone else's area
+                    st.error("That skin area does not belong to your account.")
+                    return
+                st.session_state["scr_id"] = save_screening(
+                    p["id"], r, img, aid, float(size_mm) if size_mm else None)
     if st.session_state.get("scr_id"):
         st.divider()
-        show_result(st.session_state["scr_id"])
+        show_result(st.session_state["scr_id"], ctx)
 
 
-def page_history():
-    p = current_patient()
+def page_history(ctx="h"):
+    p = require_login()
     if p is None:
-        st.info("Register or select a patient on the Screening page first.")
         return
-    rows = q("SELECT id,created_at,triage,status FROM screenings WHERE patient_id=? "
-             "ORDER BY id DESC", (p["id"],))
     st.subheader(f"Screening history for {p['name']}")
-    if not rows:
-        st.write("No screenings yet.")
+    areas = q("SELECT * FROM skin_areas WHERE patient_id=? ORDER BY id DESC", (p["id"],))
+    by_id = {a["id"]: a for a in areas}
+    total = q("SELECT COUNT(*) c FROM screenings WHERE patient_id=?", (p["id"],), one=True)["c"]
+    if not total:
+        st.write("No screenings yet. Use the Screening tab to add your first one.")
+        return
+    unassigned = q("SELECT COUNT(*) c FROM screenings WHERE patient_id=? AND area_id IS NULL",
+                   (p["id"],), one=True)["c"]
+    options = ["all"] + list(by_id) + (["none"] if unassigned else [])
+
+    def fmt(o):
+        if o == "all":
+            return "All skin areas"
+        if o == "none":
+            return "Older screenings without a skin area"
+        return f"{by_id[o]['label']} ({by_id[o]['body_site']})"
+
+    choice = st.selectbox("Show", options, format_func=fmt, key=f"{ctx}_filter")
+    sql = "SELECT id,created_at,triage,status,area_id FROM screenings WHERE patient_id=?"
+    params = [p["id"]]
+    if choice == "none":
+        sql += " AND area_id IS NULL"
+    elif choice != "all":
+        sql += " AND area_id=?"
+        params.append(choice)
+        area_timeline(choice, p["id"], key=f"{ctx}_tl{choice}")
+    rows = q(sql + " ORDER BY id DESC", tuple(params))
     for r in rows:
-        with st.expander(f"DC-{r['id']:05d}  |  {r['created_at']}  |  {r['triage']}  |  {r['status']}"):
-            show_result(r["id"])
+        where = f"  |  {by_id[r['area_id']]['label']}" if r["area_id"] in by_id else ""
+        with st.expander(f"DC-{r['id']:05d}  |  {r['created_at']}  |  {r['triage']}  |  {r['status']}{where}"):
+            show_result(r["id"], ctx)
+
+
+def profile_tab(p):
+    c1, c2 = st.columns([1, 3])
+    if p["photo"]:
+        c1.image(p["photo"], width=160)
+    with c2:
+        st.write(f"**{p['name']}**  |  Phone {p['phone']}  |  {p['email'] or 'no email'}")
+        st.write(f"Age {p['age']}  |  {p['sex']}  |  {p['town'] or 'town not given'}")
+        st.write(f"Skin type: {p['skin_type'] or 'not given'}")
+        st.write(f"Family history of skin cancer: {p['family_history'] or 'not given'}  |  "
+                 f"Had skin cancer before: {p['prev_skin_cancer'] or 'not given'}  |  "
+                 f"Sun exposure: {p['sun_exposure'] or 'not given'}")
+        st.write(f"Allergies / medicines: {p['allergies'] or 'none given'}")
+        st.write(f"Emergency contact: {p['emergency_name'] or 'none given'} {p['emergency_phone'] or ''}")
+        st.caption(f"Registered on {p['created_at']}")
+
+    with st.expander("Edit my details"):
+        with st.form("edit_profile"):
+            email = st.text_input("Email", value=p["email"] or "")
+            c1, c2, c3 = st.columns(3)
+            age = c1.number_input("Age", 1, 120, int(p["age"] or 30))
+            sex = c2.selectbox("Sex", ["Female", "Male", "Other"], index=pick(["Female", "Male", "Other"], p["sex"]))
+            town = c3.text_input("Town / village", value=p["town"] or "")
+            skin_type = st.selectbox("Skin type", SKIN_TYPES, index=pick(SKIN_TYPES, p["skin_type"]))
+            c1, c2, c3 = st.columns(3)
+            family = c1.selectbox("Family history of skin cancer", YNN, index=pick(YNN, p["family_history"]))
+            prev = c2.selectbox("Had skin cancer before", YNN, index=pick(YNN, p["prev_skin_cancer"]))
+            sun = c3.selectbox("Sun exposure", SUN, index=pick(SUN, p["sun_exposure"]))
+            allergies = st.text_input("Allergies or current skin medicines", value=p["allergies"] or "")
+            c1, c2 = st.columns(2)
+            em_name = c1.text_input("Emergency contact name", value=p["emergency_name"] or "")
+            em_phone = c2.text_input("Emergency contact phone", value=p["emergency_phone"] or "")
+            new_photo = st.file_uploader("Replace my photograph (optional)", type=["jpg", "jpeg", "png"],
+                                         key="edit_photo")
+            saved = st.form_submit_button("Save changes", type="primary")
+        if saved:
+            photo = p["photo"]
+            if new_photo is not None:
+                try:
+                    photo = process_profile_photo(new_photo)
+                except Exception:
+                    st.error("The photograph could not be read.")
+                    return
+            q("""UPDATE patients SET email=?, age=?, sex=?, town=?, skin_type=?, family_history=?,
+                 prev_skin_cancer=?, sun_exposure=?, allergies=?, emergency_name=?, emergency_phone=?,
+                 photo=? WHERE id=?""",
+              (email.strip(), int(age), sex, town.strip(), skin_type, family, prev, sun,
+               allergies.strip(), em_name.strip(), norm_phone(em_phone), photo, p["id"]), commit=True)
+            st.success("Saved.")
+            st.rerun()
+
+    with st.expander("Change my password"):
+        with st.form("change_pw"):
+            old = st.text_input("Current password", type="password")
+            new = st.text_input("New password (at least 8 characters)", type="password")
+            new2 = st.text_input("Confirm new password", type="password")
+            go = st.form_submit_button("Change password")
+        if go:
+            if not (p["pw_hash"] and verify_password(old, p["pw_hash"])):
+                st.error("The current password is not correct.")
+            elif len(new) < 8:
+                st.error("The new password must be at least 8 characters.")
+            elif new != new2:
+                st.error("The two new passwords do not match.")
+            else:
+                q("UPDATE patients SET pw_hash=? WHERE id=?", (hash_password(new), p["id"]), commit=True)
+                st.success("Password changed.")
+
+
+def overview_tab(p):
+    rows = q("SELECT id,created_at,triage,status,area_id,doctor_note FROM screenings "
+             "WHERE patient_id=? ORDER BY id DESC", (p["id"],))
+    areas = q("SELECT * FROM skin_areas WHERE patient_id=? ORDER BY id DESC", (p["id"],))
+    m1, m2, m3, m4 = st.columns(4)
+    m1.metric("Screenings", len(rows))
+    m2.metric("Skin areas tracked", len(areas))
+    m3.metric("Waiting for doctor", sum(1 for r in rows if r["status"] == "Pending review"))
+    m4.metric("Last screening", rows[0]["created_at"][:10] if rows else "none yet")
+    if not rows:
+        st.info("You have not screened anything yet. Open the **New screening** tab to start.")
+        return
+    st.markdown("#### Your skin areas")
+    table = []
+    for a in areas:
+        sc = [r for r in rows if r["area_id"] == a["id"]]
+        if not sc:
+            continue
+        flag = ""
+        if len(sc) >= 2 and RANK[sc[0]["triage"]] > RANK[sc[1]["triage"]]:
+            flag = "Priority went up"
+        table.append({"Area": f"{a['label']} ({a['body_site']})", "Screenings": len(sc),
+                      "Last screened": sc[0]["created_at"], "Latest priority": sc[0]["triage"],
+                      "Change": flag or ("-" if len(sc) < 2 else "No priority change")})
+    if table:
+        st.dataframe(pd.DataFrame(table), hide_index=True)
+    notes = [r for r in rows if r["status"] == "Approved" and r["doctor_note"]]
+    if notes:
+        st.markdown("#### Latest doctor note")
+        st.write(f"{notes[0]['created_at']} (DC-{notes[0]['id']:05d}): {notes[0]['doctor_note']}")
 
 
 def page_dashboard():
-    st.subheader("Dashboard (all screenings, no personal details)")
+    p = require_login()
+    if p is None:
+        return
+    c1, c2, c3 = st.columns([1, 5, 1.4])
+    if p["photo"]:
+        c1.image(p["photo"], width=90)
+    c2.markdown(f"### Welcome, {p['name']}")
+    c2.caption("You can only see your own information on this page.")
+    if c3.button("Log out", key="logout_dash"):
+        logout()
+    t1, t2, t3, t4 = st.tabs(["Overview", "New screening", "History", "My profile"])
+    with t1:
+        overview_tab(p)
+    with t2:
+        page_screen("ds")
+    with t3:
+        page_history("dh")
+    with t4:
+        profile_tab(p)
+
+
+def page_analytics():
+    st.subheader("Analytics (all screenings, no personal details)")
     con = db()
     df = pd.read_sql_query("SELECT created_at,triage,status,top_class,p_cancer FROM screenings", con)
     con.close()
@@ -583,15 +1039,15 @@ def page_dashboard():
     left, right = st.columns(2)
     pie = px.pie(df, names="triage", hole=0.5, color="triage", color_discrete_map=COLORS,
                  title="Priority levels")
-    left.plotly_chart(pie)
+    left.plotly_chart(pie, key="an_pie")
     tc = df["top_class"].dropna().map(FULL).value_counts().reset_index()
     tc.columns = ["Class", "Count"]
     if not tc.empty:
-        right.plotly_chart(px.bar(tc, x="Class", y="Count", title="Most likely class"))
+        right.plotly_chart(px.bar(tc, x="Class", y="Count", title="Most likely class"), key="an_bar")
     df["day"] = df["created_at"].str[:10]
     per_day = df.groupby("day").size().reset_index(name="Screenings")
     st.plotly_chart(px.line(per_day, x="day", y="Screenings", markers=True,
-                            title="Screenings per day"))
+                            title="Screenings per day"), key="an_line")
 
 
 # ---------------- assistant (RAG-lite) ----------------
@@ -741,6 +1197,14 @@ def page_doctor():
         elif entered:
             st.caption("Press Enter to the passcode check.")
         return
+    tab_r, tab_a = st.tabs(["Review screenings", "Analytics"])
+    with tab_a:
+        page_analytics()
+    with tab_r:
+        doctor_review()
+
+
+def doctor_review():
     flt = st.radio("Show", ["Pending review", "Approved", "All"], horizontal=True)
     sql = "SELECT id,created_at,triage,status FROM screenings"
     rows = q(sql + (" ORDER BY id DESC" if flt == "All"
@@ -755,6 +1219,10 @@ def page_doctor():
     p = q("SELECT * FROM patients WHERE id=?", (s["patient_id"],), one=True)
     c1, c2 = st.columns([1, 2])
     c1.image(s["thumb"], caption=f"{p['name']}, {p['age']}, {p['sex']}")
+    if s["area_id"]:
+        ar = q("SELECT label,body_site FROM skin_areas WHERE id=?", (s["area_id"],), one=True)
+        if ar:
+            c1.caption(f"Area: {ar['label']} ({ar['body_site']})")
     with c2:
         st.write(f"AI priority: **{s['triage']}**  |  Binary cancer probability: **{s['p_cancer']:.0%}**")
         if s["mal"] is not None:
@@ -799,8 +1267,13 @@ with h2:
     code = st.selectbox("Language", list(LANGS), format_func=lambda c: LANGS[c][2],
                         key="lang_code")
 st.session_state["lang"] = code
+_me = current_patient()
+if _me is not None:
+    with h2:
+        if st.button("Log out", key="logout_top"):
+            logout()
 with h1:
-    st.markdown(f"<div class='hero'><h1>🩺 DermaCheck AI</h1><p>{t('sub')}</p></div>",
+    st.markdown(f"<div class='hero'><h1>🩺 DermaCheck AI</h1><p>{t('sub')}{(' | Signed in as ' + _html.escape(_me['name'])) if _me is not None else ''}</p></div>",
                 unsafe_allow_html=True)
 
 PAGES = ["home", "screen", "history", "dashboard", "assistant", "hospitals", "doctor", "eval"]
