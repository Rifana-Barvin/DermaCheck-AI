# DermaCheck AI

AI-assisted skin-lesion screening support (Streamlit), supervised by doctors.
This is a screening aid, not a diagnosis.

## Patient accounts
- **Register** with name, 10-digit phone number, password (8+ characters), a photograph and
  personal / skin-health details. Consent is required.
- **Log in** with phone number + password. Passwords are stored only as salted PBKDF2-SHA256
  hashes (600,000 iterations). Five wrong attempts lock the account for 10 minutes.
- Every patient page (Dashboard, Screening, History) needs a login. A patient can only read
  their own screenings, skin areas and profile; every database query is filtered by the
  logged-in patient's id.

## Dashboard
Overview, New screening, History, My profile (edit details, replace photo, change password)
and a Log out button.

## Skin-area tracking
Each lesion photo belongs to a named **skin area** (for example "Mole on left forearm").
A new screening of the same area is compared with the previous one: both photos side by side,
change in AI scores, priority level, ABCDE signs and optional size, plus a trend chart.
The app flags a *possible change* when scores, priority, ABCDE count or size rise.

## Photos
- **Profile photograph**: centre-cropped to 400x400 and stored with the patient record.
- **Skin-lesion photographs**: checked for quality (and rejected if they are portraits),
  then stored as a thumbnail with each screening.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Optional secrets (`.streamlit/secrets.toml`): `DOCTOR_PASSCODE`, `GEMINI_API_KEY`.

## Notes
- Data is kept in `dermacheck.db` (SQLite, git-ignored). On hosts with temporary disks
  (e.g. Streamlit Community Cloud) it is wiped on restart; use persistent storage for real use.
- A login lasts for the browser session; refreshing the page logs the patient out.
