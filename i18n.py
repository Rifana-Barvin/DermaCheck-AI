"""
Whole-app language switching for DermaCheck AI.

How it works
------------
* app.py keeps its English text exactly as written.
* When the person picks another language, every piece of text that Streamlit is about
  to show (headings, buttons, labels, messages, tabs, tables, drop-down options ...) goes
  through tr(), which looks the English text up in the dictionary for that language.
* Drop-down options are translated for DISPLAY only. The value saved in the database
  stays English, so nothing in the data changes when the language changes.
* Text that is not in the dictionary is shown in English (nothing breaks).

To add Hindi / Telugu / Malayalam for the whole app, copy the `TA` and `PATTERNS_TA`
blocks below, translate the right-hand side, and register them in `DICT` / `PATTERNS`.
(Report text, result guides and the 5 languages inside content.py already work.)
"""
import re
import functools
import streamlit as st

# --------------------------------------------------------------------------------------
# TAMIL  (English text  ->  Tamil text)
# --------------------------------------------------------------------------------------
TA = {
    # ---- sidebar / layout (new) ----
    "Navigation": "வழிசெலுத்தல்",
    "Language": "மொழி",
    "My profile": "என் சுயவிவரம்",
    "Not logged in": "உள்நுழையவில்லை",
    "Log in or register to start": "தொடங்க உள்நுழையவும் அல்லது பதிவு செய்யவும்",
    "Log out": "வெளியேறு",
    "Logged in": "உள்நுழைந்துள்ளீர்கள்",
    "Mobile": "கைப்பேசி",
    "Open my profile": "என் சுயவிவரத்தைத் திற",

    # ---- option lists (shown only, saved value stays English) ----
    "Female": "பெண்", "Male": "ஆண்", "Other": "மற்றவை",
    "Not known": "தெரியாது",
    "Diabetes": "நீரிழிவு", "Heart disease": "இதய நோய்",
    "High blood pressure": "உயர் இரத்த அழுத்தம்",
    "Organ transplant": "உறுப்பு மாற்று அறுவை சிகிச்சை",
    "Thyroid problem": "தைராய்டு பிரச்சினை",
    "Weak immunity (or taking steroid / immunity medicines)":
        "நோய் எதிர்ப்பு சக்தி குறைவு (அல்லது ஸ்டீராய்டு / நோய் எதிர்ப்பு மருந்துகள் எடுத்தல்)",
    "Do not send automatically": "தானாக அனுப்ப வேண்டாம்",
    "Email me": "எனக்கு மின்னஞ்சல் அனுப்புங்கள்",
    "SMS me": "எனக்கு SMS அனுப்புங்கள்",
    "Email and SMS": "மின்னஞ்சல் மற்றும் SMS",
    "Just noticed (less than 1 month)": "இப்போதுதான் கவனித்தேன் (1 மாதத்துக்கும் குறைவு)",
    "1 to 6 months": "1 முதல் 6 மாதங்கள்", "6 to 12 months": "6 முதல் 12 மாதங்கள்",
    "More than a year": "ஒரு வருடத்துக்கும் மேல்", "Since birth": "பிறப்பிலிருந்தே",
    "Itching": "அரிப்பு", "Bleeding": "இரத்தக் கசிவு",
    "Pain or tenderness": "வலி அல்லது தொட்டால் வலித்தல்",
    "Oozing or crusting": "நீர் வடிதல் அல்லது மேலோடு படிதல்",
    "Has grown bigger": "பெரிதாகியுள்ளது", "Has changed colour": "நிறம் மாறியுள்ளது",
    "Always burns, never tans (very fair)": "எப்போதும் வெயிலில் கருகும், கறுக்காது (மிகவும் வெளுப்பு)",
    "Burns easily, tans slightly (fair)": "எளிதில் கருகும், சிறிது கறுக்கும் (வெளுப்பு)",
    "Burns sometimes, tans gradually (medium)": "சில நேரம் கருகும், மெதுவாகக் கறுக்கும் (நடுத்தரம்)",
    "Rarely burns, tans easily (olive / light brown)": "அரிதாகக் கருகும், எளிதில் கறுக்கும் (ஆலிவ் / வெளிர் பழுப்பு)",
    "Very rarely burns (brown)": "மிக அரிதாகக் கருகும் (பழுப்பு)",
    "Never burns (dark brown / black)": "ஒருபோதும் கருகாது (அடர் பழுப்பு / கருப்பு)",
    "Not sure": "உறுதியாகத் தெரியாது",
    "No": "இல்லை", "Yes": "ஆம்",
    "Mostly indoors": "பெரும்பாலும் வீட்டுக்குள்",
    "Some time outdoors": "சிறிது நேரம் வெளியில்",
    "Mostly outdoors (farming, construction, etc.)": "பெரும்பாலும் வெளியில் (விவசாயம், கட்டுமானம் போன்றவை)",
    "Face": "முகம்", "Scalp": "உச்சந்தலை", "Neck": "கழுத்து", "Chest": "மார்பு",
    "Abdomen": "வயிறு", "Back": "முதுகு", "Upper arm": "மேல் கை", "Forearm": "முன்கை",
    "Hand": "கை", "Thigh": "தொடை", "Lower leg": "கீழ் கால்", "Foot": "பாதம்",
    "Morning": "காலை", "Afternoon": "மதியம்", "Evening": "மாலை", "Any time": "எந்த நேரமும்",

    # ---- triage / status words ----
    "URGENT": "அவசரம்", "SOON": "விரைவில்", "INCONCLUSIVE": "உறுதியற்றது", "ROUTINE": "வழக்கமானது",
    "Pending review": "மருத்துவர் பார்வைக்காகக் காத்திருக்கிறது",
    "Approved": "அங்கீகரிக்கப்பட்டது",
    "All": "அனைத்தும்", "Open": "திறந்தது", "Called": "அழைக்கப்பட்டது", "Closed": "முடிந்தது",
    "Doctor reviewed": "மருத்துவர் பார்த்துவிட்டார்",
    "Waiting for doctor": "மருத்துவருக்காகக் காத்திருக்கிறது",
    "none": "எதுவுமில்லை", "no symptoms ticked": "அறிகுறிகள் குறிக்கப்படவில்லை", "-": "-", "none yet": "இன்னும் இல்லை", "not entered": "உள்ளிடவில்லை",
    "no email added": "மின்னஞ்சல் சேர்க்கப்படவில்லை", "town not given": "ஊர் கொடுக்கப்படவில்லை",
    "not known": "தெரியாது", "not given": "கொடுக்கப்படவில்லை", "none given": "எதுவும் கொடுக்கப்படவில்லை",

    # ---- registration / login ----
    "Create your account": "உங்கள் கணக்கை உருவாக்குங்கள்",
    "**Your login**": "**உங்கள் உள்நுழைவு**",
    "Full name": "முழுப் பெயர்",
    "Mobile number (10 digits). You will log in with this.": "கைப்பேசி எண் (10 இலக்கங்கள்). இதைக் கொண்டே உள்நுழைவீர்கள்.",
    "Email (needed if you want reports by email)": "மின்னஞ்சல் (அறிக்கையை மின்னஞ்சலில் பெற விரும்பினால் தேவை)",
    "Choose a password (at least 8 characters)": "கடவுச்சொல்லைத் தேர்ந்தெடுக்கவும் (குறைந்தது 8 எழுத்துகள்)",
    "Type the password again": "கடவுச்சொல்லை மீண்டும் உள்ளிடவும்",
    "**Your photograph** (a clear photo of your face, so your record is yours)":
        "**உங்கள் புகைப்படம்** (உங்கள் முகம் தெளிவாகத் தெரியும் புகைப்படம், பதிவு உங்களுடையது என்பதற்காக)",
    "Upload a photo": "புகைப்படத்தைப் பதிவேற்றவும்",
    "...or take one now": "...அல்லது இப்போதே எடுக்கவும்",
    "**About you**": "**உங்களைப் பற்றி**",
    "I agree that my photos and details are stored and used for my skin check, and that a doctor may review them. I understand this app does not give a diagnosis.":
        "என் புகைப்படங்களும் விவரங்களும் என் தோல் பரிசோதனைக்காகச் சேமிக்கப்பட்டுப் பயன்படுத்தப்படுவதற்கும், மருத்துவர் அவற்றைப் பார்க்கலாம் என்பதற்கும் சம்மதிக்கிறேன். இந்தச் செயலி நோயறிதல் தராது என்பதைப் புரிந்துகொள்கிறேன்.",
    "Create my account": "என் கணக்கை உருவாக்கு",
    "This phone number already has an account. Please log in instead.":
        "இந்தத் தொலைபேசி எண்ணுக்கு ஏற்கனவே கணக்கு உள்ளது. தயவுசெய்து உள்நுழையவும்.",
    "Patient login": "நோயாளி உள்நுழைவு",
    "Phone number": "தொலைபேசி எண்", "Password": "கடவுச்சொல்",
    "Log in": "உள்நுழை", "Register": "பதிவு செய்",
    "Please log in or register to see this page.": "இந்தப் பக்கத்தைக் காண உள்நுழையவும் அல்லது பதிவு செய்யவும்.",

    # ---- profile fields ----
    "Age": "வயது", "Sex": "பாலினம்", "Town / village": "ஊர் / கிராமம்",
    "Height (cm)": "உயரம் (செ.மீ)", "Weight (kg)": "எடை (கிலோ)", "Blood group": "இரத்த வகை",
    "How does your skin react to the sun?": "வெயிலில் உங்கள் தோல் எவ்வாறு எதிர்வினை செய்கிறது?",
    "Anyone in your family had skin cancer?": "உங்கள் குடும்பத்தில் யாருக்காவது தோல் புற்றுநோய் இருந்ததா?",
    "Have you had skin cancer before?": "உங்களுக்கு முன்பு தோல் புற்றுநோய் இருந்ததா?",
    "Time spent in the sun": "வெயிலில் செலவிடும் நேரம்",
    "Do you have any of these health conditions?": "இந்த உடல்நலப் பிரச்சினைகளில் ஏதேனும் உங்களுக்கு உள்ளதா?",
    "Allergies or medicines you take (optional)": "ஒவ்வாமைகள் அல்லது நீங்கள் எடுக்கும் மருந்துகள் (விருப்பம்)",
    "Emergency contact name (optional)": "அவசரத் தொடர்பு நபர் பெயர் (விருப்பம்)",
    "Emergency contact phone (optional)": "அவசரத் தொடர்பு தொலைபேசி (விருப்பம்)",
    "**Getting your report**": "**உங்கள் அறிக்கையைப் பெறுதல்**",
    "Language for my reports": "என் அறிக்கைகளுக்கான மொழி",
    "Send my report after each check": "ஒவ்வொரு பரிசோதனைக்கும் பிறகு என் அறிக்கையை அனுப்பு",
    "Edit my details": "என் விவரங்களைத் திருத்து",
    "Email": "மின்னஞ்சல்",
    "Replace my photograph (optional)": "என் புகைப்படத்தை மாற்று (விருப்பம்)",
    "Save changes": "மாற்றங்களைச் சேமி",
    "The photograph could not be read.": "புகைப்படத்தைப் படிக்க முடியவில்லை.",
    "Add your email address, or choose a different way to get your report.":
        "உங்கள் மின்னஞ்சல் முகவரியைச் சேர்க்கவும், அல்லது அறிக்கையைப் பெற வேறு வழியைத் தேர்ந்தெடுக்கவும்.",
    "Saved.": "சேமிக்கப்பட்டது.",
    "Change my password": "என் கடவுச்சொல்லை மாற்று",
    "Current password": "தற்போதைய கடவுச்சொல்",
    "New password (at least 8 characters)": "புதிய கடவுச்சொல் (குறைந்தது 8 எழுத்துகள்)",
    "Type the new password again": "புதிய கடவுச்சொல்லை மீண்டும் உள்ளிடவும்",
    "Change password": "கடவுச்சொல்லை மாற்று",
    "The current password is not correct.": "தற்போதைய கடவுச்சொல் சரியில்லை.",
    "The new password must be at least 8 characters.": "புதிய கடவுச்சொல் குறைந்தது 8 எழுத்துகள் இருக்க வேண்டும்.",
    "The two new passwords do not match.": "இரண்டு புதிய கடவுச்சொற்களும் பொருந்தவில்லை.",
    "Password changed.": "கடவுச்சொல் மாற்றப்பட்டது.",

    # ---- sending reports ----
    "Send this report to me": "இந்த அறிக்கையை எனக்கு அனுப்பு",
    "Send it to": "இதற்கு அனுப்பு",
    "Reports are only sent to the email address and phone number on your own profile.":
        "அறிக்கைகள் உங்கள் சுயவிவரத்தில் உள்ள மின்னஞ்சல் முகவரிக்கும் தொலைபேசி எண்ணுக்கும் மட்டுமே அனுப்பப்படும்.",
    "Send now": "இப்போது அனுப்பு", "Sending...": "அனுப்பப்படுகிறது...",
    "Check email / SMS setup": "மின்னஞ்சல் / SMS அமைப்பைச் சரிபார்",
    "Send a test email": "சோதனை மின்னஞ்சல் அனுப்பு",
    "Send a test SMS": "சோதனை SMS அனுப்பு",
    "Email is set up.": "மின்னஞ்சல் அமைக்கப்பட்டுள்ளது.",
    "Email is NOT set up yet.": "மின்னஞ்சல் இன்னும் அமைக்கப்படவில்லை.",
    "SMS is set up.": "SMS அமைக்கப்பட்டுள்ளது.",
    "SMS is NOT set up yet.": "SMS இன்னும் அமைக்கப்படவில்லை.",
    "Test message from DermaCheck AI. If you can read this, sending works.":
        "DermaCheck AI-இலிருந்து சோதனைச் செய்தி. இதை நீங்கள் படிக்க முடிந்தால், அனுப்புதல் வேலை செய்கிறது.",
    "There is no email address on your profile.": "உங்கள் சுயவிவரத்தில் மின்னஞ்சல் முகவரி இல்லை.",
    "Email sending is not switched on yet. Please download the PDF instead.":
        "மின்னஞ்சல் அனுப்புதல் இன்னும் இயக்கப்படவில்லை. தயவுசெய்து PDF-ஐப் பதிவிறக்கவும்.",
    "SMS sending is not switched on yet. Please download the PDF instead.":
        "SMS அனுப்புதல் இன்னும் இயக்கப்படவில்லை. தயவுசெய்து PDF-ஐப் பதிவிறக்கவும்.",

    # ---- home ----
    "## Welcome to DermaCheck": "## DermaCheck-க்கு வரவேற்கிறோம்",
    "Check a spot on your skin, keep a record of how it changes, and ask a doctor to look at it.":
        "உங்கள் தோலில் உள்ள ஒரு புள்ளியைப் பரிசோதியுங்கள், அது எப்படி மாறுகிறது என்பதைப் பதிவு செய்யுங்கள், மருத்துவரைப் பார்க்கச் சொல்லுங்கள்.",
    "How does it work?": "இது எப்படி வேலை செய்கிறது?",
    "1. Create an account": "1. கணக்கை உருவாக்குங்கள்",
    "Use your mobile number, a password and your photo.": "உங்கள் கைப்பேசி எண், கடவுச்சொல், புகைப்படத்தைப் பயன்படுத்துங்கள்.",
    "2. Check a spot": "2. ஒரு புள்ளியைப் பரிசோதியுங்கள்",
    "Take a close-up photo of one spot. The app tells you how urgent it looks.":
        "ஒரு புள்ளியின் நெருக்கமான புகைப்படம் எடுங்கள். அது எவ்வளவு அவசரமாகத் தெரிகிறது என்பதைச் செயலி சொல்லும்.",
    "3. Keep track": "3. கண்காணியுங்கள்",
    "Check the same spot again later. The app shows what changed.":
        "அதே புள்ளியைப் பிறகு மீண்டும் பரிசோதியுங்கள். என்ன மாறியது என்பதைச் செயலி காட்டும்.",
    "4. Talk to a doctor": "4. மருத்துவரிடம் பேசுங்கள்",
    "Ask for a call-back. A doctor reviews your result.": "திரும்ப அழைக்கக் கேளுங்கள். மருத்துவர் உங்கள் முடிவைப் பார்ப்பார்.",
    "5. Get your report": "5. உங்கள் அறிக்கையைப் பெறுங்கள்",
    "Download it, or get it by email or SMS in your own language.":
        "பதிவிறக்கம் செய்யுங்கள், அல்லது உங்கள் மொழியில் மின்னஞ்சல் / SMS மூலம் பெறுங்கள்.",
    "### What you can do here": "### இங்கே நீங்கள் என்ன செய்யலாம்",
    "Check a skin spot with your camera, track changes in the same spot over time, download or receive your report in your language, listen to the result, ask a doctor to call you, and find a hospital near you.":
        "உங்கள் கேமராவால் தோல் புள்ளியைப் பரிசோதியுங்கள், அதே புள்ளியில் ஏற்படும் மாற்றங்களைக் காலப்போக்கில் கண்காணியுங்கள், உங்கள் மொழியில் அறிக்கையைப் பதிவிறக்குங்கள் அல்லது பெறுங்கள், முடிவைக் கேளுங்கள், மருத்துவர் உங்களை அழைக்கக் கேளுங்கள், அருகிலுள்ள மருத்துவமனையைக் கண்டறியுங்கள்.",

    # ---- dashboard / overview ----
    "You can only see your own information on this page.": "இந்தப் பக்கத்தில் உங்கள் சொந்தத் தகவல்களை மட்டுமே பார்க்க முடியும்.",
    "Overview": "மேலோட்டம்", "New screening": "புதிய பரிசோதனை", "History": "வரலாறு",
    "Checks done": "செய்த பரிசோதனைகள்", "Spots you track": "நீங்கள் கண்காணிக்கும் புள்ளிகள்",
    "Last check": "கடைசிப் பரிசோதனை",
    "You have not checked anything yet. Open the **New screening** tab to start.":
        "நீங்கள் இன்னும் எதையும் பரிசோதிக்கவில்லை. தொடங்க **புதிய பரிசோதனை** தாவலைத் திறக்கவும்.",
    "#### Your spots": "#### உங்கள் புள்ளிகள்",
    "#### Latest doctor note": "#### மருத்துவரின் சமீபத்திய குறிப்பு",
    "Spot": "புள்ளி", "Checks": "பரிசோதனைகள்", "Last checked": "கடைசியாகப் பரிசோதித்தது",
    "Latest risk level": "சமீபத்திய ஆபத்து நிலை", "Change": "மாற்றம்",
    "Risk level went up": "ஆபத்து நிலை அதிகரித்தது",
    "No change in risk level": "ஆபத்து நிலையில் மாற்றம் இல்லை",

    # ---- screening ----
    "A few questions about your spot (makes the result more reliable)":
        "உங்கள் புள்ளி பற்றிய சில கேள்விகள் (முடிவை மேலும் நம்பகமாக்கும்)",
    "Asymmetry: one half looks different from the other": "சமச்சீரின்மை: ஒரு பாதி மற்றொரு பாதியிலிருந்து வேறுபட்டுத் தெரிகிறது",
    "Border: the edges are irregular, ragged or blurred": "விளிம்பு: ஓரங்கள் ஒழுங்கற்று, கிழிந்தது போல் அல்லது மங்கலாக உள்ளன",
    "Colour: more than one colour (brown, black, red, white, blue)": "நிறம்: ஒன்றுக்கு மேற்பட்ட நிறங்கள் (பழுப்பு, கருப்பு, சிவப்பு, வெள்ளை, நீலம்)",
    "Diameter: bigger than about 6 mm (a pencil eraser)": "விட்டம்: சுமார் 6 மி.மீ-க்கு மேல் (பென்சில் அழிப்பான் அளவு)",
    "Evolving: it changed in size, shape or colour, or itches or bleeds": "மாறுகிறது: அளவு, வடிவம் அல்லது நிறம் மாறியது, அல்லது அரிக்கிறது அல்லது இரத்தம் வருகிறது",
    "Which spot are you checking?": "எந்தப் புள்ளியைப் பரிசோதிக்கிறீர்கள்?",
    "➕ A new spot": "➕ புதிய புள்ளி",
    "Give this spot a name": "இந்தப் புள்ளிக்கு ஒரு பெயர் கொடுங்கள்",
    "e.g. Mole on left forearm": "எ.கா. இடது முன்கையில் உள்ள மச்சம்",
    "Where on your body?": "உங்கள் உடலில் எங்கே?",
    "You have not saved a check for this spot yet.": "இந்தப் புள்ளிக்கு நீங்கள் இன்னும் பரிசோதனையைச் சேமிக்கவில்லை.",
    "How long have you noticed it?": "இதை எவ்வளவு காலமாகக் கவனித்து வருகிறீர்கள்?",
    "About how wide is it, in mm? (optional)": "இது சுமார் எவ்வளவு அகலம், மி.மீ-ல்? (விருப்பம்)",
    "Does the spot do any of these?": "இந்தப் புள்ளியில் இவற்றில் ஏதேனும் உள்ளதா?",
    "Upload a photo of the spot": "புள்ளியின் புகைப்படத்தைப் பதிவேற்றவும்", "Use camera": "கேமராவைப் பயன்படுத்து",
    "Photo of the spot": "புள்ளியின் புகைப்படம்", "Take a photo of the spot": "புள்ளியைப் புகைப்படம் எடுங்கள்",
    "Upload or take a close-up photo of one spot on your skin to begin.":
        "தொடங்க, உங்கள் தோலில் உள்ள ஒரு புள்ளியின் நெருக்கமான புகைப்படத்தைப் பதிவேற்றவும் அல்லது எடுக்கவும்.",
    "Your photo": "உங்கள் புகைப்படம்",
    "This is a close-up photo of one spot on my skin": "இது என் தோலில் உள்ள ஒரு புள்ளியின் நெருக்கமான புகைப்படம்",
    "Give the spot a name above to continue.": "தொடர, மேலே புள்ளிக்கு ஒரு பெயர் கொடுங்கள்.",
    "Check my skin": "என் தோலைப் பரிசோதி",
    "Checking... the first time can take a minute": "பரிசோதிக்கப்படுகிறது... முதல் முறை ஒரு நிமிடம் ஆகலாம்",
    "That spot does not belong to your account.": "அந்தப் புள்ளி உங்கள் கணக்குக்கு உரியது அல்ல.",
    "The image is too dark. Retake it in good, even light.": "படம் மிகவும் இருட்டாக உள்ளது. நல்ல, சீரான வெளிச்சத்தில் மீண்டும் எடுங்கள்.",
    "The image is too bright or washed out. Avoid flash glare.": "படம் மிகவும் பிரகாசமாக உள்ளது. ஃபிளாஷ் ஒளிர்வைத் தவிருங்கள்.",
    "The image has almost no detail. Move closer to the lesion.": "படத்தில் விவரங்கள் கிட்டத்தட்ட இல்லை. புண்ணுக்கு அருகில் செல்லுங்கள்.",
    "The image looks blurry. Hold the camera steady and focus on the lesion.": "படம் மங்கலாகத் தெரிகிறது. கேமராவை அசையாமல் பிடித்து புண்ணின் மீது கவனம் செலுத்துங்கள்.",
    "The face check is unavailable right now. Make sure the photo is not a portrait.": "முகச் சரிபார்ப்பு இப்போது கிடைக்கவில்லை. புகைப்படம் முகப்படம் அல்ல என்பதை உறுதி செய்யுங்கள்.",
    "A face was detected. Please upload a close-up of the skin lesion only, not a portrait.": "முகம் கண்டறியப்பட்டது. தோல் புண்ணின் நெருக்கமான படத்தை மட்டும் பதிவேற்றுங்கள், முகப்படத்தை அல்ல.",

    # ---- result ----
    "Want to speak to a doctor about this? Open the **Doctor** tab and ask for a call-back.":
        "இதைப் பற்றி மருத்துவரிடம் பேச வேண்டுமா? **மருத்துவர்** தாவலைத் திறந்து திரும்ப அழைக்கக் கேளுங்கள்.",
    "Voice output is unavailable right now.": "குரல் வெளியீடு இப்போது கிடைக்கவில்லை.",
    "Technical details (mainly for doctors)": "தொழில்நுட்ப விவரங்கள் (முக்கியமாக மருத்துவர்களுக்கு)",
    "This is the first check saved for this spot. Check the same spot again in a few weeks and DermaCheck will compare the two photos for you.":
        "இந்தப் புள்ளிக்குச் சேமிக்கப்பட்ட முதல் பரிசோதனை இது. சில வாரங்களுக்குப் பிறகு அதே புள்ளியை மீண்டும் பரிசோதியுங்கள், DermaCheck இரண்டு படங்களையும் ஒப்பிடும்.",
    "Time between photos": "படங்களுக்கு இடையிலான காலம்", "AI concern score": "AI கவலை மதிப்பெண்",
    "Size you entered": "நீங்கள் உள்ளிட்ட அளவு",
    "**This spot may have changed since your last check.** Please show it to a skin doctor.":
        "**கடைசிப் பரிசோதனைக்குப் பிறகு இந்தப் புள்ளி மாறியிருக்கலாம்.** தயவுசெய்து தோல் மருத்துவரிடம் காட்டுங்கள்.",
    "No big change since your previous check.": "முந்தைய பரிசோதனைக்குப் பிறகு பெரிய மாற்றம் இல்லை.",
    "Scores can shift with lighting, distance and focus, so compare the two photos yourself too. This is not a diagnosis. Any spot that grows, changes colour, bleeds or itches needs a dermatologist, whatever the scores say.":
        "வெளிச்சம், தூரம், கவனம் ஆகியவற்றால் மதிப்பெண்கள் மாறலாம், எனவே இரண்டு படங்களையும் நீங்களும் ஒப்பிடுங்கள். இது நோயறிதல் அல்ல. வளரும், நிறம் மாறும், இரத்தம் வரும் அல்லது அரிக்கும் எந்தப் புள்ளிக்கும் மதிப்பெண்கள் எதுவாக இருந்தாலும் தோல் மருத்துவர் தேவை.",

    # ---- history ----
    "You have not checked anything yet. Use the New screening tab to check your first spot.":
        "நீங்கள் இன்னும் எதையும் பரிசோதிக்கவில்லை. முதல் புள்ளியைப் பரிசோதிக்க புதிய பரிசோதனை தாவலைப் பயன்படுத்துங்கள்.",
    "Show": "காட்டு", "All my spots": "என் எல்லாப் புள்ளிகளும்",
    "Older checks (no spot name)": "பழைய பரிசோதனைகள் (புள்ளிப் பெயர் இல்லை)",

    # ---- analytics / evaluation (doctor area) ----
    "Analytics (all screenings, no personal details)": "பகுப்பாய்வு (எல்லாப் பரிசோதனைகளும், தனிப்பட்ட விவரங்கள் இல்லை)",
    "No data yet. Run a screening first.": "இன்னும் தரவு இல்லை. முதலில் ஒரு பரிசோதனை செய்யுங்கள்.",
    "Total": "மொத்தம்", "Urgent": "அவசரம்", "Average cancer probability": "சராசரி புற்றுநோய் நிகழ்தகவு",
    "Model evaluation and limitations": "மாதிரி மதிப்பீடும் வரம்புகளும்",
    "Honest numbers. Figures marked 'self-reported' come from the model authors, not from us.":
        "நேர்மையான எண்கள். 'self-reported' எனக் குறிக்கப்பட்டவை மாதிரி உருவாக்கியவர்களிடமிருந்து வந்தவை, எங்களுடையவை அல்ல.",
    "### Known limitations": "### அறியப்பட்ட வரம்புகள்",
    "- All models were trained on dermoscopy images. Accuracy on phone photos, and on darker skin tones, is unknown.":
        "- எல்லா மாதிரிகளும் டெர்மோஸ்கோபி படங்களில் பயிற்றுவிக்கப்பட்டவை. தொலைபேசிப் படங்களிலும் அடர் தோல் நிறங்களிலும் துல்லியம் தெரியாது.",
    "- The models give an answer for any image. The image check only blocks portraits, dark, bright, tiny or detail-free photos.":
        "- மாதிரிகள் எந்தப் படத்துக்கும் ஒரு பதிலைத் தரும். படச் சரிபார்ப்பு முகப்படங்கள், இருட்டான, மிகப் பிரகாசமான, சிறிய அல்லது விவரமற்ற படங்களை மட்டுமே தடுக்கும்.",
    "- If the first-stage model misses a cancer, the 7-class models never see it. The 'Always run the 7-class models' option reduces this risk.":
        "- முதல் நிலை மாதிரி ஒரு புற்றுநோயைத் தவறவிட்டால், 7-வகை மாதிரிகள் அதைப் பார்க்கவே பார்க்காது.",
    "- Test results from the Kaggle images are optimistic because the models may have seen similar images in training.":
        "- Kaggle படங்களின் சோதனை முடிவுகள் நம்பிக்கை மிகுந்தவை, ஏனெனில் மாதிரிகள் பயிற்சியில் ஒத்த படங்களைப் பார்த்திருக்கலாம்.",
    "- Thresholds for priority levels are provisional and not clinically validated.":
        "- முன்னுரிமை நிலைகளுக்கான வரம்புகள் தற்காலிகமானவை, மருத்துவ ரீதியாகச் சரிபார்க்கப்படவில்லை.",

    # ---- assistant ----
    "Skin health assistant": "தோல் ஆரோக்கிய உதவியாளர்",
    "Answers only from a small knowledge base. It cannot diagnose or advise on medicines.":
        "ஒரு சிறிய அறிவுத் தளத்திலிருந்து மட்டுமே பதில் தரும். நோயறிதல் செய்யவோ மருந்துகள் பற்றி ஆலோசனை தரவோ முடியாது.",
    "Ask about a lesion type, ABCDE, sun safety...": "புண் வகை, ABCDE, வெயில் பாதுகாப்பு பற்றிக் கேளுங்கள்...",
    "Thinking...": "யோசிக்கிறேன்...",

    # ---- hospitals ----
    "Hospital finder": "மருத்துவமனை தேடல்",
    "Enter your nearest town or city": "உங்களுக்கு அருகிலுள்ள ஊர் அல்லது நகரத்தை உள்ளிடவும்",
    "Town or city": "ஊர் அல்லது நகரம்", "Search radius (km)": "தேடல் ஆரம் (கி.மீ)",
    "Find hospitals": "மருத்துவமனைகளைக் கண்டுபிடி",
    "Place not found. Try a bigger town name.": "இடம் கிடைக்கவில்லை. பெரிய ஊரின் பெயரை முயற்சிக்கவும்.",
    "No hospitals found in OpenStreetMap for this area. Try a larger radius.":
        "இந்தப் பகுதிக்கு OpenStreetMap-இல் மருத்துவமனைகள் இல்லை. பெரிய ஆரத்தை முயற்சிக்கவும்.",
    "Data comes from OpenStreetMap and may be incomplete. It does not show whether a dermatology department is available, so call ahead.":
        "தரவு OpenStreetMap-இலிருந்து வருகிறது, முழுமையாக இல்லாமல் இருக்கலாம். தோல் மருத்துவப் பிரிவு உள்ளதா என்பதை இது காட்டாது, எனவே முன்கூட்டியே அழைத்துக் கேளுங்கள்.",

    # ---- talk to a doctor ----
    "### Talk to a doctor": "### மருத்துவரிடம் பேசுங்கள்",
    "The clinic's phone number has not been added yet. You can still ask for a call-back below.":
        "மருத்துவமனையின் தொலைபேசி எண் இன்னும் சேர்க்கப்படவில்லை. கீழே திரும்ப அழைக்கக் கேட்கலாம்.",
    "#### Ask a doctor to call you": "#### மருத்துவரை உங்களை அழைக்கக் கேளுங்கள்",
    "You already have 3 requests waiting. Please wait for the doctor to reply.":
        "ஏற்கனவே 3 கோரிக்கைகள் காத்திருக்கின்றன. மருத்துவர் பதில் சொல்லும் வரை காத்திருங்கள்.",
    "Is this about one of your checks?": "இது உங்கள் பரிசோதனைகளில் ஒன்றைப் பற்றியதா?",
    "What would you like to ask the doctor?": "மருத்துவரிடம் என்ன கேட்க விரும்புகிறீர்கள்?",
    "Best time to call you": "உங்களை அழைக்க ஏற்ற நேரம்",
    "Request a call-back": "திரும்ப அழைக்கக் கோரு",
    "Your request was sent. A doctor will call you.": "உங்கள் கோரிக்கை அனுப்பப்பட்டது. மருத்துவர் உங்களை அழைப்பார்.",
    "#### Your requests": "#### உங்கள் கோரிக்கைகள்",
    "Talk to a doctor": "மருத்துவரிடம் பேசுங்கள்", "Doctor login": "மருத்துவர் உள்நுழைவு",
    "Doctor area": "மருத்துவர் பகுதி", "Doctor log out": "மருத்துவர் வெளியேறு",
    "Analytics": "பகுப்பாய்வு", "Model details": "மாதிரி விவரங்கள்",
    "Doctor passcode": "மருத்துவர் கடவுக்குறியீடு", "Enter": "உள்ளிடு", "Wrong passcode.": "தவறான கடவுக்குறியீடு.",
    "Too many wrong passcodes. Reload the page and try again later.":
        "பல தவறான கடவுக்குறியீடுகள். பக்கத்தை மீண்டும் ஏற்றி, பிறகு முயற்சிக்கவும்.",
    "No requests here.": "இங்கே கோரிக்கைகள் இல்லை.",
    "Reply or note for the patient": "நோயாளிக்கான பதில் அல்லது குறிப்பு", "Status": "நிலை", "Save": "சேமி",
    "Nothing to show.": "காட்ட எதுவும் இல்லை.", "Select a screening": "ஒரு பரிசோதனையைத் தேர்ந்தெடுக்கவும்",
    "Final priority": "இறுதி முன்னுரிமை", "Doctor's note": "மருத்துவரின் குறிப்பு",
    "Approve and release": "அங்கீகரித்து வெளியிடு",

    # ---- other ----
    "Your photo": "உங்கள் புகைப்படம்",
    "Welcome": "வரவேற்கிறோம்",

    'Doctor login is switched off. The app owner turns it on by adding a line `DOCTOR_PASSCODE = "choose-a-passcode"` in the app\'s Secrets (Streamlit Cloud: Manage app > Settings > Secrets).':
        "மருத்துவர் உள்நுழைவு அணைக்கப்பட்டுள்ளது. செயலியின் உரிமையாளர் Secrets-இல் `DOCTOR_PASSCODE = \"choose-a-passcode\"` என்ற வரியைச் சேர்த்து இதை இயக்கலாம் (Streamlit Cloud: Manage app > Settings > Secrets).",

    # ---- reasons shown when sending fails ----
    "The email login was refused. For Gmail, turn on 2-Step Verification and use a 16-character App Password in SMTP_PASSWORD (not your normal password).":
        "மின்னஞ்சல் உள்நுழைவு மறுக்கப்பட்டது. Gmail-க்கு, 2-படி சரிபார்ப்பை இயக்கி, SMTP_PASSWORD-இல் 16 எழுத்து ஆப் கடவுச்சொல்லைப் பயன்படுத்துங்கள் (உங்கள் வழக்கமான கடவுச்சொல் அல்ல).",
    "The receiving address was refused. Check the email address on the profile.":
        "பெறுநர் முகவரி மறுக்கப்பட்டது. சுயவிவரத்தில் உள்ள மின்னஞ்சல் முகவரியைச் சரிபார்க்கவும்.",
    "Could not reach the mail server. Check SMTP_HOST and SMTP_PORT (Gmail: smtp.gmail.com, 587).":
        "மின்னஞ்சல் சேவையகத்தை அடைய முடியவில்லை. SMTP_HOST, SMTP_PORT-ஐச் சரிபார்க்கவும் (Gmail: smtp.gmail.com, 587).",
    "The SMS provider refused the message.": "SMS வழங்குநர் செய்தியை ஏற்க மறுத்தது.",
}

# --------------------------------------------------------------------------------------
# Texts that contain names / numbers / dates. {} marks the part that changes.
# --------------------------------------------------------------------------------------
PATTERNS_TA = [
    ("### Welcome, {}", "### வணக்கம், {}"),
    ("Welcome back, {}. Open **Dashboard** to check a spot, see your past checks or update your profile.",
     "மீண்டும் வருக, {}. ஒரு புள்ளியைப் பரிசோதிக்க, முந்தைய பரிசோதனைகளைப் பார்க்க அல்லது சுயவிவரத்தைப் புதுப்பிக்க **டாஷ்போர்டு** திறக்கவும்."),
    ("👤 {}  |  Age {}  |  {}", "👤 {}  |  வயது {}  |  {}"),
    ("Your past checks, {}", "உங்கள் முந்தைய பரிசோதனைகள், {}"),
    ("You last checked this spot on **{}**. The new photo will be compared with it, so try to use similar light and distance.",
     "இந்தப் புள்ளியை நீங்கள் கடைசியாக **{}** அன்று பரிசோதித்தீர்கள். புதிய படம் அதனுடன் ஒப்பிடப்படும், எனவே ஒத்த வெளிச்சம், தூரத்தைப் பயன்படுத்துங்கள்."),
    ("### How this spot has changed: {} ({})", "### இந்தப் புள்ளி எவ்வாறு மாறியுள்ளது: {} ({})"),
    ("Previous: {}  ({})", "முந்தையது: {}  ({})"),
    ("This screening: {}  ({})", "இந்தப் பரிசோதனை: {}  ({})"),
    ("{#} days", "{#} நாட்கள்"), ("{#} day", "{#} நாள்"),
    ("{#} points", "{#} புள்ளிகள்"),
    ("{#} mm", "{#} மி.மீ"),
    ("The risk level went up, from {} to {}.", "ஆபத்து நிலை {} இலிருந்து {} ஆக உயர்ந்தது."),
    ("The AI concern score went up by {} points.", "AI கவலை மதிப்பெண் {} புள்ளிகள் உயர்ந்தது."),
    ("The detailed risk score went up by {} points.", "விரிவான ஆபத்து மதிப்பெண் {} புள்ளிகள் உயர்ந்தது."),
    ("You reported more ABCDE warning signs ({} before, {} now).", "நீங்கள் அதிக ABCDE எச்சரிக்கை அறிகுறிகளைத் தெரிவித்தீர்கள் (முன்பு {}, இப்போது {})."),
    ("The size you entered grew from {} mm to {} mm.", "நீங்கள் உள்ளிட்ட அளவு {} மி.மீ-இலிருந்து {} மி.மீ ஆக வளர்ந்தது."),
    ("PDF could not be created: {}", "PDF உருவாக்க முடியவில்லை: {}"),
    ("**{}**  |  Mobile {}  |  {}", "**{}**  |  கைப்பேசி {}  |  {}"),
    ("Age {}  |  {}  |  {}  |  Blood group {}", "வயது {}  |  {}  |  {}  |  இரத்த வகை {}"),
    ("Height {} cm  |  Weight {} kg  |  BMI {}", "உயரம் {} செ.மீ  |  எடை {} கிலோ  |  BMI {}"),
    ("Health conditions: {}", "உடல்நலப் பிரச்சினைகள்: {}"),
    ("Skin and sun: {}  |  Family skin cancer: {}  |  Had skin cancer: {}",
     "தோலும் வெயிலும்: {}  |  குடும்பத்தில் தோல் புற்றுநோய்: {}  |  முன்பு தோல் புற்றுநோய்: {}"),
    ("Allergies / medicines: {}", "ஒவ்வாமைகள் / மருந்துகள்: {}"),
    ("Emergency contact: {}", "அவசரத் தொடர்பு: {}"),
    ("Report language: {}  |  Automatic sending: {}", "அறிக்கை மொழி: {}  |  தானியங்கி அனுப்புதல்: {}"),
    ("{} (DC-{}): {}", "{} (DC-{}): {}"),
    ("Email ({})", "மின்னஞ்சல் ({})"), ("SMS ({} {})", "SMS ({} {})"),
    ("Report sent to {}.", "அறிக்கை {} க்கு அனுப்பப்பட்டது."),
    ("Summary sent to {}.", "சுருக்கம் {} க்கு அனுப்பப்பட்டது."),
    ("To speak to {} now, call: **[{}](tel:{})**", "{} உடன் இப்போது பேச அழைக்கவும்: **[{}](tel:{})**"),
    ("The doctor will call {} {}.", "மருத்துவர் {} {} எண்ணை அழைப்பார்."),
    ("Best time: {}", "ஏற்ற நேரம்: {}"),
    ("Call-back requests ({})", "திரும்ப அழைக்கும் கோரிக்கைகள் ({})"),
    ("Checks to review ({})", "பார்வையிட வேண்டிய பரிசோதனைகள் ({})"),
    ("Area: {} ({})", "பகுதி: {} ({})"),
    ("The hospital search failed. Please try again later. ({})", "மருத்துவமனைத் தேடல் தோல்வியடைந்தது. பிறகு முயற்சிக்கவும். ({})"),
    ("Conditions: {}  |  Allergies / medicines: {}", "உடல்நலப் பிரச்சினைகள்: {}  |  ஒவ்வாமைகள் / மருந்துகள்: {}"),
    # sending (new messages written in app.py)
    ("Missing settings: {}", "இல்லாத அமைப்புகள்: {}"),
    ("Test email sent to {}.", "சோதனை மின்னஞ்சல் {} க்கு அனுப்பப்பட்டது."),
    ("Test SMS sent to {}.", "சோதனை SMS {} க்கு அனுப்பப்பட்டது."),
    ("The email could not be sent. {}", "மின்னஞ்சலை அனுப்ப முடியவில்லை. {}"),
    ("The SMS could not be sent. {}", "SMS-ஐ அனுப்ப முடியவில்லை. {}"),
    ("AI priority: **{}**  |  Binary cancer probability: **{}**", "AI முன்னுரிமை: **{}**  |  இருநிலை புற்றுநோய் நிகழ்தகவு: **{}**"),
    ("ABCDE signs reported: {} of 5. Noticed for: {}. Symptoms: {}.", "தெரிவிக்கப்பட்ட ABCDE அறிகுறிகள்: 5-இல் {}. கவனித்த காலம்: {}. அறிகுறிகள்: {}."),
    ("**{}**, age {}, {}  |  Mobile: [{}]({})", "**{}**, வயது {}, {}  |  கைப்பேசி: [{}]({})"),
    ("Height {} cm, weight {} kg, BMI {}, blood group {}", "உயரம் {} செ.மீ, எடை {} கிலோ, BMI {}, இரத்த வகை {}"),
    ("Skin: {}  |  Family skin cancer: {}  |  Had skin cancer: {}  |  Sun: {}", "தோல்: {}  |  குடும்பத்தில் தோல் புற்றுநோய்: {}  |  முன்பு தோல் புற்றுநோய்: {}  |  வெயில்: {}"),
    ("Related check: {}, AI risk level **{}**. Reported: {}; {}.", "தொடர்புடைய பரிசோதனை: {}, AI ஆபத்து நிலை **{}**. தெரிவித்தது: {}; {}."),
    # generic ones MUST stay last
    ("{}  |  {}", "{}  |  {}"),
    ("- {}", "- {}"),
]

DICT = {"ta": TA}
PATTERNS = {"ta": PATTERNS_TA}
_COMPILED = {}


def _compile(lang):
    if lang not in _COMPILED:
        out = []
        for en, tgt in PATTERNS.get(lang, []):
            parts = re.split(r"(\{#\}|\{\})", en)
            rx = "".join(r"([+\-\u2212]?\d+(?:\.\d+)?)" if p == "{#}" else ("(.+?)" if p == "{}" else re.escape(p)) for p in parts)
            out.append((re.compile("^" + rx + "$", re.S), tgt.replace("{#}", "{}")))
        _COMPILED[lang] = out
    return _COMPILED[lang]


def tr(s, lang=None):
    """Return s in the chosen language, or s unchanged when there is no translation."""
    if not isinstance(s, str) or not s:
        return s
    lang = lang or st.session_state.get("lang", "en")
    if lang == "en":
        return s
    table = DICT.get(lang)
    if not table:
        return s
    if s in table:
        return table[s]
    stripped = s.strip()
    if stripped != s and stripped in table:
        return s.replace(stripped, table[stripped])
    for rx, tgt in _compile(lang):
        m = rx.match(s)
        if m:
            vals = [tr(g, lang) for g in m.groups()]
            try:
                return tgt.format(*vals)
            except Exception:
                return s
    return s


# --------------------------------------------------------------------------------------
# Hooking into Streamlit
# --------------------------------------------------------------------------------------
_TEXT_FIRST = ["markdown", "caption", "subheader", "header", "title", "success", "warning",
               "error", "info", "write", "spinner", "toast", "expander", "button", "download_button",
               "form_submit_button", "checkbox", "toggle", "text_input", "text_area", "number_input",
               "slider", "file_uploader", "camera_input", "date_input", "metric", "chat_input",
               "selectbox", "multiselect", "radio", "popover", "link_button"]
_CHOICE = {"selectbox", "multiselect", "radio"}
_KW_TEXT = ("label", "help", "placeholder", "caption", "value_label")
_done = False


def _wrap(orig, name):
    @functools.wraps(orig)
    def inner(self, *args, **kwargs):
        if st.session_state.get("lang", "en") != "en":
            args = list(args)
            if args and isinstance(args[0], str):
                args[0] = tr(args[0])
            if name == "write":
                args = [tr(a) if isinstance(a, str) else a for a in args]
            for k in _KW_TEXT:
                if isinstance(kwargs.get(k), str):
                    kwargs[k] = tr(kwargs[k])
            if name == "metric":
                if len(args) > 2 and isinstance(args[2], str):
                    args[2] = tr(args[2])
                if len(args) > 1 and isinstance(args[1], str):
                    args[1] = tr(args[1])
                if isinstance(kwargs.get("delta"), str):
                    kwargs["delta"] = tr(kwargs["delta"])
                if isinstance(kwargs.get("value"), str):
                    kwargs["value"] = tr(kwargs["value"])
            if name in _CHOICE:
                fmt = kwargs.get("format_func")
                if fmt is None:
                    kwargs["format_func"] = lambda o: tr(o) if isinstance(o, str) else str(o)
                else:
                    kwargs["format_func"] = lambda o, _f=fmt: tr(_f(o))
            args = tuple(args)
        return orig(self, *args, **kwargs)
    return inner


def install_i18n():
    """Call once, near the top of app.py (safe to call on every rerun)."""
    global _done
    if _done:
        return
    from streamlit.delta_generator import DeltaGenerator as DG

    for name in _TEXT_FIRST:
        if hasattr(DG, name):
            setattr(DG, name, _wrap(getattr(DG, name), name))

    # st.image(caption=...)
    orig_img = DG.image

    @functools.wraps(orig_img)
    def image(self, *a, **k):
        if isinstance(k.get("caption"), str):
            k["caption"] = tr(k["caption"])
        return orig_img(self, *a, **k)
    DG.image = image

    # st.tabs([...])
    orig_tabs = DG.tabs

    @functools.wraps(orig_tabs)
    def tabs(self, labels, *a, **k):
        return orig_tabs(self, [tr(x) for x in labels], *a, **k)
    DG.tabs = tabs

    # st.dataframe(df): translate column names and text cells for display
    orig_df = DG.dataframe

    @functools.wraps(orig_df)
    def dataframe(self, data=None, *a, **k):
        try:
            import pandas as pd
            if isinstance(data, pd.DataFrame) and st.session_state.get("lang", "en") != "en":
                d = data.copy()
                d.columns = [tr(c) for c in d.columns]
                for c in d.columns:
                    if d[c].dtype == object:
                        d[c] = d[c].map(lambda v: tr(v) if isinstance(v, str) else v)
                data = d
        except Exception:
            pass
        return orig_df(self, data, *a, **k)
    DG.dataframe = dataframe

    # st.xxx at module level are bound to the main DeltaGenerator, so re-bind them
    for name in _TEXT_FIRST + ["image", "tabs", "dataframe"]:
        if hasattr(st, name) and hasattr(st, "_main"):
            setattr(st, name, getattr(st._main, name))
    _done = True
