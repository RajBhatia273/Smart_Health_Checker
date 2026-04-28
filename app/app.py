import threading
import speech_recognition as sr
import pyttsx3

# Initialize voice engine
engine = pyttsx3.init()

def speak(text):
    def run():
        try:
            import pyttsx3
            engine = pyttsx3.init('sapi5')
            engine.setProperty('rate', 150)
            engine.setProperty('volume', 2.0)

            voices = engine.getProperty('voices')
            engine.setProperty('voice', voices[0].id)

            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("Voice error:", e)

    import threading
    threading.Thread(target=run).start()

def get_voice_input():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Speak now...")
        audio = r.listen(source)

    try:
        text = r.recognize_google(audio)
        return text
    except:
        return ""



from flask import Flask, request, render_template
import pickle
import pandas as pd

app = Flask(__name__)

# ✅ Load model + encoder + symptoms
model = pickle.load(open("../model/model.pkl", "rb"))
encoder = pickle.load(open("../model/encoder.pkl", "rb"))
all_symptoms = pickle.load(open("../model/symptoms.pkl", "rb"))

# ✅ Load extra data
desc = pd.read_csv("../data/symptom_Description.csv")
prec = pd.read_csv("../data/symptom_precaution.csv")

desc.columns = desc.columns.str.strip()
prec.columns = prec.columns.str.strip()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/voice")
def voice():
    text = get_voice_input()

    # Convert input → list
    user_symptoms = text.lower().split(",")
    user_symptoms = [s.strip().replace(" ", "_") for s in user_symptoms]

    # Create feature vector
    features = [0] * len(all_symptoms)

    for i, symptom in enumerate(all_symptoms):
        for user_symptom in user_symptoms:
            if user_symptom.replace(" ", "_") == symptom:
                features[i] = 1

    # 🔥 RULE-BASED LOGIC
    prediction = None
    confidence = 0

    if "fever" in user_symptoms and "cough" in user_symptoms:
        if "breathlessness" in user_symptoms:
            prediction = "Bronchial Asthma"
            confidence = 85
        elif "body_pain" in user_symptoms:
            prediction = "Flu"
            confidence = 80
        else:
            prediction = "Common Cold"
            confidence = 75

    # 🔥 ML fallback
    if prediction is None:
        pred = model.predict([features])[0]
        prediction = encoder.inverse_transform([pred])[0]

        prob = model.predict_proba([features]).max()
        confidence = round(prob * 100, 2)

    # Severity
    score = sum(features)
    if score >= 5:
        severity = "High"
        advice = "Visit doctor immediately"
    elif score >= 3:
        severity = "Medium"
        advice = "Consult doctor"
    else:
        severity = "Low"
        advice = "Take rest"

    # Description
    description = desc[desc["Disease"] == prediction]["Description"].values
    description = description[0] if len(description) > 0 else "No description available"

    # Precautions
    precautions = prec[prec["Disease"] == prediction].values
    precautions = precautions[0][1:] if len(precautions) > 0 else []

    # 🔊 Speak output
    speak(f"You may have {prediction}. Please take care.")

    return render_template("index.html",
                           voice_text=text,
                           prediction=prediction,
                           confidence=confidence,
                           severity=severity,
                           advice=advice,
                           description=description,
                           precautions=precautions)

    
@app.route("/predict", methods=["POST"])
def predict():

    # 🔥 Get text input instead of dropdown
    text = request.form.get("text_symptoms", "")

    # Convert input → list
    user_symptoms = text.lower().split(",")
    user_symptoms = [s.strip().replace(" ", "_") for s in user_symptoms]


    # 🔥 STEP 1: Minimum symptom check
    if len(user_symptoms) < 3:
        return render_template("index.html",
         
                               error="⚠️ Please enter at least 3 symptoms for accurate prediction")
    # Create feature vector


    features = [0] * len(all_symptoms)

    for i, symptom in enumerate(all_symptoms):
        for user_symptom in user_symptoms:
             if user_symptom.replace(" ", "_") == symptom:
                features[i] = 1

    # 🔥 STEP 2: Rule-based logic
    prediction = None
    confidence = 0

    if "fever" in user_symptoms and "cough" in user_symptoms:
        if "loss_of_smell" in user_symptoms or "breathlessness" in user_symptoms:
            prediction = "Covid"
            confidence = 90
        elif "body_pain" in user_symptoms:
            prediction = "Flu"
            confidence = 85
        else:
            prediction = "Common Cold"
            confidence = 80

    elif "fever" in user_symptoms and "joint_pain" in user_symptoms:
        prediction = "Dengue"
        confidence = 90

    elif "itching" in user_symptoms and "skin_rash" in user_symptoms:
        prediction = "Allergy"
        confidence = 85
    # Prediction
    # If rule didn't run → use ML
    if prediction is None:
        pred = model.predict([features])[0]
        prediction = encoder.inverse_transform([pred])[0]

        prob = model.predict_proba([features]).max()
        confidence = round(prob * 100, 2)

    # Severity (based on number of symptoms)
    score = sum(features)
    if score >= 5:
        severity = "High"
        advice = "Visit doctor immediately"
    elif score >= 3:
        severity = "Medium"
        advice = "Consult doctor"
    else:
        severity = "Low"
        advice = "Take rest"

    # Description
    description = desc[desc["Disease"] == prediction]["Description"].values
    description = description[0] if len(description) > 0 else "No description available"

    # Precautions
    precautions = prec[prec["Disease"] == prediction]

    if not precautions.empty:
        precautions = precautions.iloc[0][1:].tolist()
    else:
        precautions = []

    return render_template("index.html",
                           prediction=prediction,
                           confidence=confidence,
                           severity=severity,
                           advice=advice,
                           description=description,
                           precautions=precautions)

if __name__ == "__main__":
    app.run(debug=True)