import streamlit as st, numpy as np, json, cv2
from tensorflow import keras
from PIL import Image

st.set_page_config(page_title="PlantIQ", page_icon="🌿")
st.title("🌿 PlantIQ")
st.caption("Snap a leaf. Know the disease. Save the crop.")

@st.cache_resource
def load():
    return (keras.models.load_model("plantiq_model.keras"),
            json.load(open("labels.json")),
            json.load(open("treatments.json")))

model, labels, advice = load()

mode = st.radio("Choose how to add a photo", ["Upload a photo", "Use camera"], horizontal=True)
if mode == "Upload a photo":
    f = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])
else:
    f = st.camera_input("Take a photo of the leaf")

if f:
    img = Image.open(f).convert("RGB")
    st.image(img, use_container_width=True)

    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 60 or gray.mean() < 50:
        st.warning("⚠️ The photo looks blurry or dark. Retake it closer, in daylight.")

    x = np.expand_dims(np.array(img.resize((224, 224))), 0).astype("float32")
    p = model.predict(x)[0]
    i = int(np.argmax(p))
    conf = float(p[i]) * 100
    name = labels[i]
    pretty = name.replace("___", " - ").replace("_", " ")

    if conf < 70:
        st.warning(f"🟡 Low confidence ({conf:.0f}%). Please retake the photo or ask an agricultural extension officer.")
    elif "healthy" in name.lower():
        st.success(f"🟢 {pretty} ({conf:.0f}%)")
    else:
        st.error(f"🔴 {pretty} ({conf:.0f}%)")

    if conf >= 70:
        a = advice.get(name, {})
        st.subheader("✅ What to do now")
        for s in a.get("steps", []):
            st.write("• " + s)
        st.subheader("🛡️ Prevention")
        for s in a.get("prevention", []):
            st.write("• " + s)

    st.caption("PlantIQ gives guidance, not a lab test. Confirm serious outbreaks with a local expert.")
