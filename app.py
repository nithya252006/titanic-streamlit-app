import joblib
import pandas as pd
import streamlit as st

# Same order as training (see train_model.py)
FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("Would this passenger have survived?")
st.write("An educational model trained on the Titanic passenger list.")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=0,
                          help="1 = upper, 2 = middle, 3 = lower")
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
with col2:
    age = st.slider("Age (years)", 1, 80, 30)
    fare = st.slider("Fare paid (pounds)", 0, 500, 30)

if st.button("Predict", type="primary"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Run train_model.py to create model.joblib.")
        st.stop()
    except Exception:
        st.error("The model file could not be loaded. Re-run train_model.py to rebuild it.")
        st.stop()

    try:
        row = pd.DataFrame([[pclass, 1 if sex == "female" else 0, age, fare]], columns=FEATURES)
        chance = model.predict_proba(row)[0][1]
    except Exception:
        st.error("Those inputs could not be used. Please check the values and try again.")
        st.stop()

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(float(chance))
    if chance >= 0.5:
        st.success("The model predicts this passenger would likely have survived.")
    else:
        st.warning("The model predicts this passenger would likely not have survived.")

st.caption(
    "A decision tree (max depth 4) trained on 714 Titanic passengers with known age. "
    "About 80% accurate on unseen passengers. A learning exercise: it describes a "
    "historical dataset and is not advice."
)
