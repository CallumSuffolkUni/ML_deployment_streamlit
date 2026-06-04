import streamlit as st
import pandas as pd
import joblib
from sklearn.tree import plot_tree

# load your machine learning model
model = joblib.load('assignment_model_dt.pickle')


### Streamnlit app code starts here

st.title('Treatment Response Predictor')
st.markdown('**Provide patient information**:')  # you can use markdown like this

# Showing the df.head()
with st.expander('Dataframe for prediction'):
    df = pd.read_csv('Data.csv')
    st.dataframe(df.head(20))

# Placing inputs within the side Bar -
with st.sidebar:
    with st.form("inputs"):

        # get inputs
        gender = st.selectbox('Gender', ['female', 'male'])
        agegroup = st.selectbox('AgeGroup:', ['[30 - 49]', '[49 - 64]', '[64 - 90]'])
        race = st.selectbox('Race', ['Caucasian', 'Latin American', 'African', 'Asian', 'Other'])
        smokinghabit = st.selectbox('Smoking Habit', ['Former Smoker (> 1 year)', 'Active Smoker', 'No Smoker (<100 cigarettes/life time)', 'Unknown'])
        numfamlung = st.selectbox('# family members that suffered from lung cancer', [0, 1, 2, 3, 4, 5])
        numcycles1 = int(st.number_input("# Cycles of the pharmocotherapy treatment", min_value=0, max_value=100, value=10, step=1))
        comorbidity = st.selectbox('Set of comorbidities', ["['Other']", "['Heart disease', 'Other']", "['COLD', 'Other']", "['Heart disease', 'COLD', 'Other']", "['COLD']", "['Heart disease']", "['Heart disease', 'COLD']"])
        inistage = st.selectbox('Initial stage of lung cancer', ['IV', 'IIIA', 'IIIB', 'IVB', 'IVA', 'IIIC', 'Limited', 'IIB', 'Extended', 'IIA', 'IB', 'IA', 'Other'])
        histology = st.selectbox('Histology', ['Adenocarcinoma', 'Small cell carcinoma  (microcytic)', 'Squamous', 'NOS/Undifferentiated', 'Large cell carcinoma', 'Large cell neuroendocrine carcinoma', 'Adenosquamous', 'Sarcomatoid', 'Other'])
        phartreat1 = st.selectbox('Pharmacological Treatment', ['Intravenous chemotherapy', 'Neoadjuvant chemotherapy', 'Intravenous and oral chemotherapy', 'Targeted oral therapy', 'Sequential chemotherapy-radiotherapy', 'Immunotherapy', 'Intravenous chemotherapy + immunotherapy', 'Concomitant chemotherapy-radiotherapy', 'Adjuvant chemotherapy', 'Neoadjuvant  chemotherapy-radiotherapy', 'Adjuvant chemotherapy-radiotherapy'])
        progtype1= st.selectbox('Progression Type', ['Local and Distance', 'Local', 'Distance', 'Clinical progression'])

        
        submitted = st.form_submit_button("Predict Treatment Response")

if submitted:
    # Create a placeholder for the prediction result
    prediction_state = st.empty()

    patient = pd.DataFrame([
        {
            'Gender': gender,
            'AgeGroup': agegroup,
            'race': race,
            'smokinghabit': smokinghabit,
            'numfamlung': numfamlung,
            'numcycles1': numcycles1,
            'comorbidity': comorbidity,
            'inistage': inistage,
            'histology': histology,
            'phartreat1': phartreat1,
            'progtype1': progtype1
        }]
    )

    y_pred = model.predict(patient)
    proba = model.predict_proba(patient)

    st.subheader("Prediction")
    outcome_label = "Response" if y_pred[0] == 1 else "No Response"
    st.write(f"Predicted outcome: **{outcome_label}**") 


# Returning a readout of the given inputs
    st.subheader("Patient Summary")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Gender:**", gender)
        st.write("**Age Group:**", agegroup)
        st.write("**Smoking Habit:**", smokinghabit)
        st.write("**Initial Stage:**", inistage)

    with col2:
        st.write("**Family Lung Cases:**", numfamlung)
        st.write("**Treatment:**", phartreat1)
        st.write("**Histology:**", histology)
        st.write("**Cycles:**", numcycles1)


