import streamlit as st
import pandas as pd
import joblib

# ================= LOAD MODEL =================
artifacts = joblib.load('best_classification_model.pkl')
model = artifacts['model']
scaler = artifacts['scaler']
label_encoder = artifacts['label_encoder']

st.set_page_config(page_title='Klasifikasi Jenis Obat', layout='centered')
st.title('Klasifikasi Jenis Obat Berdasarkan Data Medis Pasien')
st.write('Masukkan data pasien untuk memprediksi jenis obat yang sesuai.')

# ================= INPUT USER =================
age = st.number_input('Umur', min_value=1, max_value=120, value=30)
sex = st.selectbox('Jenis Kelamin', ['F', 'M'])
bp = st.selectbox('Tekanan Darah', ['LOW', 'NORMAL', 'HIGH'])
cholesterol = st.selectbox('Kolesterol', ['NORMAL', 'HIGH'])
na_to_k = st.number_input('Na_to_K', min_value=0.0, value=15.0)

# ================= MANUAL ENCODING =================
sex_map = {'F': 0, 'M': 1}
bp_map = {'LOW': 0, 'NORMAL': 1, 'HIGH': 2}
chol_map = {'NORMAL': 0, 'HIGH': 1}

if st.button('Prediksi'):
    input_data = pd.DataFrame([[ 
        age,
        sex_map[sex],
        bp_map[bp],
        chol_map[cholesterol],
        na_to_k
    ]], columns=['Age', 'Sex', 'BP', 'Cholesterol', 'Na_to_K'])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    result = label_encoder.inverse_transform(prediction)

    st.success(f'Hasil Prediksi Obat: {result[0]}')
