import streamlit as st
import pandas as pd
import joblib

# --- НАСТРОЙКИ СТРАНИЦЫ ---
st.set_page_config(page_title="Прогноз риска заболевания сердца", page_icon="❤️", layout="wide")


# --- ЗАГРУЗКА АРТЕФАКТОВ ---
@st.cache_resource
def load_artifacts():
    try:
        artifacts = joblib.load('streamlit_artifacts.pkl')
        return artifacts
    except FileNotFoundError:
        st.error("Файл streamlit_artifacts.pkl не найден!")
        return None


artifacts = load_artifacts()

if artifacts:
    # Распаковываем всё, что сохранили при обучении
    model = artifacts['best_model']
    encoders = artifacts['encoders']
    scaler = artifacts['scaler']
    cat_cols = artifacts['cat_cols']
    num_cols = artifacts['num_cols']
    features_order = artifacts['features_order']

    # --- ИНТЕРФЕЙС ---
    st.title("❤️ Система прогнозирования риска заболевания сердца")
    st.markdown(
        "Введите клинические данные пациента. Данные будут автоматически закодированы и масштабированы перед подачей в модель.")

    with st.form("patient_data_form"):
        st.subheader("Данные пациента")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Возраст (Age)", min_value=1, max_value=120, value=40)
            sex = st.selectbox("Пол (Sex)", options=["M", "F"])
            chest_pain = st.selectbox("Тип боли в груди (ChestPainType)", options=["ATA", "NAP", "ASY", "TA"])
            resting_bp = st.number_input("Артериальное давление в покое (RestingBP)", min_value=0, value=140)

        with col2:
            cholesterol = st.number_input("Уровень холестерина (Cholesterol)", min_value=0, value=289)
            fasting_bs = st.selectbox("Уровень сахара натощак > 120 mg/dl (FastingBS)", options=[0, 1])
            resting_ecg = st.selectbox("Результат ЭКГ в покое (RestingECG)", options=["Normal", "ST", "LVH"])
            max_hr = st.number_input("Максимальная частота пульса (MaxHR)", min_value=60, max_value=250, value=172)

        with col3:
            exercise_angina = st.selectbox("Стенокардия при нагрузке (ExerciseAngina)", options=["N", "Y"])
            oldpeak = st.number_input("Oldpeak (депрессия сегмента ST)", min_value=-5.0, max_value=10.0, value=0.0,
                                      step=0.1)
            st_slope = st.selectbox("Наклон сегмента ST при нагрузке (ST_Slope)", options=["Up", "Flat", "Down"])

        submitted = st.form_submit_button("🔍 Сделать прогноз", use_container_width=True)

        if submitted:
            # 1. Собираем сырые данные в словарь
            input_data = {
                'Age': age,
                'Sex': sex,
                'ChestPainType': chest_pain,
                'RestingBP': resting_bp,
                'Cholesterol': cholesterol,
                'FastingBS': fasting_bs,
                'RestingECG': resting_ecg,
                'MaxHR': max_hr,
                'ExerciseAngina': exercise_angina,
                'Oldpeak': oldpeak,
                'ST_Slope': st_slope
            }

            # 2. Создаем DataFrame
            df_raw = pd.DataFrame([input_data])

            # 3. ПРЕДОБРАБОТКА (точно такая же, как при обучении)
            try:
                # Кодируем категориальные признаки с помощью ТЕХ ЖЕ энкодеров
                for col in cat_cols:
                    df_raw[col] = encoders[col].transform(df_raw[col].astype(str))

                # Масштабируем числовые признаки с помощью ТЕХ ЖЕ скейлеров
                df_raw[num_cols] = scaler.transform(df_raw[num_cols])

                # Выстраиваем колонки в правильном порядке
                df_processed = df_raw[features_order]

            except Exception as e:
                st.error(f"Ошибка предобработки данных: {e}")
                st.stop()

            # 4. ПРЕДСКАЗАНИЕ
            prediction = model.predict(df_processed)[0]
            prediction_proba = model.predict_proba(df_processed)[0]

            # 5. ВЫВОД РЕЗУЛЬТАТА
            st.markdown("---")
            st.subheader("Результат прогноза")

            prob_disease = prediction_proba[1] * 100
            prob_healthy = prediction_proba[0] * 100

            if prediction == 1:
                st.error(f"⚠️ **Высокий риск заболевания сердца!**")
                st.metric(label="Вероятность наличия заболевания", value=f"{prob_disease:.1f}%")
                st.progress(int(prob_disease))
            else:
                st.success(f"✅ **Риск заболевания сердца низкий**")
                st.metric(label="Вероятность здорового исхода", value=f"{prob_healthy:.1f}%")
                st.progress(int(prob_healthy))