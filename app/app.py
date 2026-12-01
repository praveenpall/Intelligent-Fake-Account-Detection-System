import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load model
model = joblib.load("model/fraud_model.joblib")

st.title("🔍 Instagram Fake Account Detection using Random Forest Classifier")

st.markdown("---")

# Upload dataset
uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

# Features
features = [
    'profile pic',
    'nums/length username',
    'fullname words',
    'nums/length fullname',
    'name==username',
    'description length',
    'external URL',
    'private',
    '#posts',
    '#followers',
    '#follows'
]

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)
    st.success("Dataset Loaded Successfully ✅")

    st.write("### 📄 Dataset Preview")
    st.write(data.head())

    if st.button("Run Random Forest Classifier"):

        try:
            X = data[features]
            predictions = model.predict(X)

            total = len(predictions)
            fake_count = (predictions == 1).sum()
            real_count = (predictions == 0).sum()

            st.success("Prediction Completed ✅")

            # -------------------------
            # SUMMARY
            # -------------------------
            st.write("### 📊 Summary")
            st.write(f"Total Accounts: {total}")
            st.write(f"Fake Accounts: {fake_count} ❌")
            st.write(f"Genuine Accounts: {real_count} ✅")

            st.write(f"Fake %: {fake_count/total*100:.2f}%")
            st.write(f"Genuine %: {real_count/total*100:.2f}%")

            # -------------------------
            # TABLE OUTPUT
            # -------------------------
            st.write("### 📄 Prediction Results")

            result_df = pd.DataFrame({
                "Account No": range(1, total + 1),
                "Prediction": ["Fake ❌" if p == 1 else "Genuine ✅" for p in predictions]
            })

            st.dataframe(result_df)

            # -------------------------
            # DOWNLOAD BUTTON
            # -------------------------
            st.download_button(
                "Download Results CSV",
                result_df.to_csv(index=False),
                file_name="prediction_results.csv"
            )

            # -------------------------
            # ACCURACY + SMALL GRAPH
            # -------------------------
            if "fake" in data.columns:
                acc = accuracy_score(data["fake"], predictions)

                st.write("### 🎯 Model Accuracy")
                st.success(f"Accuracy: {acc:.2f}")

                # Small clean graph
                fig, ax = plt.subplots(figsize=(3, 2))  # 👈 smaller size
                ax.bar(["Accuracy"], [acc])
                ax.set_ylim(0, 1)
                ax.set_ylabel("Score")

                st.pyplot(fig)

        except Exception as e:
            st.error(f"Error: {e}")

else:
    st.warning("Please upload dataset first ⚠️")