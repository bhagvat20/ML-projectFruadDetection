import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Fraud Guard", page_icon="🛡️")

@st.cache_data
def get_model():
    df = pd.read_csv("creditcard_sample.csv")
    X, y = df.drop("Class", axis=1), df["Class"]
    scaler = StandardScaler().fit(X)
    X_s = pd.DataFrame(scaler.transform(X), columns=X.columns)
    rf = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_s, y)
    return df, scaler, rf, rf.score(X_s, y)

try:
    df, scaler, rf, accuracy = get_model()
    
    st.title("🛡️ Fraud Guard Intelligence")
    st.metric("Model Training Accuracy", f"{accuracy*100:.1f}%", help="Based on historical records")
    
    with st.sidebar:
        st.header("⚙️ Live Input Panel")
        inputs = {
            "Time": st.number_input("Transaction Time", value=0.0),
            "Amount": st.slider("Transaction Amount ($)", 0.0, 5000.0, 200.0),
            "V1": st.slider("📍 Location Consistency", -5.0, 5.0, 0.0, help="Matches user's usual spending locations"),
            "V2": st.slider("📱 Device Security Score", -5.0, 5.0, 0.0, help="Trust level of the device/phone being used"),
            "V3": st.slider("🕒 Transaction Frequency", -5.0, 5.0, 0.0, help="How often purchases are made in a short time"),
            "V4": st.slider("🌐 Network/IP Reputation", -5.0, 5.0, 0.0, help="Safety score of the internet connection used")

        }

    # Real-time Prediction Logic
    input_df = pd.DataFrame([inputs])
    # Preserve feature names during scaling to avoid warnings
    scaled_data = pd.DataFrame(scaler.transform(input_df), columns=input_df.columns)
    prob = rf.predict_proba(scaled_data)[0][1]

    # --- Live Result Dashboard ---
    st.subheader("🤖 AI Decision Engine")
    res_col1, res_col2 = st.columns([1, 2])
    
    with res_col1:
        st.metric("Fraud Risk", f"{prob*100:.1f}%")
        
    with res_col2:
        if prob > 0.6:
            st.error("🚨 SYSTEM VERDICT: DANGER (High Fraud Risk)")
            st.warning("Recommendation: Block Transaction and Notify User.")
        elif prob > 0.3:
            st.warning("⚠️ SYSTEM VERDICT: CAUTION (Suspicious Pattern)")
            st.info("Recommendation: Flag for Manual Review.")
        else:
            st.success("✅ SYSTEM VERDICT: SECURE (Normal Activity)")
            st.markdown("*Pattern matches safe historical behaviors.*")

    st.divider()
    
    # Show it's actually working
    st.write("### 📁 Historical Transaction Log")

    st.dataframe(df.head(10), use_container_width=True)

except Exception as e:
    st.error(f"Setup Error: {e}")
