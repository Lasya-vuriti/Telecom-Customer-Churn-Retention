import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.predict import load_model_artifacts, predict_single, get_risk_factors, simulate_retention_offer

OFFERS = {
    'Discount 10%': 0.10,
    'Discount 20%': 0.18,
    'Free Upgrade': 0.15,
    'Loyalty Bonus': 0.12,
    'Contract Extension (1yr)': 0.20,
    'Contract Extension (2yr)': 0.25,
    'Bundle Services': 0.17,
}


@st.cache_resource
def get_artifacts():
    return load_model_artifacts()


@st.cache_data
def load_data():
    from src.data.make_dataset import load_raw_data
    return load_raw_data()


artifacts = get_artifacts()
model = artifacts['model']
feature_names = artifacts['feature_names']
df = load_data()


st.set_page_config(
    page_title="ChurnGuard - Customer Retention Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2a5298;
    }
    .risk-high { border-left-color: #dc3545; }
    .risk-medium { border-left-color: #ffc107; }
    .risk-low { border-left-color: #28a745; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 24px;
        background-color: #f0f2f6;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2a5298;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


def predict_churn(input_dict):
    return predict_single(input_dict, artifacts)


def risk_badge(prob):
    if prob > 0.5:
        return "🔴 **HIGH RISK**", "risk-high", "Immediate action needed"
    elif prob > 0.3:
        return "🟡 **MEDIUM RISK**", "risk-medium", "Monitor closely"
    else:
        return "🟢 **LOW RISK**", "risk-low", "Customer is stable"


st.markdown("""
<div class="main-header">
    <h1 style="margin:0;">🛡️ ChurnGuard - Customer Retention Dashboard</h1>
    <p style="margin:0.5rem 0 0 0; opacity:0.9;">Predict churn risk • Simulate retention offers • Take action</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 **Score Customer**", 
    "📋 **Batch Scoring**", 
    "🎁 **Offer Simulator**", 
    "📊 **Insights**"
])

with tab1:
    st.markdown("### Enter customer details to get instant churn risk score")
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("#### 👤 Customer Profile")
        
        with st.expander("📋 Basic Info", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                gender = st.selectbox("Gender", ["Male", "Female"])
                senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            with c2:
                partner = st.selectbox("Partner", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["Yes", "No"])
        
        with st.expander("📱 Services", expanded=True):
            tenure = st.slider("Tenure (months)", 1, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multi_line = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            internet = st.selectbox("Internet", ["DSL", "Fiber optic", "No"])
            
            if internet != "No":
                c1, c2 = st.columns(2)
                with c1:
                    sec = st.selectbox("Online Security", ["Yes", "No"])
                    backup = st.selectbox("Online Backup", ["Yes", "No"])
                    device = st.selectbox("Device Protection", ["Yes", "No"])
                with c2:
                    tech = st.selectbox("Tech Support", ["Yes", "No"])
                    tv = st.selectbox("Streaming TV", ["Yes", "No"])
                    movies = st.selectbox("Streaming Movies", ["Yes", "No"])
            else:
                sec = backup = device = tech = tv = movies = "No internet service"
        
        with st.expander("💰 Billing & Contract", expanded=True):
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (auto)", "Credit card (auto)"
            ])
            monthly = st.number_input("Monthly Charges (₹)", 200.0, 1500.0, 650.0, 10.0)
            total = st.number_input("Total Charges (₹)", 200.0, 100000.0, monthly * tenure, 50.0)
    
    with col2:
        st.markdown("#### 📊 Risk Assessment")
        
        customer_data = {
            'gender': gender, 'senior_citizen': 1 if senior == "Yes" else 0,
            'partner': partner, 'dependents': dependents, 'tenure': tenure,
            'phone_service': phone, 'multiple_lines': multi_line,
            'internet_service': internet, 'online_security': sec,
            'online_backup': backup, 'device_protection': device,
            'tech_support': tech, 'streaming_tv': tv, 'streaming_movies': movies,
            'contract': contract, 'paperless_billing': paperless,
            'payment_method': payment, 'monthly_charges': monthly, 'total_charges': total
        }
        
        prob = predict_churn(customer_data)
        badge, css_class, desc = risk_badge(prob)
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Churn Probability", 'font': {'size': 20}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': "#dc3545" if prob > 0.5 else "#ffc107" if prob > 0.3 else "#28a745"},
                'bgcolor': "white",
                'steps': [
                    {'range': [0, 30], 'color': "#d4edda"},
                    {'range': [30, 50], 'color': "#fff3cd"},
                    {'range': [50, 70], 'color': "#f8d7da"},
                    {'range': [70, 100], 'color': "#f5c6cb"}
                ],
                'threshold': {'line': {'color': "red", 'width': 4}, 'value': 50}
            }
        ))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown(f"""
        <div class="metric-card {css_class}">
            <h3 style="margin:0;">{badge}</h3>
            <p style="margin:0.5rem 0 0 0; color:#666;">{desc}</p>
            <p style="margin:0.5rem 0 0 0; font-size:1.2rem;"><strong>{prob:.1%}</strong> probability of leaving</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("#### ⚠️ Why this score?")
        factors = get_risk_factors(customer_data)
        if factors:
            for f in factors:
                st.markdown(f"- **{f}** increases churn risk")
        else:
            st.success("✅ No major risk factors detected")

with tab2:
    st.markdown("### Upload a CSV file to score multiple customers at once")
    
    uploaded = st.file_uploader("Choose CSV file", type=['csv'], 
        help="File must contain customer_id and all feature columns")
    
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        st.info(f"Loaded **{len(batch_df)}** customers")
        
        if st.button("🚀 Score All Customers", type="primary"):
            with st.spinner("Scoring..."):
                from src.models.predict import predict_batch
                results = predict_batch(batch_df, artifacts)
            
            high = len(results[results['risk_level'] == 'HIGH'])
            med = len(results[results['risk_level'] == 'MEDIUM'])
            low = len(results[results['risk_level'] == 'LOW'])
            
            c1, c2, c3 = st.columns(3)
            c1.metric("🔴 High Risk", high, f"{high/len(results):.0%}")
            c2.metric("🟡 Medium Risk", med, f"{med/len(results):.0%}")
            c3.metric("🟢 Low Risk", low, f"{low/len(results):.0%}")
            
            st.markdown("#### Results Preview")
            display_cols = ['customer_id', 'churn_probability', 'risk_level']
            st.dataframe(results[display_cols].head(20), use_container_width=True, hide_index=True)
            
            csv = results.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Full Results", csv, "churn_scores.csv", "text/csv")

with tab3:
    st.markdown("### See how retention offers reduce churn risk")
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("#### Customer Profile")
        
        c1, c2 = st.columns(2)
        with c1:
            sim_tenure = st.slider("Tenure (months)", 1, 72, 12, key="s_ten")
            sim_contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="s_con")
            sim_internet = st.selectbox("Internet", ["DSL", "Fiber optic", "No"], key="s_int")
            sim_tech = st.selectbox("Tech Support", ["Yes", "No"], key="s_tech")
        with c2:
            sim_payment = st.selectbox("Payment", ["Electronic check", "Mailed check", "Bank transfer (auto)", "Credit card (auto)"], key="s_pay")
            sim_monthly = st.number_input("Monthly Charges (₹)", 200.0, 1500.0, 650.0, 10.0, key="s_mon")
        
        sim_data = {
            'gender': 'Female', 'senior_citizen': 0, 'partner': 'Yes', 'dependents': 'No',
            'tenure': sim_tenure, 'phone_service': 'Yes', 'multiple_lines': 'No',
            'internet_service': sim_internet, 'online_security': 'No', 'online_backup': 'No',
            'device_protection': 'No', 'tech_support': sim_tech, 'streaming_tv': 'No',
            'streaming_movies': 'No', 'contract': sim_contract, 'paperless_billing': 'Yes',
            'payment_method': sim_payment, 'monthly_charges': sim_monthly, 'total_charges': sim_monthly * sim_tenure
        }
        
        base = predict_churn(sim_data)
        st.metric("Current Risk", f"{base:.1%}")
        
        offer = st.selectbox("Select Offer", list(OFFERS.keys()))
        new = simulate_retention_offer(base, offer, sim_tenure, sim_monthly)
        reduction = (base - new) / base * 100
    
    with col2:
        st.markdown("#### Impact Analysis")
        
        c1, c2 = st.columns(2)
        c1.metric("Before", f"{base:.1%}")
        c2.metric("After Offer", f"{new:.1%}", f"-{reduction:.1f}%")
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=['Current Risk', f'With {offer}'],
            y=[base * 100, new * 100],
            marker_color=['#dc3545', '#28a745'],
            text=[f"{base:.1%}", f"{new:.1%}"],
            textposition='auto',
            width=0.5
        ))
        fig.update_layout(
            title="Churn Probability Reduction",
            yaxis_title="Probability (%)",
            height=300,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("#### Compare All Offers")
        rows = []
        for o, r in OFFERS.items():
            p = simulate_retention_offer(base, o, sim_tenure, sim_monthly)
            rows.append({
                'Offer': o,
                'Projected Risk': f"{p:.1%}",
                'Reduction': f"{(base-p)/base*100:.1f}%",
                'Effectiveness': '⭐' * min(5, int((base-p)/base*100/5))
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab4:
    st.markdown("### Population-Level Insights")
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Total Customers", f"{len(df):,}")
    c2.metric("📉 Churn Rate", f"{df['churn'].mean():.1%}")
    c3.metric("📅 Avg Tenure", f"{df['tenure'].mean():.0f} months")
    c4.metric("💰 Avg Monthly", f"₹{df['monthly_charges'].mean():.0f}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(df, x='tenure', color='churn', nbins=20,
                          title='Churn by Tenure', color_discrete_map={0:'#28a745', 1:'#dc3545'})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        contract_rate = df.groupby('contract')['churn'].mean().reset_index()
        fig = px.bar(contract_rate, x='contract', y='churn', title='Churn Rate by Contract',
                     color='churn', color_continuous_scale='Reds')
        fig.update_layout(yaxis_tickformat='.0%', showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        pay_rate = df.groupby('payment_method')['churn'].mean().reset_index()
        fig = px.bar(pay_rate, x='payment_method', y='churn', title='Churn Rate by Payment Method',
                     color='churn', color_continuous_scale='Reds')
        fig.update_layout(yaxis_tickformat='.0%', xaxis_tickangle=-30, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        if hasattr(model, 'feature_importances_'):
            imp = pd.DataFrame({'feature': feature_names, 'importance': model.feature_importances_})
            imp = imp.sort_values('importance', ascending=True).tail(10)
            fig = px.bar(imp, x='importance', y='feature', orientation='h', title='Top 10 Drivers of Churn')
            st.plotly_chart(fig, use_container_width=True)

with st.sidebar:
    st.markdown("### 📖 Quick Guide")
    st.markdown("""
    **Risk Levels:**
    - 🟢 **Low** (<30%): Stable customer
    - 🟡 **Medium** (30-50%): Needs attention  
    - 🔴 **High** (>50%): Act now
    
    **Top Risk Factors:**
    - Month-to-month contract
    - Low tenure (<12 months)
    - High monthly charges
    - Fiber optic internet
    - Electronic check payment
    - No tech support
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ Actions")
    if st.button("🔄 Retrain Model"):
        st.cache_resource.clear()
        st.rerun()
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()
    
    st.markdown("---")
    st.caption("Model: Logistic Regression | AUC: 0.66")