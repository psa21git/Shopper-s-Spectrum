import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# --- Page Config ---
st.set_page_config(page_title="Retail Analytics Dashboard", layout="wide")

# --- 1. Load Data and Models (Cached for Performance) ---
@st.cache_resource
def load_model():
    # Load the machine learning model and scaler
    data = joblib.load('rfm_model.pkl')
    return data['model'], data['scaler']

@st.cache_data
def load_data():
    # Load the transactions data
    df = pd.read_csv('cleaned_data.csv') 
    return df

# Load them now
kmeans_model, scaler = load_model()
df = load_data()

# --- 2. Sidebar Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Clustering", "Recommendation"])

# --- PAGE: HOME ---
if page == "Home":
    st.title("🛒 E-Commerce Analytics Dashboard")
    st.write("""
    Welcome to the Retail Analytics System. Use the sidebar to navigate:
    * **Clustering:** Predict customer segments (VIP, Loyal, At-Risk, etc.) based on purchasing behavior.
    * **Recommendation:** Get AI-powered product suggestions based on item similarity.
    """)
    # st.image("", caption="Data Science in Retail", use_column_width=True)

# --- PAGE: CLUSTERING (Customer Segmentation) ---
elif page == "Clustering":
    st.header("👥 Customer Segmentation (3 Clusters)")
    st.write("Enter customer details to predict their segment.")

    # Input form
    # Default values are set to averages to make testing easier
    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30)
    frequency = st.number_input("Frequency (number of purchases)", min_value=0, value=5)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=500.0)

    if st.button("Predict Segment"):
        # 1. Prepare input (Log transform + Scale)
        input_data = pd.DataFrame({
            'Recency': [recency], 
            'Frequency': [frequency], 
            'Monetary': [monetary]
        })
        
        # Log transform (handling zeros with +1) to match training
        input_log = np.log(input_data + 1)
        
        # Scale inputs using the loaded scaler
        input_scaled = scaler.transform(input_log)
        
        # 2. Predict
        cluster_id = kmeans_model.predict(input_scaled)[0]
        
        # 3. Map Cluster ID to Label
        # ⚠️ UPDATE THIS DICTIONARY BASED ON YOUR NOTEBOOK RESULTS ⚠️
        # Example: If Cluster 2 had the highest Monetary mean in your notebook, set 2: "High-Value"
        cluster_map = {
            0: "Occasional / Low-Value",  # Replace with your actual Low Value ID
            1: "Regular / Loyal",         # Replace with your actual Mid Value ID
            2: "VIP / High-Value"         # Replace with your actual High Value ID
        }
        
        segment_label = cluster_map.get(cluster_id, f"Cluster {cluster_id}")
        
        # 4. Display Result with Color Logic
        if "VIP" in segment_label:
            st.success(f"🌟 This customer belongs to: **{segment_label}**")
        elif "Regular" in segment_label:
            st.info(f"🔹 This customer belongs to: **{segment_label}**")
        else:
            st.warning(f"⚠️ This customer belongs to: **{segment_label}**")

# --- PAGE: RECOMMENDATION (Collaborative Filtering) ---
elif page == "Recommendation":
    st.header("🛍️ Product Recommender")
    st.write("Enter a product name to find similar items often bought together.")

    # --- Backend: Create Similarity Matrix ---
    # We do this only once per session using cache
    @st.cache_data
    def get_similarity_matrix(dataframe):
        # 1. Create User-Item Matrix (Rows: Customers, Cols: Products)
        # Limiting to top 1000 products for speed if dataset is huge
        top_products = dataframe['Description'].value_counts().head(1000).index
        df_filtered = dataframe[dataframe['Description'].isin(top_products)]
        
        user_item_matrix = df_filtered.pivot_table(
            index='CustomerID', 
            columns='Description', 
            values='Quantity'
        ).fillna(0)
        
        # 2. Compute Cosine Similarity (Item-Item)
        # Transpose so rows are Products
        item_item_sim = cosine_similarity(user_item_matrix.T)
        
        # Convert to DataFrame for easy lookup
        similarity_df = pd.DataFrame(item_item_sim, index=user_item_matrix.columns, columns=user_item_matrix.columns)
        return similarity_df

    # Load matrix (this might take a few seconds on first load)
    with st.spinner("Training Recommendation Engine..."):
        sim_matrix = get_similarity_matrix(df)

    # --- Frontend: Recommendation Logic ---
    # Dropdown for product selection (safer than text input)
    all_products = sorted(sim_matrix.index.tolist())
    selected_product = st.selectbox("Select a Product:", all_products)

    if st.button("Recommend"):
        if selected_product in sim_matrix.columns:
            # Get similarity scores for the selected product
            similar_scores = sim_matrix[selected_product].sort_values(ascending=False)
            
            # Get top 5 (excluding the product itself)
            top_5 = similar_scores.iloc[1:6]
            
            st.subheader("Recommended Products:")
            for product, score in top_5.items():
                st.write(f"🔹 **{product.strip()}** (Similarity: {score*100:.2f}%)")
        else:
            st.error("Product not found in the database.")