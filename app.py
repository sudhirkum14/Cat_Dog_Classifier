import streamlit as st
import pickle
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐾",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stTitle {
        color: #FF6B35;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# Title and description
st.title("🐾 Cat vs Dog Classifier 🐾")
st.markdown("---")
st.markdown("""
    ### Welcome to the Cat vs Dog Image Classifier!
    Upload an image of a cat or dog, and our deep learning model will classify it for you.
""")

# Load model
@st.cache_resource
def load_model():
    try:
        model = pickle.load(open('model.pkl', 'rb'))
        return model
    except FileNotFoundError:
        st.error("Model file 'model.pkl' not found. Please train the model first.")
        return None

model = load_model()

if model is None:
    st.stop()

# Sidebar
st.sidebar.header("📁 Upload Options")
upload_option = st.sidebar.radio(
    "Choose upload method:",
    ["Upload Image", "Use Camera"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
    ### Model Information
    - **Architecture**: CNN (Convolutional Neural Network)
    - **Input Size**: 256x256 pixels
    - **Classes**: Cat (0) or Dog (1)
    - **Framework**: TensorFlow/Keras
""")

# Main content
col1, col2 = st.columns(2)

if upload_option == "Upload Image":
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Upload a JPG, PNG, or BMP image"
    )
    image_source = uploaded_file
else:
    picture = st.camera_input("Take a picture")
    image_source = picture

if image_source is not None:
    # Load and display the image
    image = Image.open(image_source)
    st.image(image, caption="Uploaded/Captured Image", use_column_width=True)
    
    # Preprocess the image
    img_array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    img_resized = cv2.resize(img_array, (256, 256))
    img_normalized = img_resized / 255.0
    img_input = np.expand_dims(img_normalized, axis=0)
    
    # Make prediction
    if st.button("🔍 Classify Image", key="classify_btn", use_container_width=True):
        with st.spinner("Analyzing image..."):
            prediction = model.predict(img_input, verbose=0)
            confidence = prediction[0][0]
        
        st.markdown("---")
        st.subheader("📊 Prediction Results")
        
        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            if confidence >= 0.5:
                st.success(f"🐕 **Dog** Detected!")
                st.metric("Confidence", f"{confidence * 100:.2f}%")
            else:
                st.success(f"🐱 **Cat** Detected!")
                st.metric("Confidence", f"{(1 - confidence) * 100:.2f}%")
        
        with col2:
            # Confidence visualization
            fig, ax = plt.subplots(figsize=(6, 4))
            labels = ['Dog', 'Cat']
            sizes = [confidence * 100, (1 - confidence) * 100]
            colors = ['#FF6B35', '#004E89']
            explode = (0.1, 0)
            
            ax.pie(sizes, explode=explode, labels=labels, colors=colors, 
                   autopct='%1.1f%%', shadow=True, startangle=90)
            ax.axis('equal')
            st.pyplot(fig)
        
        st.markdown("---")
        st.subheader("📈 Prediction Details")
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"🐕 **Dog Probability**: {confidence * 100:.2f}%")
        with col2:
            st.info(f"🐱 **Cat Probability**: {(1 - confidence) * 100:.2f}%")

else:
    st.info("📸 Please upload an image or take a picture to get started!")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center'>
        <p>Built with ❤️ using Streamlit | Cat vs Dog Classifier v1.0</p>
    </div>
""", unsafe_allow_html=True)
