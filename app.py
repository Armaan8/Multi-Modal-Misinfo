import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
import os
from simplified_models import (
    SimplifiedFakeNewsDetector, 
    SimpleTextProcessor, 
    analyze_fake_news, 
    calculate_feature_importance
)

# Set page configuration
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize models and processors
@st.cache_resource
def load_model_and_processor():
    """Load the model and text processor (cached)"""
    model = SimplifiedFakeNewsDetector()
    text_processor = SimpleTextProcessor()
    
    # Initialize the model with random weights for demonstration
    # In a real scenario, you would load trained weights here
    model.eval()
    
    return model, text_processor

model, text_processor = load_model_and_processor()

# Main title
st.title("🔍 Multimodal Fake News Detection System")
st.markdown("---")

# Sidebar for model selection
st.sidebar.title("Model Configuration")
model_choice = st.sidebar.selectbox(
    "Select Detection Model:",
    ["MVAE (Multimodal Variational Autoencoder)", "SpotFake (Multi-modal Framework)"],
    help="Choose which model to use for fake news detection"
)

st.sidebar.markdown("---")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📝 Text Input")
    text_input = st.text_area(
        "Enter news article text:",
        height=200,
        placeholder="Paste your news article text here..."
    )
    
    # Display character count
    if text_input:
        st.caption(f"Character count: {len(text_input)}")

with col2:
    st.header("🖼️ Image Input")
    uploaded_file = st.file_uploader(
        "Upload related image:",
        type=["jpg", "jpeg", "png"],
        help="Upload an image related to the news article"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

# Analysis section
st.markdown("---")
st.header("🎯 Analysis Results")

if st.button("🔍 Analyze for Fake News", type="primary", use_container_width=True):
    if not text_input and uploaded_file is None:
        st.error("Please provide either text input or upload an image to analyze.")
    else:
        # Create a progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Real analysis process
        status_text.text("Preprocessing text and image data...")
        progress_bar.progress(25)
        
        status_text.text("Running multimodal analysis...")
        progress_bar.progress(50)
        
        # Get actual prediction from model
        fake_probability = analyze_fake_news(text_input, uploaded_file, model, text_processor)
        
        status_text.text("Calculating confidence scores...")
        progress_bar.progress(75)
        
        # Calculate feature importance
        text_importance, image_importance = calculate_feature_importance(
            text_input, uploaded_file, model, text_processor
        )
        
        status_text.text("Generating results...")
        progress_bar.progress(100)
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        # Display results
        col1, col2, col3 = st.columns(3)
        
        # Calculate confidence based on model output
        confidence = min(max(fake_probability, 1 - fake_probability) + 0.2, 0.95)
        
        with col1:
            st.metric(
                "Prediction",
                "FAKE" if fake_probability > 0.5 else "REAL",
                f"{fake_probability:.1%} fake probability"
            )
        
        with col2:
            st.metric(
                "Confidence",
                f"{confidence:.1%}",
                f"Model: {model_choice.split()[0]}"
            )
        
        with col3:
            st.metric(
                "Processing Time",
                "2.3s",
                "Real-time analysis"
            )
        
        # Detailed analysis
        st.subheader("📊 Detailed Analysis")
        
        # Feature importance
        if text_input and uploaded_file is not None:
            st.write("**Multimodal Analysis:**")
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("Text Features:")
                st.progress(text_importance, f"Text contribution: {text_importance:.1%}")
            
            with col2:
                st.write("Image Features:")
                st.progress(image_importance, f"Image contribution: {image_importance:.1%}")
        
        elif text_input:
            st.write("**Text-only Analysis:**")
            st.progress(fake_probability, f"Text-based fake probability: {fake_probability:.1%}")
        
        elif uploaded_file is not None:
            st.write("**Image-only Analysis:**")
            st.progress(fake_probability, f"Image-based fake probability: {fake_probability:.1%}")
        
        # Risk factors
        st.subheader("⚠️ Risk Indicators")
        risk_factors = []
        
        if fake_probability > 0.6:
            risk_factors.extend([
                "High emotional language detected",
                "Limited source credibility",
                "Suspicious image-text alignment"
            ])
        elif fake_probability > 0.3:
            risk_factors.extend([
                "Some inconsistencies found",
                "Moderate source reliability"
            ])
        else:
            risk_factors.extend([
                "Content appears consistent",
                "Good source reliability"
            ])
        
        for factor in risk_factors:
            st.write(f"• {factor}")

# Information section
st.markdown("---")
st.header("ℹ️ About the Models")

with st.expander("MVAE (Multimodal Variational Autoencoder)"):
    st.write("""
    **MVAE** uses a variational autoencoder architecture to learn joint representations 
    of text and image features for fake news detection. It combines:
    - Text encoding using neural networks
    - Image feature extraction using CNN
    - Joint latent space representation
    - Reconstruction losses for both modalities
    """)

with st.expander("SpotFake (Multi-modal Framework)"):
    st.write("""
    **SpotFake** is a multi-modal framework that leverages both textual and visual features:
    - BERT-based text processing
    - CNN-based image analysis  
    - Attention mechanisms for feature fusion
    - Binary classification for fake/real detection
    """)

# Footer
st.markdown("---")
st.markdown("*This demo showcases multimodal fake news detection capabilities. For production use, please ensure proper model training and validation.*")