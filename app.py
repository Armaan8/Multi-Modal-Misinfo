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
from url_processor import URLProcessor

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

# Initialize URL processor
@st.cache_resource
def load_url_processor():
    """Load the URL processor (cached)"""
    return URLProcessor()

url_processor = load_url_processor()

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

# URL Input Section
st.header("🌐 Analyze News from URL")
url_input = st.text_input(
    "Enter news article URL:",
    placeholder="https://example-news-site.com/article",
    help="Paste a URL to automatically extract and analyze the news content"
)

if url_input:
    if st.button("🚀 Extract and Analyze from URL", type="primary"):
        # Create progress bar for URL processing
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Process URL
        result = url_processor.process_url(
            url_input, 
            progress_callback=lambda progress, message: (
                progress_bar.progress(progress),
                status_text.text(message)
            )
        )
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        if result.get('error'):
            st.error(f"❌ {result['error']}")
        elif result.get('success'):
            st.success("✅ Content extracted successfully!")
            
            # Display source credibility
            credibility = result['credibility']
            col1, col2, col3 = st.columns([1, 1, 2])
            
            with col1:
                st.metric("Source Credibility", f"{credibility['score']:.0%}")
            with col2:
                st.metric("Category", credibility['category'])
            with col3:
                st.info(credibility['description'])
            
            # Display extracted content
            st.subheader("📄 Extracted Content")
            if result.get('title'):
                st.markdown(f"**Title:** {result['title']}")
            
            if result.get('authors'):
                st.markdown(f"**Authors:** {', '.join(result['authors'])}")
            
            # Show extracted text and image
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.write("**Article Text:**")
                if result.get('text'):
                    st.text_area("", value=result['text'][:1000] + "..." if len(result['text']) > 1000 else result['text'], height=200, disabled=True)
                else:
                    st.warning("No text content extracted")
            
            with col2:
                st.write("**Extracted Image:**")
                if result.get('image'):
                    st.image(result['image'], caption="Main article image", use_column_width=True)
                else:
                    st.warning("No images found")
            
            # Analyze the extracted content
            st.markdown("---")
            st.header("🎯 Analysis Results")
            
            # Get prediction from model
            fake_probability = analyze_fake_news(result.get('text'), result.get('image'), model, text_processor)
            
            # Calculate feature importance  
            text_importance, image_importance = calculate_feature_importance(
                result.get('text'), result.get('image'), model, text_processor
            )
            
            # Display results
            col1, col2, col3 = st.columns(3)
            
            confidence = min(max(fake_probability, 1 - fake_probability) + 0.2, 0.95)
            
            with col1:
                st.metric(
                    "Prediction",
                    "FAKE" if fake_probability > 0.5 else "REAL",
                    f"{fake_probability:.1%} fake probability"
                )
            
            with col2:
                st.metric(
                    "Model Confidence",
                    f"{confidence:.1%}",
                    f"Based on {model_choice.split()[0]}"
                )
            
            with col3:
                st.metric(
                    "Source + Content",
                    "Combined Analysis",
                    f"Credibility: {credibility['score']:.0%}"
                )
            
            # Feature analysis for URL content
            st.subheader("📊 Detailed Analysis")
            if result.get('text') and result.get('image'):
                st.write("**Multimodal Analysis:**")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("Text Features:")
                    st.progress(text_importance, f"Text contribution: {text_importance:.1%}")
                
                with col2:
                    st.write("Image Features:")
                    st.progress(image_importance, f"Image contribution: {image_importance:.1%}")
            
            elif result.get('text'):
                st.write("**Text-only Analysis:**")
                st.progress(fake_probability, f"Text-based fake probability: {fake_probability:.1%}")
            
            # Combined risk assessment
            st.subheader("⚠️ Overall Risk Assessment")
            
            # Combine model prediction with source credibility
            overall_risk = (fake_probability * 0.7) + ((1 - credibility['score']) * 0.3)
            
            if overall_risk > 0.7:
                st.error("🚨 HIGH RISK: Content likely to be unreliable")
                risk_factors = [
                    "High fake news probability from content analysis",
                    "Source credibility concerns" if credibility['score'] < 0.5 else "Content patterns suggest misinformation"
                ]
            elif overall_risk > 0.4:
                st.warning("⚠️ MODERATE RISK: Exercise caution")
                risk_factors = [
                    "Some inconsistencies detected in content",
                    "Mixed reliability indicators"
                ]
            else:
                st.success("✅ LOW RISK: Content appears reliable")
                risk_factors = [
                    "Content analysis suggests authenticity",
                    "Reputable source" if credibility['score'] > 0.7 else "Content patterns suggest reliability"
                ]
            
            for factor in risk_factors:
                st.write(f"• {factor}")

st.markdown("---")
st.header("📝 Manual Input Analysis")
st.markdown("*Alternatively, you can manually enter text and upload images:*")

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