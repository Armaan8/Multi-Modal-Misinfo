# Overview

This is a multimodal fake news detection system that implements two research models: SpotFake and MVAE (Multimodal Variational Autoencoder). The system combines text and image analysis to detect fake news using deep learning approaches. It features a Streamlit web interface for interactive testing and evaluation of the models with real-world data.

**Current Status**: Fully functional Streamlit web application with integrated simplified ML models for real-time fake news detection.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Streamlit Web Interface**: Single-page application built with Streamlit providing an interactive interface for fake news detection
- **Model Selection**: User can choose between MVAE and SpotFake models through a sidebar interface
- **Input Processing**: Supports both text and image inputs for multimodal analysis

## Backend Architecture
- **PyTorch Framework**: Core deep learning framework for model implementation and training
- **Modular Design**: Separate modules for each model (MVAE_PyTorch/ and SpotFake_PyTorch/) allowing independent development and testing
- **Simplified Models**: Streamlined implementations in simplified_models.py for faster inference and demonstration

## Model Implementations

### MVAE (Multimodal Variational Autoencoder)
- **Text Encoder**: LSTM-based encoder with Word2Vec embeddings for text feature extraction
- **Visual Encoder**: CNN-based encoder for image feature extraction
- **Variational Component**: Implements VAE architecture for learning latent representations
- **Cross-Modal Learning**: Combines text and image features in a shared latent space

### SpotFake Framework
- **BERT Text Encoder**: Uses pre-trained BERT for advanced text understanding
- **ResNet Image Encoder**: Leverages pre-trained ResNet for visual feature extraction
- **Attention Mechanism**: Cross-attention module for better fusion of multimodal features
- **Fine-tuning Support**: Configurable fine-tuning of pre-trained components

## Data Processing Pipeline
- **Text Preprocessing**: Handles entity removal, error correction, and tokenization
- **Image Preprocessing**: Standard computer vision transformations (resize, normalize, tensor conversion)
- **Dataset Management**: Custom PyTorch Dataset classes for handling multimodal data
- **Batch Processing**: Efficient data loading with padding and batching for training

## Training Infrastructure
- **GPU Support**: Automatic detection and utilization of CUDA-enabled devices
- **Model Persistence**: Checkpoint saving and loading for trained models
- **Evaluation Metrics**: Comprehensive evaluation with accuracy, loss tracking
- **Tensorboard Integration**: Training visualization and monitoring

# External Dependencies

## Core ML Dependencies
- **PyTorch**: Primary deep learning framework with torchvision for computer vision
- **Transformers (Hugging Face)**: BERT model implementation and tokenization
- **Spacy**: Natural language processing and tokenization
- **Gensim**: Word2Vec embeddings for text representation

## Data Processing
- **Pandas**: Data manipulation and CSV handling
- **NumPy**: Numerical computations and array operations
- **PIL (Pillow)**: Image loading and basic image processing
- **Scikit-image**: Advanced image processing utilities

## Web Interface
- **Streamlit**: Web application framework for the user interface
- **Matplotlib/Seaborn**: Data visualization (implied for results display)

## Training and Optimization
- **AdamW Optimizer**: Advanced optimization algorithm from transformers library
- **Learning Rate Scheduling**: Warm-up and decay scheduling for training
- **TensorBoard**: Training monitoring and visualization

## Data Storage
- **CSV Files**: Primary data storage format for datasets
- **File System**: Local storage for images and model checkpoints
- **No Database**: Simple file-based data management approach

The system is designed to work with the AAAI gossip dataset structure, expecting CSV files with text labels and corresponding image directories for training and testing data.