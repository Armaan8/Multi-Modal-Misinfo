import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import re
import string

class SimplifiedTextEncoder(nn.Module):
    """Simplified text encoder without BERT dependency"""
    
    def __init__(self, vocab_size=10000, embedding_dim=128, hidden_dim=256, output_dim=64):
        super(SimplifiedTextEncoder, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)
        lstm_out, (hidden, _) = self.lstm(embedded)
        
        # Use the last hidden state
        # hidden shape: (2, batch_size, hidden_dim) for bidirectional
        hidden = torch.cat([hidden[0], hidden[1]], dim=1)  # concatenate forward and backward
        
        output = self.fc(self.dropout(hidden))
        return output

class SimplifiedImageEncoder(nn.Module):
    """Simplified image encoder using pretrained ResNet"""
    
    def __init__(self, output_dim=64):
        super(SimplifiedImageEncoder, self).__init__()
        
        # Use pretrained ResNet18 for faster processing
        resnet = models.resnet18(pretrained=True)
        # Remove the final classification layer
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        
        # Add custom classification layers
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, output_dim)
        )
        
        # Freeze some layers for faster training
        for param in self.features[:6].parameters():
            param.requires_grad = False
    
    def forward(self, x):
        features = self.features(x)
        features = features.view(features.size(0), -1)  # flatten
        output = self.fc(features)
        return output

class SimplifiedFakeNewsDetector(nn.Module):
    """Simplified multimodal fake news detector"""
    
    def __init__(self, text_dim=64, image_dim=64, fusion_dim=128):
        super(SimplifiedFakeNewsDetector, self).__init__()
        
        self.text_encoder = SimplifiedTextEncoder(output_dim=text_dim)
        self.image_encoder = SimplifiedImageEncoder(output_dim=image_dim)
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(text_dim + image_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, text_input, image_input):
        text_features = self.text_encoder(text_input)
        image_features = self.image_encoder(image_input)
        
        # Concatenate features
        combined_features = torch.cat([text_features, image_features], dim=1)
        
        # Predict fake probability
        fake_prob = self.fusion(combined_features)
        
        return fake_prob

class SimpleTextProcessor:
    """Simple text processor without external dependencies"""
    
    def __init__(self, max_vocab_size=10000, max_seq_len=200):
        self.max_vocab_size = max_vocab_size
        self.max_seq_len = max_seq_len
        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        self.word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx_to_word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_built = False
    
    def clean_text(self, text):
        """Basic text cleaning"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'[@#]\w+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove punctuation except periods and commas
        text = re.sub(r'[^\w\s.,]', '', text)
        
        return text
    
    def build_vocab_from_texts(self, texts):
        """Build vocabulary from a list of texts"""
        word_freq = {}
        
        for text in texts:
            clean_text = self.clean_text(text)
            words = clean_text.split()
            
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency and keep most common words
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        idx = 2  # Start after <PAD> and <UNK>
        for word, freq in sorted_words[:self.max_vocab_size - 2]:
            if freq > 1:  # Only include words that appear more than once
                self.word_to_idx[word] = idx
                self.idx_to_word[idx] = word
                self.vocab[word] = idx
                idx += 1
        
        self.vocab_built = True
    
    def text_to_sequence(self, text):
        """Convert text to sequence of integers"""
        if not self.vocab_built:
            # Build a basic vocabulary from common words
            common_words = ['the', 'a', 'an', 'is', 'are', 'was', 'were', 'have', 'has', 'had',
                          'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
                          'news', 'report', 'said', 'says', 'according', 'sources', 'breaking',
                          'update', 'official', 'statement', 'confirmed', 'denied', 'fake', 'real',
                          'true', 'false', 'story', 'article', 'media', 'journalist', 'government']
            
            idx = 2
            for word in common_words:
                if word not in self.word_to_idx:
                    self.word_to_idx[word] = idx
                    self.idx_to_word[idx] = word
                    self.vocab[word] = idx
                    idx += 1
            self.vocab_built = True
        
        clean_text = self.clean_text(text)
        words = clean_text.split()
        
        # Convert words to indices
        sequence = []
        for word in words[:self.max_seq_len]:
            idx = self.word_to_idx.get(word, 1)  # 1 is <UNK>
            sequence.append(idx)
        
        # Pad sequence
        while len(sequence) < self.max_seq_len:
            sequence.append(0)  # 0 is <PAD>
        
        return torch.tensor(sequence[:self.max_seq_len], dtype=torch.long)

def get_image_transform():
    """Get image transformation pipeline"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def analyze_fake_news(text, image, model, text_processor):
    """Analyze text and image for fake news detection"""
    
    model.eval()
    with torch.no_grad():
        # Process text
        if text and text.strip():
            text_tensor = text_processor.text_to_sequence(text).unsqueeze(0)
        else:
            # Create dummy text input if no text provided
            text_tensor = torch.zeros(1, text_processor.max_seq_len, dtype=torch.long)
        
        # Process image
        if image is not None:
            if isinstance(image, Image.Image):
                transform = get_image_transform()
                image_tensor = transform(image).unsqueeze(0)
            else:
                # Create dummy image input
                image_tensor = torch.randn(1, 3, 224, 224)
        else:
            # Create dummy image input if no image provided
            image_tensor = torch.randn(1, 3, 224, 224)
        
        # Get prediction
        fake_prob = model(text_tensor, image_tensor)
        
        return fake_prob.item()

def calculate_feature_importance(text, image, model, text_processor):
    """Calculate simple feature importance scores"""
    
    # Get baseline prediction
    baseline_prob = analyze_fake_news(text, image, model, text_processor)
    
    text_importance = 0.5  # Default
    image_importance = 0.5  # Default
    
    if text and text.strip():
        # Text-only prediction
        text_only_prob = analyze_fake_news(text, None, model, text_processor)
        text_importance = abs(baseline_prob - text_only_prob) + 0.1
    
    if image is not None:
        # Image-only prediction  
        image_only_prob = analyze_fake_news("", image, model, text_processor)
        image_importance = abs(baseline_prob - image_only_prob) + 0.1
    
    # Normalize
    total = text_importance + image_importance
    text_importance /= total
    image_importance /= total
    
    return text_importance, image_importance