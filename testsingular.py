import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import joblib
import os
import argparse

"""
================================================================================
Universal GO Term Prediction Script
================================================================================
This script loads the three trained models (BP, MF, and CC) and uses them
to predict a comprehensive set of Gene Ontology terms for a given protein sequence.

Instructions:
1. Place this script in the same directory as your saved model files:
   - pytorch_go_model_BP.pth, pytorch_go_model_MF.pth, pytorch_go_model_CC.pth
   - pytorch_go_mlb_BP.pkl, pytorch_go_mlb_MF.pkl, pytorch_go_mlb_CC.pkl
2. Run from the command line:
   python predict_protein_function.py "YOUR_AMINO_ACID_SEQUENCE_HERE"
   (Make sure to enclose the sequence in quotes)
================================================================================
"""

# --- Configuration (Must match the training script for the 1D Conv model) ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model hyperparameters must be identical to the trained models
MAX_SEQUENCE_LENGTH = 1024
EMBEDDING_DIM = 128
VOCAB_SIZE = 21
CNN_FILTERS = 128
CNN_KERNEL_SIZE = 8
HIDDEN_DIM = 512
DROPOUT_RATE = 0.5

# --- Redefine Model Architecture (1D Conv + Attention) ---
# This must be the EXACT same class definition used for training.

class Attention(nn.Module):
    def __init__(self, feature_dim):
        super(Attention, self).__init__()
        self.attention_weights = nn.Linear(feature_dim, 1)

    def forward(self, x):
        scores = self.attention_weights(x)
        attention_distribution = F.softmax(scores, dim=1)
        context_vector = torch.sum(attention_distribution * x, dim=1)
        return context_vector

class ProteinGOPredictor(nn.Module):
    def __init__(self, vocab_size, embedding_dim, cnn_filters, kernel_size, hidden_dim, num_classes, dropout_rate):
        super(ProteinGOPredictor, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1d = nn.Conv1d(
            in_channels=embedding_dim,
            out_channels=cnn_filters,
            kernel_size=kernel_size,
            padding='same'
        )
        self.attention = Attention(cnn_filters)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(cnn_filters, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        x = F.relu(self.conv1d(x))
        x = x.permute(0, 2, 1)
        context_vector = self.attention(x)
        x = self.dropout(context_vector)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# --- Preprocessing Functions ---

amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
aa_to_int = {aa: i + 1 for i, aa in enumerate(amino_acids)}
aa_to_int['X'] = 0 # Padding/Unknown

def encode_sequence(seq):
    seq = seq.upper()[:MAX_SEQUENCE_LENGTH]
    return [aa_to_int.get(aa, 0) for aa in seq]

def pad_sequence_manual(seq, max_len):
    return seq + [0] * (max_len - len(seq))

# --- Main Inference Pipeline ---

def predict_full_profile(sequence: str, threshold: float = 0.5):
    """
    Loads all three models and predicts the full GO profile for a sequence.
    """
    print(f"Using device: {DEVICE}")
    print("="*40)
    
    # Preprocess the input sequence once
    encoded_seq = encode_sequence(sequence)
    padded_seq = pad_sequence_manual(encoded_seq, MAX_SEQUENCE_LENGTH)
    input_tensor = torch.LongTensor([padded_seq]).to(DEVICE)
    
    # Store all concatenated results
    full_go_profile = {}

    # --- Loop through each GO category to get predictions ---
    for category in ['BP', 'MF', 'CC']:
        print(f"--- Loading and predicting for: {category} ---")
        
        model_path = f'pytorch_go_model_{category}.pth'
        mlb_path = f'pytorch_go_mlb_{category}.pkl'

        # Check if model files exist
        if not os.path.exists(model_path) or not os.path.exists(mlb_path):
            print(f"Warning: Model files for '{category}' not found. Skipping.")
            full_go_profile[category] = ["Model files not found"]
            continue

        # 1. Load the binarizer for this category
        mlb = joblib.load(mlb_path)
        num_classes = len(mlb.classes_)
        
        # 2. Initialize model architecture with the correct number of classes
        model = ProteinGOPredictor(
            vocab_size=VOCAB_SIZE, embedding_dim=EMBEDDING_DIM,
            cnn_filters=CNN_FILTERS, kernel_size=CNN_KERNEL_SIZE,
            hidden_dim=HIDDEN_DIM, num_classes=num_classes,
            dropout_rate=DROPOUT_RATE
        ).to(DEVICE)
        
        # 3. Load the trained weights and set to evaluation mode
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        
        # 4. Make prediction with this model
        with torch.no_grad():
            logits = model(input_tensor)
            probabilities = torch.sigmoid(logits)
            
        # 5. Decode predictions and store them
        predicted_indices = (probabilities > threshold).cpu().numpy().astype(int)
        predicted_go_terms = mlb.inverse_transform(predicted_indices)[0]
        full_go_profile[category] = list(predicted_go_terms)
        print(f"Found {len(predicted_go_terms)} GO term(s) for {category}.")

    return full_go_profile

def main():
    parser = argparse.ArgumentParser(description="Predict Gene Ontology terms for a protein sequence using three specialized models.")
    parser.add_argument("sequence", type=str, help="The amino acid sequence of the protein (enclose in quotes).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for classification (default: 0.5).")
    args = parser.parse_args()

    # --- Example sequence: Human p53 protein (tumor suppressor) ---
    # To test, you can use this if you don't provide one:
    # "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"

    print(f"Input Sequence: {args.sequence[:60]}...")
    
    # Get the full profile
    profile = predict_full_profile(args.sequence, args.threshold)
    
    print("\n================================================")
    print("      COMPLETE PREDICTED GO PROFILE")
    print("================================================")
    
    total_terms = 0
    for category, terms in profile.items():
        print(f"\n[{category}] Biological Process:" if category == 'BP' else f"[{category}] Molecular Function:" if category == 'MF' else f"[{category}] Cellular Component:")
        if terms:
            for term in terms:
                print(f"  - {term}")
            total_terms += len(terms)
        else:
            print("  - None predicted above threshold.")
            
    print("\n------------------------------------------------")
    print(f"Total GO terms predicted: {total_terms}")
    print("================================================")


if __name__ == '__main__':
    main()
