import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


# Load Shakespeare dataset from Hugging Face
dataset = load_dataset("tiny_shakespeare", trust_remote_code=True)["train"]


# Load and Preprocess the Dataset
# Tokenizer setup
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # Ensure proper padding

def tokenize_data(data, seq_length=5):
    tokens = tokenizer.encode(data["text"], add_special_tokens=True)
    input_seqs = []
    target_seqs = []
    for i in range(len(tokens) - seq_length):
        input_seqs.append(tokens[i:i + seq_length])
        target_seqs.append(tokens[i + seq_length])
    return input_seqs, target_seqs

all_inputs, all_targets = [], []
for entry in dataset:
    inputs, targets = tokenize_data(entry)
    all_inputs.extend(inputs)
    all_targets.extend(targets)

# Convert to PyTorch tensors
all_inputs = torch.tensor(all_inputs, dtype=torch.long)
all_targets = torch.tensor(all_targets, dtype=torch.long)

# Split into train (80%) and test (20%)
split = int(0.8 * len(all_inputs))
train_inputs, test_inputs = all_inputs[:split], all_inputs[split:]
train_targets, test_targets = all_targets[:split], all_targets[split:]

# Dataset class
class ShakespeareDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets
    def __len__(self):
        return len(self.inputs)
    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

batch_size = 32
train_loader = DataLoader(ShakespeareDataset(train_inputs, train_targets), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(ShakespeareDataset(test_inputs, test_targets), batch_size=batch_size)

# Implement the Vanilla RNN Model
class VanillaRNN(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super(VanillaRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.RNN(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

vocab_size = tokenizer.vocab_size
embed_size = 128
hidden_size = 256
model = VanillaRNN(vocab_size, embed_size, hidden_size)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_model(model, train_loader, epochs=10):
    model.train()
    losses = []
    for epoch in range(epochs):
        total_loss = 0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}, Loss: {avg_loss}")
    return losses

losses = train_model(model, train_loader)

#  Train the Model and Monitor Performance
# Plot Loss Curve
plt.plot(range(1, len(losses) + 1), losses)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.show()

# Save the trained model
torch.save(model.state_dict(), "vanilla_rnn.pth")

# Generate Text Predictions
def generate_text(model, seed_text, num_words=10):
    model.eval()
    words = tokenizer.encode(seed_text, add_special_tokens=True)
    for _ in range(num_words):
        input_tensor = torch.tensor([words[-5:]], dtype=torch.long)
        output = model(input_tensor)
        next_word = torch.argmax(output, dim=1).item()
        words.append(next_word)
    return tokenizer.decode(words)

seed_text = "To be or not to"
generated_text = generate_text(model, seed_text)
print("Generated Text:", generated_text)

#  Evaluate Model Performance
def compute_perplexity(model, test_loader):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
    avg_loss = total_loss / len(test_loader)
    perplexity = torch.exp(torch.tensor(avg_loss))
    return perplexity.item()

perplexity = compute_perplexity(model, test_loader)
print("Perplexity:", perplexity)

# Word-level accuracy
def compute_accuracy(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs)
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == targets).sum().item()
            total += targets.size(0)
    return correct / total

accuracy = compute_accuracy(model, test_loader)
print("Word-Level Accuracy:", accuracy)

#  Ablation Studies
# Using pre-trained embeddings
def load_pretrained_embeddings(model, embedding_matrix):
    model.embedding.weight.data.copy_(torch.tensor(embedding_matrix))
    model.embedding.weight.requires_grad = False  # Freeze embeddings

#  for comparison with learned embeddings
print("Comparing Random vs Learned Embeddings")
print(f"Random Embeddings: Accuracy={accuracy}, Perplexity={perplexity}")

# Confusion Matrix
all_preds = []
all_targets = []
with torch.no_grad():
    for inputs, targets in test_loader:
        outputs = model(inputs)
        predictions = torch.argmax(outputs, dim=1)
        all_preds.extend(predictions.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
conf_matrix = confusion_matrix(all_targets, all_preds)
print("Confusion Matrix:")
print(conf_matrix)
