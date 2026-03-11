import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data as data
from torch.utils.data import DataLoader, TensorDataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Używane urządzenie: {device}")


df = pd.read_csv(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv",
    delimiter=";",
)
train = df.sample(frac=0.8, random_state=100)
test = df.drop(train.index)

train_features = train.values[:, :-1]
train_labels = train.values[:, -1]
test_features = test.values[:, :-1]
test_labels = test.values[:, -1]

mean = train_features.mean(axis=0)
std = train_features.std(axis=0)

train_features = (train_features - mean) / std
test_features = (test_features - mean) / std

train_dataset = TensorDataset(
    torch.tensor(train_features, dtype=torch.float32),
    torch.tensor(train_labels, dtype=torch.float32).unsqueeze(1),
)
test_dataset = TensorDataset(
    torch.tensor(test_features, dtype=torch.float32),
    torch.tensor(test_labels, dtype=torch.float32).unsqueeze(1),
)

train_loader = DataLoader(train_dataset, batch_size=48, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


class WineQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(11, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


model = WineQualityNet().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 200


print("\nRozpoczynam trenowanie głębokiej sieci 5-warstwowej (Regresja)...")
model.train()

for epoch in range(epochs):
    epoch_loss = 0.0
    correct_train = 0
    total_train = 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

        predicted = torch.round(outputs)
        total_train += targets.size(0)
        correct_train += (predicted == targets).sum().item()

    if (epoch + 1) % 10 == 0:
        avg_loss = epoch_loss / len(train_loader)
        train_accuracy = 100 * correct_train / total_train
        print(
            f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}, Accuracy: {train_accuracy:.2f}%"
        )

model.eval()
test_loss = 0.0
correct_test = 0
total_test = 0

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)
        test_loss += loss.item()

        predicted = torch.round(outputs)
        total_test += targets.size(0)
        correct_test += (predicted == targets).sum().item()

avg_test_loss = test_loss / len(test_loader)
test_accuracy = 100 * correct_test / total_test

print("\n" + "=" * 50)
print(f"Średni błąd kwadratowy (MSE) na zbiorze testowym: {avg_test_loss:.4f}")
print(
    f"Dokładność (Accuracy) po zaokrągleniu na teście:   {test_accuracy:.2f}%"
)
print("=" * 50 + "\n")

with torch.no_grad():
    sample_inputs, sample_targets = next(iter(test_loader))
    sample_inputs = sample_inputs.to(device)

    sample_preds = model(sample_inputs)

    print("Kilka pierwszych przykładów z testowego Batcha:")
    for i in range(5):
        przewidywana = sample_preds[i].item()
        zaokraglona = round(przewidywana)
        rzeczywista = sample_targets[i].item()
        trafione = "TAK" if zaokraglona == rzeczywista else "NIE"

        print(
            f"Przewidywana: {przewidywana:.2f} (zaokr. do {zaokraglona}) | Rzeczywista: {rzeczywista:.0f} | Trafienie: {trafione}"
        )
