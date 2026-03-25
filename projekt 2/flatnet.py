import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import torch.utils.data as data
import os
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight

# --- USTAWIENIA ZIARNA (REPRODUKOWALNOŚĆ) ---
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# ==============================================================
# 1. PRZYGOTOWANIE DANYCH TRENINGOWYCH
# ==============================================================
df = pd.read_csv("train_data.csv")

df["HeatingType"] = df["HeatingType"].map(
    {"individual_heating": 0, "central_heating": 1}
)
df["AptManageType"] = df["AptManageType"].map(
    {"management_in_trust": 0, "self_management": 1}
)

mapping_bus = {
    "0~5min": 0,
    "5min~10min": 1,
    "10min~15min": 2,
}
df["TimeToBusStop"] = df["TimeToBusStop"].map(mapping_bus)

mapping_subway = {
    "0~5min": 0,
    "0-5min": 0,
    "5min~10min": 1,
    "10min~15min": 2,
    "15min~20min": 3,
    "no_bus_stop_nearby": 4,
}
df["TimeToSubway"] = df["TimeToSubway"].map(mapping_subway)

df = pd.get_dummies(df, columns=["HallwayType", "SubwayStation"], dtype=int)

# --- MAPOWANIE KLAS (cheap, average, expensive) ---
treshholds = [0, 100000, 350000, float("inf")]
categories = [0, 1, 2]

df["SalePrice"] = pd.cut(
    df["SalePrice"], bins=treshholds, labels=categories, include_lowest=True
)
df["SalePrice"] = df["SalePrice"].astype(int)

# Zapisanie oczekiwanych kolumn przed podziałem (do użycia później w test_data)
expected_cols = df.drop(columns=["SalePrice"]).columns

X = df.drop(columns=["SalePrice"]).values
y = df["SalePrice"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=67
)

# Skalowanie danych
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

train_dataset = data.TensorDataset(
    torch.FloatTensor(X_train), torch.LongTensor(y_train)
)
test_dataset = data.TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))

train_loader = data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = data.DataLoader(test_dataset, batch_size=64, shuffle=False)


# ==============================================================
# 2. BUDOWA MODELU I USTAWIENIA
# ==============================================================
class FlatNet(nn.Module):
    def __init__(self, input_dim):
        super(FlatNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        return self.net(x)


model = FlatNet(input_dim=X.shape[1])

# Balansowanie klas
class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
weights_tensor = torch.FloatTensor(class_weights)
loss_fn = nn.CrossEntropyLoss(weight=weights_tensor)

opt = optim.Adam(model.parameters(), lr=0.001)

# ==============================================================
# 3. TRENING MODELU
# ==============================================================
max_epochs = 300
test_freq = 10

print("Rozpoczynam trening i ewaluację...")

for epoch in range(max_epochs):
    model.train()
    running_loss = 0.0
    total_samples = 0
    all_train_labels = []
    all_train_preds = []

    for batch in train_loader:
        inputs, labels = batch
        opt.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        opt.step()

        _, predicted_classes = torch.max(outputs, dim=1)
        total_samples += labels.size(0)
        running_loss += loss.item() * inputs.size(0)
        all_train_preds.extend(predicted_classes.tolist())
        all_train_labels.extend(labels.tolist())

    train_epoch_loss = running_loss / total_samples
    train_epoch_acc = balanced_accuracy_score(all_train_labels, all_train_preds) * 100

    # FAZA TESTOWANIA (Tylko co 10 epok, na początku i na końcu)
    if (epoch + 1) % test_freq == 0 or epoch == 0 or epoch == max_epochs - 1:
        model.eval()
        test_running_loss = 0.0
        test_total_samples = 0
        all_test_preds = []
        all_test_labels = []

        with torch.no_grad():
            for batch in test_loader:
                inputs, labels = batch
                outputs = model(inputs)
                loss = loss_fn(outputs, labels)

                _, predicted_classes = torch.max(outputs, dim=1)
                test_total_samples += labels.size(0)
                test_running_loss += loss.item() * inputs.size(0)
                all_test_preds.extend(predicted_classes.tolist())
                all_test_labels.extend(labels.tolist())

        test_epoch_loss = test_running_loss / test_total_samples
        test_epoch_acc = balanced_accuracy_score(all_test_labels, all_test_preds) * 100

        # Zapisz końcowy wynik do późniejszego wyświetlenia
        if epoch == max_epochs - 1:
            final_train_acc = train_epoch_acc
            final_test_acc = test_epoch_acc

        # DOKŁADNOŚĆ DLA KAŻDEJ KLASY
        class_accuracies = []
        for i in range(3):
            class_mask = np.array(all_test_labels) == i
            if class_mask.sum() > 0:
                class_acc = (
                    (np.array(all_test_preds)[class_mask] == i).sum()
                    / class_mask.sum()
                    * 100
                )
            else:
                class_acc = float("nan")
            class_accuracies.append(class_acc)

        print(
            f"Epoch [{epoch + 1}/{max_epochs}] | Train Loss: {train_epoch_loss:.4f}, Train Balanced Acc: {train_epoch_acc:.2f}% | Test Loss: {test_epoch_loss:.4f}, Test Balanced Acc: {test_epoch_acc:.2f}%"
        )
        print(
            f"  Dokładność klas: cheap: {class_accuracies[0]:.2f}%, average: {class_accuracies[1]:.2f}%, expensive: {class_accuracies[2]:.2f}%"
        )
        print("  " + "-" * 50)

print("-" * 50)
print("Trening zakończony!")
print(
    f"Końcowe Train Balanced Acc: {final_train_acc:.2f}% | Końcowe Test Balanced Acc: {final_test_acc:.2f}%"
)

# ==============================================================
# 4. KOŃCOWA PREDYKCJA NA WŁAŚCIWYM ZBIORZE test_data.csv
# ==============================================================
print("Generowanie predykcji dla test_data.csv...")

df_test = pd.read_csv("test_data.csv")

df_test["HeatingType"] = df_test["HeatingType"].map(
    {"individual_heating": 0, "central_heating": 1}
)
df_test["AptManageType"] = df_test["AptManageType"].map(
    {"management_in_trust": 0, "self_management": 1}
)
df_test["TimeToBusStop"] = df_test["TimeToBusStop"].map(mapping_bus)
df_test["TimeToSubway"] = df_test["TimeToSubway"].map(mapping_subway)

df_test = pd.get_dummies(df_test, columns=["HallwayType", "SubwayStation"], dtype=int)


for col in expected_cols:
    if col not in df_test.columns:
        df_test[col] = 0
df_test = df_test[expected_cols]

# KRYTYCZNA POPRAWKA: Przeskalowanie danych testowych tym samym scalerem co dane treningowe!
X_final_test_scaled = scaler.transform(df_test.values)
X_final_test = torch.FloatTensor(X_final_test_scaled)

# Właściwa predykcja modelem
model.eval()
with torch.no_grad():
    outputs = model(X_final_test)
    _, final_predictions = torch.max(outputs, dim=1)

# Ostateczny zapis do pliku pred.csv (jedna kolumna, bez nagłówka, same inty)
pred_df = pd.DataFrame(final_predictions.numpy())
pred_df.to_csv("pred.csv", index=False, header=False)
print("Sukces! Zapisano pred.csv!")
