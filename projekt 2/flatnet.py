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
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)  # multi-GPU
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

df = pd.read_csv("train_data.csv")

# unikalne = flat_data["HallwayType"].unique()
# print("HallwayType:" + unikalne)

# unikalne2 = flat_data["HeatingType"].unique()
# print("HeatingType:" + unikalne2) +

# unikalne3 = flat_data["AptManageType"].unique()
# print("HAptManageType:" + unikalne3) +

# unikalne5 = flat_data["TimeToBusStop"].unique()
# print("TimeToBusStop:" + unikalne5) +

# unikalne6 = flat_data["TimeToSubway"].unique()
# print("TimeToSubway:" + unikalne6) +

# unikalne7 = flat_data["SubwayStation"].unique()
# print("SubwayStation:" + unikalne7)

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

treshholds = [0, 100000, 350000, float("inf")]
categories = [0, 1, 2]

df["SalePrice"] = pd.cut(
    df["SalePrice"], bins=treshholds, labels=categories, include_lowest=True
)

# Najpierw upewnij się, że rzutujesz kategorie na int
df["SalePrice"] = df["SalePrice"].astype(int)

# Rozdzielamy cechy (X) i etykiety (y)
X = df.drop(columns=["SalePrice"]).values
y = df["SalePrice"].values

# --- NOWE: Podział na zbiór treningowy (80%) i testowy (20%) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=67
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

train_dataset = data.TensorDataset(
    torch.FloatTensor(X_train), torch.LongTensor(y_train)
)
test_dataset = data.TensorDataset(
    torch.FloatTensor(X_test), torch.LongTensor(y_test)
)

train_loader = data.DataLoader(train_dataset, batch_size=256, shuffle=True)
test_loader = data.DataLoader(test_dataset, batch_size=256, shuffle=False)


class FlatNet(nn.Module):
    def __init__(self, input_dim):  # Dodaj argument dla dynamicznego wejścia!
        super(FlatNet, self).__init__()
        # self.lin1 = nn.Linear(input_dim, 128)
        # self.act1 = nn.ReLU()
        # self.lin2 = nn.Linear(128, 32)
        # self.act2 = nn.ReLU()
        # self.lin3 = nn.Linear(32, 3)  
        self.lin1 = nn.Linear(input_dim, 256)
        self.act1 = nn.ReLU()
        self.lin2 = nn.Linear(256, 128)
        self.act2 = nn.ReLU()
        self.lin3 = nn.Linear(128, 64) 
        self.act3 = nn.ReLU()
        self.lin4 = nn.Linear(64, 3)  

    def forward(self, x):
        x = self.act1(self.lin1(x))
        x = self.act2(self.lin2(x))
        x = self.act3(self.lin3(x))
        x = self.lin4(x)
        return x


# Przy inicjalizacji podajemy rzeczywistą liczbę kolumn w X
model = FlatNet(input_dim=X.shape[1])

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
weights_tensor = torch.FloatTensor(class_weights)
loss_fn = nn.CrossEntropyLoss(weight=weights_tensor)

# loss_fn = nn.CrossEntropyLoss()
print(model)

opt = optim.Adam(model.parameters(), lr=0.001)

loss_arr = []
accuracy_arr = []
test_loss_arr = []
test_accuracy_arr = []
test_epochs = (
    []
)

max_epochs = 300
test_freq = 10  

print("Rozpoczynam trening i ewaluację...")

for epoch in range(max_epochs):

    # ========================
    # 1. FAZA TRENINGU (Co epokę)
    # ========================
    model.train()
    running_loss = 0.0
    correct_predictions = 0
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
        correct_predictions += (predicted_classes == labels).sum().item()
        total_samples += labels.size(0)
        running_loss += loss.item() * inputs.size(0)
        all_train_preds.extend(predicted_classes.tolist())
        all_train_labels.extend(labels.tolist())

    train_epoch_loss = running_loss / total_samples
    train_epoch_acc = balanced_accuracy_score(all_train_labels, all_train_preds) * 100
    
    # liczymy to i nie korzystamy z tego imo usunąć
    # loss_arr.append(train_epoch_loss)
    accuracy_arr.append(train_epoch_acc) #wywaliłbym to, i napisał by wyświetlać ostatnią wartość dokładości

    # ========================
    # 2. FAZA TESTOWANIA (Tylko co 10 epok, na początku i na końcu)
    # ========================
    if (epoch + 1) % test_freq == 0 or epoch == 0 or epoch == max_epochs - 1:
        model.eval()
        test_running_loss = 0.0
        test_correct_predictions = 0
        test_total_samples = 0

        all_test_preds = []
        all_test_labels = []

        with torch.no_grad():
            for batch in test_loader:
                inputs, labels = batch
                outputs = model(inputs)
                loss = loss_fn(outputs, labels)

                _, predicted_classes = torch.max(outputs, dim=1)
                test_correct_predictions += (
                    (predicted_classes == labels).sum().item()
                )
                test_total_samples += labels.size(0)
                test_running_loss += loss.item() * inputs.size(0)
                all_test_preds.extend(predicted_classes.tolist())
                all_test_labels.extend(labels.tolist())

        test_epoch_loss = test_running_loss / test_total_samples
        test_epoch_acc = balanced_accuracy_score(all_test_labels, all_test_preds) * 100

        # liczymy to i nie korzystamy z tego imo usunąć
        # Zapisujemy wyniki testowe
        # test_loss_arr.append(test_epoch_loss)
        test_accuracy_arr.append(test_epoch_acc)
        # test_epochs.append(epoch + 1)  # Zapisujemy numer epoki

        # DOKŁADNOŚĆ DLA KAŻDEJ KLASY
        class_accuracies = []
        for i in range(3):
            class_mask = np.array(all_test_labels) == i
            if class_mask.sum() > 0:
                class_acc = (np.array(all_test_preds)[class_mask] == i).sum() / class_mask.sum() * 100
            else:
                class_acc = float('nan')
            class_accuracies.append(class_acc)

        print(f"  Dokładność klas: cheap: {class_accuracies[0]:.2f}%, average: {class_accuracies[1]:.2f}%, expensive: {class_accuracies[2]:.2f}%")
        print('  ' + '-' * 50)
        # ========================
        # 3. WYŚWIETLANIE WYNIKÓW (Zsynchronizowane z testami)
        # ========================
        print(
            f"Epoch [{epoch + 1}/{max_epochs}] | "
            f"Train Loss: {train_epoch_loss:.4f}, Train Balanced Acc: {train_epoch_acc:.2f}% | "
            f"Test Loss: {test_epoch_loss:.4f}, Test Balanced Acc: {test_epoch_acc:.2f}%"
        )

# Podsumowanie
print("-" * 50)
print("Trening zakończony!")
print(
    f"Końcowe Train Balanced Acc: {accuracy_arr[-1]:.2f}% | Końcowe Test Balanced Acc: {test_accuracy_arr[-1]:.2f}%"
)