import numpy as np

# Wczytaj predykcje
with open('pred.csv') as f:
    pred = [int(line.strip()) for line in f if line.strip() != '']
with open('pred_test.csv') as f:
    true = [int(line.strip()) for line in f if line.strip() != '']

if len(pred) != len(true):
    print(f"Liczba predykcji ({len(pred)}) nie zgadza się z liczbą etykiet ({len(true)})!")
    exit(1)

pred = np.array(pred)
true = np.array(true)

# Ogólna dokładność
acc = (pred == true).mean()
print(f'Dokładność ogólna: {acc:.4f}')

# Dokładność dla każdej klasy
for cls in sorted(set(true)):
    mask = (true == cls)
    acc_cls = (pred[mask] == true[mask]).mean()
    print(f'Dokładność dla klasy {cls}: {acc_cls:.4f} (n={mask.sum()})')
