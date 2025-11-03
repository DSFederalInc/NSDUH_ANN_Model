import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


df = pd.read_csv('/Users/huiruchan/Desktop/DSFederal/NSDUH_2023_Tab.csv', sep='\t', low_memory=False)

#clean
cols_to_clean = ['IRMHTERED', 'SUICTHNK', 'IMPCONCN', 'IMPREMEM']
for col in cols_to_clean:
    if col in df.columns:
        df[col] = df[col].replace([85, 94, 97, 98, 99], np.nan)

# define target
df['TREAT_SUCCESS'] = (
    (df['IRMHTERED'] == 1) &
    (df['SUICTHNK'] == 2)
).astype(int)

print("TREAT_SUCCESS 分佈：")
print(df['TREAT_SUCCESS'].value_counts())

# features
features = [
    'AGE3', 'IRSEX', 'NEWRACE2', 'IREDUHIGHST2', 'IRFAMIN3',
    'IRALCFY', 'IRMJRC', 'IRCOCRC', 'ANYHLTI2', 'IRMHTSUPPGRP'
]

data = df[features + ['TREAT_SUCCESS']].dropna()

# Label encoding
for col in features:
    if data[col].dtype == 'object':
        le = LabelEncoder()
        data.loc[:, col] = le.fit_transform(data[col])

X = data[features].values
y = data['TREAT_SUCCESS'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 資料分割
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)


X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)


class CNN1D(nn.Module):
    def __init__(self, num_features):
        super(CNN1D, self).__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=2, padding=1)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=2, padding=1)
        self.bn1 = nn.BatchNorm1d(16)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self._fc1_input_dim = None
        self.fc1 = None
        self.fc2 = nn.Linear(64, 1)  # 輸出層（不加 sigmoid）

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = x.view(x.size(0), -1)

        # 動態建立 fc1
        if self.fc1 is None:
            self._fc1_input_dim = x.shape[1]
            self.fc1 = nn.Linear(self._fc1_input_dim, 64)
            self.fc1.to(x.device)

        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)  # 不加 sigmoid
        return x


model = CNN1D(num_features=X_train.shape[-1])


pos_weight = torch.tensor([(len(y_train) - sum(y_train)) / sum(y_train)])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.001)


epochs = 30
train_losses, val_losses = [], []
best_val_loss = float('inf')

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train).squeeze()
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        val_outputs = model(X_test).squeeze()
        val_loss = criterion(val_outputs, y_test)
        val_losses.append(val_loss.item())

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'best_model.pth')

    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f}")


plt.figure(figsize=(8,5))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('CNN Training Curve (Weighted BCE Loss)')
plt.legend()
plt.show()


model.load_state_dict(torch.load('best_model.pth'))
model.eval()

with torch.no_grad():
    probs = torch.sigmoid(model(X_test).squeeze())
    y_pred = (probs > 0.5).int().cpu().numpy()
    y_true = y_test.int().cpu().numpy()

print("Classification Report:")
print(classification_report(y_true, y_pred, digits=4))

'''
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fail','Success'])
disp.plot(cmap='Blues')
plt.title("Confusion Matrix (Weighted CNN)")
plt.show()
'''