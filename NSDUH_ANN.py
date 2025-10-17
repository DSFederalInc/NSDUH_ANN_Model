import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras import Input
import tensorflow as tf
import matplotlib.pyplot as plt


df = pd.read_csv('/Users/huiruchan/Desktop/DSFederal/NSDUH_2023_Tab.csv', sep='\t')

# 2
#清理缺失與missing, unknown..代碼
cols_to_clean = ['IRMHTERED', 'SUICTHNK', 'IMPCONCN', 'IMPREMEM']
for col in cols_to_clean:
    if col in df.columns:
        df[col] = df[col].replace([85, 94, 97, 98, 99], np.nan)

# 3
# Define
# 有接受治療 and 沒有自殺念頭
df['TREAT_SUCCESS'] = (
    (df['IRMHTERED'] == 1) &
    (df['SUICTHNK'] == 2)
).astype(int)

print("\nTREAT_SUCCESS 分佈：")
print(df['TREAT_SUCCESS'].value_counts())

# 4
# choose features
features = [
    'AGE3', 'IRSEX', 'NEWRACE2', 'IREDUHIGHST2', 'IRFAMIN3',
    'IRALCFY', 'IRMJRC', 'IRCOCRC', 'ANYHLTI2', 'IRMHTSUPPGRP'
]

data = df[features + ['TREAT_SUCCESS']].dropna()

# 5
# 類別轉換與標準化
for col in features:
    if data[col].dtype == 'object':
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])

X = data[features]
y = data['TREAT_SUCCESS']#answer

# 6
# 拆分訓練與測試資料
y = y[(y == 0) | (y == 1)]
X = X.loc[y.index]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("Total：", len(data))
# 7
# 計算 Class Weights
mask = y_train.isin([0, 1])
X_train = X_train[mask]
y_train = y_train[mask].astype(int)

mask_test = y_test.isin([0, 1])
X_test = X_test[mask_test]
y_test = y_test[mask_test].astype(int)

print("y_train unique:", np.unique(y_train))

unique_classes = np.unique(y_train)
weights = compute_class_weight(
    class_weight='balanced',
    classes=unique_classes,
    y=y_train
)
# 強制 key 為 int 避免 pandas Series lookup 錯誤
class_weights = {int(k): float(v) for k, v in zip(unique_classes, weights)}
print("Fixed Class Weights:", class_weights)

# 8
# Buil ANN model
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 9
#Training model
y_train = np.array(y_train)
y_test = np.array(y_test)

history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=128,
    validation_split=0.2,
    class_weight=class_weights,
    verbose=1
)

history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=128,
    validation_split=0.2,
    class_weight=class_weights,
    verbose=1
)

# 10
#模型評估
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy:.3f}")

# 混淆矩陣與分類報告
y_pred = (model.predict(X_test) > 0.5).astype(int)

print("Classification Report:")
print(classification_report(y_test, y_pred, digits=3))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy (ANN - Treatment Success)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()
