import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ================= 1. 环境与数据准备 =================
INPUT_PATH = "nyc_taxi_cleaned.parquet"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid")

print("📂 加载清洗数据...")
df = pd.read_parquet(INPUT_PATH)
df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'], errors='coerce')
df['hour'] = df['tpep_pickup_datetime'].dt.hour
df['day_of_week'] = df['tpep_pickup_datetime'].dt.dayofweek
df['is_peak'] = df['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)

# 🔑 聚合为“区域×时段”需求表（核心建模单元）
agg_df = df.groupby(['PULocationID', 'hour', 'day_of_week']).agg(
    demand=('trip_distance', 'size'),           # 该区域该时段订单量（目标变量）
    avg_passenger=('passenger_count', 'mean'),  # 平均载客数
    avg_distance=('trip_distance', 'mean')      # 平均行程距离
).reset_index().fillna(0)

agg_df['is_peak'] = agg_df['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)
print(f"✅ 聚合完成: {agg_df.shape[0]} 条 (区域×时段) 样本\n")

# 特征与标签
FEATURES = ['PULocationID', 'hour', 'day_of_week', 'is_peak', 'avg_passenger', 'avg_distance']
X = agg_df[FEATURES].values
y = agg_df['demand'].values.astype(np.float32)

# 8:2 划分
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

# 神经网络需要特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ================= 2. PyTorch 神经网络建模 =================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 使用设备: {device}")

# 转换为 Tensor
train_ds = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

# 定义 MLP
class DemandNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

model = DemandNet(X_train_scaled.shape[1]).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

EPOCHS = 50
train_losses, test_losses = [], []

print("🧠 训练神经网络...")
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        preds = model(batch_X)
        loss = criterion(preds, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * batch_X.size(0)
        
    train_losses.append(epoch_loss / len(train_ds))
    
    # 测试集 Loss
    model.eval()
    with torch.no_grad():
        test_pred = model(test_tensor)
        test_loss = criterion(test_pred, torch.tensor(y_test, dtype=torch.float32).to(device)).item()
    test_losses.append(test_loss)
    
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:2d} | Train MSE: {train_losses[-1]:.2f} | Test MSE: {test_losses[-1]:.2f}")

# 预测与评估
model.eval()
with torch.no_grad():
    y_pred_nn = model(test_tensor).cpu().numpy()

mae_nn = mean_absolute_error(y_test, y_pred_nn)
rmse_nn = np.sqrt(mean_squared_error(y_test, y_pred_nn))
print(f"\n✅ 神经网络测试集指标 -> MAE: {mae_nn:.2f}, RMSE: {rmse_nn:.2f}")

# ================= 3. 随机森林基线对比 =================
print("\n🌲 训练随机森林基线...")
rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)  # RF 无需标准化
y_pred_rf = rf.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
print(f"✅ 随机森林测试集指标 -> MAE: {mae_rf:.2f}, RMSE: {rmse_rf:.2f}")

# ================= 4. 绘制 Loss 曲线 =================
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, EPOCHS+1), train_losses, marker='o', label='训练集 Loss', linewidth=2)
ax.plot(range(1, EPOCHS+1), test_losses, marker='s', label='测试集 Loss', linewidth=2, linestyle='--')
ax.set_title('神经网络训练 Loss 曲线 (MSE)', fontsize=14, fontweight='bold')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Loss', fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, linestyle=':', alpha=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "loss_curve_nn.png"), dpi=300)
plt.close(fig)
print(f"\n📊 Loss 曲线已保存至: {OUTPUT_DIR}/loss_curve_nn.png")

# ================= 5. 对比报告输出 =================
report = pd.DataFrame({
    '模型': ['PyTorch MLP', 'Random Forest'],
    'MAE': [mae_nn, mae_rf],
    'RMSE': [rmse_nn, rmse_rf],
    '特点': ['端到端拟合/非线性强', '树集成/抗过拟合/无需缩放']
})
print("\n📊 模型对比报告:")
print(report.to_string(index=False))

# 保存报告
report.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)
print("💾 对比报告已保存至 outputs/model_comparison.csv")
