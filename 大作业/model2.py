import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ================= 配置与初始化 =================
INPUT_PATH = "nyc_taxi_cleaned.parquet"  # 替换为你的清洗后文件路径
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 字体自适应（Windows/Mac/Linux 兼容）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'PingFang SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", font="sans-serif")

print(f"📂 正在加载数据: {INPUT_PATH}")
df = pd.read_parquet(INPUT_PATH)
print(f"✅ 数据加载完成: {df.shape[0]} 行 × {df.shape[1]} 列\n")

# 确保时间列已解析
if 'tpep_pickup_datetime' in df.columns:
    df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'], errors='coerce')
    df['hour'] = df['tpep_pickup_datetime'].dt.hour
    df['day_of_week'] = df['tpep_pickup_datetime'].dt.dayofweek
else:
    print("⚠️ 警告: 未找到时间列，部分时间分析将受限。")

# ================= 1. 出行需求时间规律 =================
print("📊 正在生成图表 1: 出行需求时间规律...")
df['is_weekend'] = df['day_of_week'].apply(lambda x: '周末' if x >= 5 else '工作日')
hourly_demand = df.groupby(['hour', 'is_weekend']).size().unstack(fill_value=0)

fig1, ax1 = plt.subplots(figsize=(10, 6))
hourly_demand.plot(marker='o', linewidth=2.5, markersize=6, ax=ax1, color=['#1f77b4', '#ff7f0e'])
ax1.set_title('出行需求时间规律：分小时订单量 (工作日 vs 周末)', fontsize=15, fontweight='bold')
ax1.set_xlabel('小时 (Hour)', fontsize=12)
ax1.set_ylabel('订单量 (Trip Count)', fontsize=12)
ax1.set_xticks(range(24))
ax1.grid(True, linestyle='--', alpha=0.6)
fig1.tight_layout()
fig1.savefig(os.path.join(OUTPUT_DIR, "01_demand_by_hour.png"), dpi=300)
plt.close(fig1)

# ================= 2. 区域热度分析 =================
print("📊 正在生成图表 2: 区域热度分析...")
top10_pu = df['PULocationID'].value_counts().head(10)
top10_do = df['DOLocationID'].value_counts().head(10)

# 提取 TOP 5 上车区域的小时分布用于热力图
top5_ids = top10_pu.index[:5]
pu_hour_matrix = df[df['PULocationID'].isin(top5_ids)].groupby(['PULocationID', 'hour']).size().unstack(fill_value=0).reindex(top5_ids)

fig2, (ax2_1, ax2_2) = plt.subplots(1, 2, figsize=(15, 6))

# 左图: 柱状图
pd.DataFrame({'上车量': top10_pu, '下车量': top10_do}).plot(kind='bar', ax=ax2_1, color=['#2ca02c', '#d62728'], width=0.7)
ax2_1.set_title('TOP 10 上下客区域订单量对比', fontsize=14, fontweight='bold')
ax2_1.set_xlabel('区域 ID (Location ID)', fontsize=12)
ax2_1.set_ylabel('订单量', fontsize=12)
ax2_1.legend(loc='upper right')
ax2_1.tick_params(axis='x', rotation=45)

# 右图: 热力图
sns.heatmap(pu_hour_matrix, ax=ax2_2, cmap='YlOrRd', cbar_kws={'label': '订单量'}, annot=True, fmt='d')
ax2_2.set_title('TOP 5 上车区域的高峰时段分布热力图', fontsize=14, fontweight='bold')
ax2_2.set_xlabel('小时 (Hour)', fontsize=12)
ax2_2.set_ylabel('区域 ID', fontsize=12)

fig2.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, "02_regional_hotspots.png"), dpi=300)
plt.close(fig2)

# ================= 3. 车费影响因素分析 =================
print("📊 正在生成图表 3: 车费影响因素分析...")
# 采样防内存溢出/渲染过密
sample = df.sample(n=min(10000, len(df)), random_state=42)
sample['is_peak_str'] = sample['is_peak'].map({1: '高峰时段', 0: '平峰时段'})
sample['passenger_cat'] = sample['passenger_count'].clip(1, 6).astype(int).astype(str)

fig3, (ax3_1, ax3_2) = plt.subplots(1, 2, figsize=(14, 6))

# 散点图: 距离 vs 车费
sns.scatterplot(x='trip_distance', y='total_amount', hue='is_peak_str', 
                data=sample, palette=['#2ca02c', '#d62728'], alpha=0.5, s=30, ax=ax3_1)
ax3_1.set_title('行程距离与总车费关系 (按高峰时段区分)', fontsize=14, fontweight='bold')
ax3_1.set_xlabel('行程距离 (Miles)', fontsize=12)
ax3_1.set_ylabel('总车费 ($)', fontsize=12)
ax3_1.legend(title='时段类型')
ax3_1.set_xlim(0, 25)  # 截断极端值提升可视性
ax3_1.set_ylim(0, 100)

# 箱线图: 乘客人数 vs 车费
sns.boxplot(x='passenger_cat', y='total_amount', data=sample, ax=ax3_2, palette='Set2', showfliers=False)
ax3_2.set_title('乘客人数与车费分布关系', fontsize=14, fontweight='bold')
ax3_2.set_xlabel('乘客人数', fontsize=12)
ax3_2.set_ylabel('总车费 ($)', fontsize=12)

fig3.tight_layout()
fig3.savefig(os.path.join(OUTPUT_DIR, "03_fare_influencing_factors.png"), dpi=300)
plt.close(fig3)

# ================= 4. 车费首位数字分布 =================
print("📊 正在生成图表 4: 车费首位数字分布...")
# 提取有效车费的首位数字
valid_fares = df[df['total_amount'] > 0]['total_amount'].copy()
first_digits = valid_fares.apply(lambda x: str(int(x))[0]).astype(int)
digit_counts = first_digits.value_counts().sort_index()
digit_probs = digit_counts / digit_counts.sum()

fig4, ax4 = plt.subplots(figsize=(8, 8))
wedges, texts, autotexts = ax4.pie(
    digit_probs, 
    labels=[f'首位数字 {i}' for i in digit_probs.index],
    autopct='%1.1f%%', 
    startangle=140, 
    colors=plt.cm.Paired(np.linspace(0.2, 0.8, len(digit_probs))),
    wedgeprops=dict(edgecolor='white', linewidth=2)
)
for t in texts: t.set_fontsize(11)
for t in autotexts: t.set_fontsize(10); t.set_color('white'); t.set_fontweight('bold')

ax4.set_title('车费首位数字出现概率分布 (本福特定律验证参考)', fontsize=15, fontweight='bold')
fig4.tight_layout()
fig4.savefig(os.path.join(OUTPUT_DIR, "04_fare_leading_digit.png"), dpi=300)
plt.close(fig4)

print("\n✅ 全部分析完成！图表已保存至 outputs/ 目录：")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  📄 {f}")
