import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ================= 1. 读取 Parquet =================
FILE_PATH = "yellow_tripdata_2013-01.parquet"  # 替换为你的实际路径
df = pd.read_parquet(FILE_PATH)
print(f"✅ 原始数据加载: {df.shape[0]} 行 × {df.shape[1]} 列")

# ================= 2. 生成数据质量报告 =================
def generate_quality_report(df):
    report = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isnull().sum(),
        "missing_rate_%": (df.isnull().mean() * 100).round(2)
    })
    
    # 数值型异常值统计 (IQR法)
    num_cols = df.select_dtypes(include=np.number).columns
    outlier_info = {}
    for col in num_cols:
        valid = df[col].dropna()
        if len(valid) == 0: continue
        Q1, Q3 = valid.quantile([0.25, 0.75])
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        outlier_info[col] = {
            "outlier_count": len(outliers),
            "outlier_rate_%": round(len(outliers)/len(df)*100, 2),
            "IQR_range": f"[{lower:.2f}, {upper:.2f}]"
        }
        
    report["outlier_count"] = [outlier_info.get(c, {}).get("outlier_count", 0) for c in df.columns]
    report["outlier_rate_%"] = [outlier_info.get(c, {}).get("outlier_rate_%", 0.0) for c in df.columns]
    return report

quality_report = generate_quality_report(df)
print("\n📊 原始数据质量报告:\n", quality_report.to_string())

# ================= 3. 数据清洗（带策略注释） =================
df_clean = df.copy()

# 3.1 时间解析与行程时长计算
for col in ["tpep_pickup_datetime", "tpep_dropoff_datetime"]:
    df_clean[col] = pd.to_datetime(df_clean[col], errors="coerce")

df_clean["trip_duration_min"] = (df_clean["tpep_dropoff_datetime"] - df_clean["tpep_pickup_datetime"]).dt.total_seconds() / 60

# 💡 理由: 原始数据常因GPS漂移或计费系统时钟不同步，导致下车时间早于上车时间（时长<0）。
# 💡 策略: 过滤异常时长，保留合理区间 [0.1, 1440] 分钟（排除步行误录或跨天未结订单）
valid_duration = (df_clean["trip_duration_min"] > 0.1) & (df_clean["trip_duration_min"] < 1440)
df_clean = df_clean[valid_duration].copy()

# 3.2 空间与载客业务规则过滤
# 💡 理由: NYC TLC 区域ID从1开始，0表示无效/未匹配；乘客数<=0为传感器故障，>10超出合法载客上限
valid_loc = (df_clean["PULocationID"] > 0) & (df_clean["DOLocationID"] > 0)
valid_pass = (df_clean["passenger_count"] > 0) & (df_clean["passenger_count"] <= 10)
# 💡 理由: 纽约市内出租车单次行程极少超过100英里，>100通常为计费错误或跨州长途包车混入
valid_dist = (df_clean["trip_distance"] > 0) & (df_clean["trip_distance"] <= 100)

df_clean = df_clean[valid_loc & valid_pass & valid_dist].copy()

# 3.3 金额字段处理
# 💡 理由: `fare_amount` 和 `total_amount` 常因退款、折扣或系统调账出现负值。
# 💡 策略: 负值截断为0（保留订单样本），极值用 IQR 上限 Winsorize，避免破坏金额分布
money_cols = ["fare_amount", "extra", "mta_tax", "tip_amount", "improvement_surcharge", 
              "total_amount", "congestion_surcharge"]
for col in money_cols:
    df_clean[col] = df_clean[col].clip(lower=0)  # 负值转0
    Q3 = df_clean[col].quantile(0.99)
    df_clean[col] = df_clean[col].clip(upper=Q3) # 截断顶部1%极端值

# 3.4 缺失值处理
# 💡 理由: `store_and_fwd_flag` 缺失通常表示未联网上传，标记为独立状态；数值型用中位数保持分布稳健
df_clean["store_and_fwd_flag"] = df_clean["store_and_fwd_flag"].fillna("Unknown")
num_cols_clean = df_clean.select_dtypes(include=np.number).columns
for col in num_cols_clean:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

print(f"\n✅ 清洗完成: {df_clean.shape[0]} 行 (过滤率: {(1 - len(df_clean)/len(df))*100:.1f}%)")

# ================= 4. 时间特征工程 =================
TIME_BASE = "tpep_pickup_datetime"  # 以出发时间为准，符合行程规划逻辑
if TIME_BASE in df_clean.columns:
    # 提取小时
    df_clean["hour"] = df_clean[TIME_BASE].dt.hour
    # 💡 理由: 小时直接对应城市交通潮汐规律，是预测拥堵/行程时间的核心强特征。
    
    # 提取星期 (0=周一, 6=周日)
    df_clean["day_of_week"] = df_clean[TIME_BASE].dt.dayofweek
    # 💡 理由: 工作日通勤与周末休闲出行的OD热力、路网负载差异显著，星期特征可解耦周期性噪声。
    
    # 定义纽约典型高峰时段 (可微调)
    PEAK_HOURS = {7, 8, 9, 17, 18, 19}
    df_clean["is_peak"] = df_clean["hour"].isin(PEAK_HOURS).astype(int)
    # 💡 理由: 二元高峰标志位比连续小时更利于树模型快速学习阈值效应，且直接对齐交通管理业务口径。
    
    # 可选：衍生时段分类（早高峰/平峰/晚高峰/夜间）
    conditions = [
        (df_clean["hour"] < 6),
        (df_clean["hour"].isin({6, 10, 11, 12, 13, 14, 15, 16})),
        df_clean["is_peak"] == 1,
        (df_clean["hour"] > 19)
    ]
    choices = ["night", "flat", "peak", "night"]
    df_clean["time_period"] = np.select(conditions, choices, default="flat")
    
    print("✅ 时间特征提取完成。新增列:", ["hour", "day_of_week", "is_peak", "time_period", "trip_duration_min"])
else:
    print(f"⚠️ 未找到基准时间列 '{TIME_BASE}'，请检查列名拼写。")

# ================= 5. 保存结果 =================
df_clean.to_parquet("nyc_taxi_cleaned.parquet", index=False)
quality_report.to_csv("data_quality_report.csv", index=False)
print("💾 已保存清洗后数据与质量报告。")