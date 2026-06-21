import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ---- 配置 ----
TRAIN_CSV = "/Users/mac/Desktop/wukong cup/train.csv"
TEST_CSV  = "/Users/mac/Desktop/wukong cup/test.csv"
OUT_DIR   = "preprocessed"      # 输出目录
os.makedirs(OUT_DIR, exist_ok=True)

# 1. 读取数据
train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)

# 2. 数值型特征标准化
num_cols = ['age', 'bmi', 'children']
scaler   = StandardScaler()
# 仅在训练集上 fit，再同时 transform 训练集和测试集
train_df[num_cols] = scaler.fit_transform(train_df[num_cols])
test_df [num_cols] = scaler.transform(   test_df [num_cols])

# 3. 二元类别特征编码
encoders = {}
for col in ['sex', 'smoker']:
    le = LabelEncoder()
    # 训练集 fit_transform，测试集 transform
    train_df[col] = le.fit_transform(train_df[col])
    test_df [col] = le.transform(   test_df [col])
    encoders[col] = le

# 4. 多元类别特征 One‐Hot 编码（按训练集列补齐测试集）
train_df = pd.get_dummies(train_df, columns=['region'], prefix='region')
test_df  = pd.get_dummies(test_df,  columns=['region'], prefix='region')
# 补齐缺失的 region 列
for col in train_df.columns:
    if col.startswith('region_') and col not in test_df.columns:
        test_df[col] = 0
# 保证列顺序一致
test_df = test_df[train_df.columns]

# 5. 保存预处理结果
train_df.to_csv(os.path.join(OUT_DIR, "data/train_preprocessed.csv"), index=False, encoding="utf-8-sig")
test_df .to_csv(os.path.join(OUT_DIR, "data/test_preprocessed.csv"),  index=False, encoding="utf-8-sig")

# 6. 序列化保存 scaler 和 encoders
joblib.dump(scaler,  os.path.join(OUT_DIR, "scaler_standard.pkl"))
joblib.dump(encoders['sex'],    os.path.join(OUT_DIR, "le_sex.pkl"))
joblib.dump(encoders['smoker'], os.path.join(OUT_DIR, "le_smoker.pkl"))

print("✅ 预处理完成，文件已保存到目录：", OUT_DIR)
print("  - train_preprocessed.csv")
print("  - test_preprocessed.csv")
print("  - scaler_standard.pkl")
print("  - le_sex.pkl")
print("  - le_smoker.pkl")
