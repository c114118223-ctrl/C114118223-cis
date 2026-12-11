import pandas as pd
import numpy as np

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

# 使用 keep_default_na=False 讀取，避免 pandas 自動把 'n/a' 與 'NULL' 吃掉，才能精準區分「空白」與「n/a」
df = pd.read_csv("credit-dirty.csv", dtype=str, keep_default_na=False)
print(f"原始資料總筆數：{len(df)} 筆")

# ---------------------------------------------------------
# 1. ID（空白）：排除，並列出清單
# ---------------------------------------------------------
missing_id_mask = df["ID"].str.strip() == ""
missing_id_df = df[missing_id_mask].copy()
print(f"\n【排除】ID 為空白：{len(missing_id_df)} 筆（原因：無 ID 無法與還款紀錄對帳）")
print(missing_id_df)
df = df[~missing_id_mask].copy()

# ---------------------------------------------------------
# 2. ID（整列重複）：隔離，保留第一筆
# ---------------------------------------------------------
dup_mask = df.duplicated(keep="first")
dup_df = df[dup_mask].copy()
print(f"\n【隔離】整列重複：{len(dup_df)} 筆（原因：同一批資料匯出兩次，保留第一筆）")
df = df[~dup_mask].copy()
df["ID"] = df["ID"].astype(int)

# ---------------------------------------------------------
# 3. AGE：-1、unknown、空白都設 NULL
# ---------------------------------------------------------
df["AGE"] = pd.to_numeric(
    df["AGE"].str.strip().replace(["-1", "unknown", ""], np.nan),
    errors="coerce"
).astype("Int64")

# ---------------------------------------------------------
# 4. MARITAL_STATUS：?? 與 NULL 設 NULL；欄位保留
# ---------------------------------------------------------
df["MARITAL_STATUS"] = df["MARITAL_STATUS"].str.strip().replace(["??", "NULL", ""], np.nan)

# ---------------------------------------------------------
# 5. PAY_0：-2、-1、0、1、2 保留；late 設 NULL
# ---------------------------------------------------------
df["PAY_0"] = pd.to_numeric(
    df["PAY_0"].str.strip().replace(["late", ""], np.nan),
    errors="coerce"
).astype("Int64")

# ---------------------------------------------------------
# 6. BILL_AMT1：空白補 0；n/a 設 NULL
# ---------------------------------------------------------
def clean_bill_amt(val):
    v = str(val).strip()
    if v == "":
        return 0.0      # 空白代表新戶還沒出帳，金額為 0
    if v.lower() == "n/a":
        return np.nan   # n/a 代表同步失敗，金額未知設為 NULL
    return float(v)

df["BILL_AMT1"] = df["BILL_AMT1"].apply(clean_bill_amt)

# ---------------------------------------------------------
# 7. signup_at：轉成 ISO-8601 UTC；not-a-date 設 NULL
# ---------------------------------------------------------
def clean_signup_at(val):
    v = str(val).strip()
    if v == "" or v.lower() == "not-a-date":
        return np.nan
    if v.endswith("Z"):
        dt = pd.to_datetime(v, utc=True)
    elif "+08:00" in v:
        dt = pd.to_datetime(v).tz_convert("UTC")
    else:
        # MM/DD/YYYY 只有日期，當作台北時間當天 00:00 再換算成 UTC
        dt = pd.to_datetime(v, format="%m/%d/%Y").tz_localize("Asia/Taipei").tz_convert("UTC")
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

df["signup_at"] = df["signup_at"].apply(clean_signup_at)

# ---------------------------------------------------------
# 8. default 與 LEAK_FUTURE_DEFAULT：保留（維持完整欄位結構）
# ---------------------------------------------------------
df["default"] = df["default"].astype(int)
df["LEAK_FUTURE_DEFAULT"] = df["LEAK_FUTURE_DEFAULT"].astype(int)

# ---------------------------------------------------------
# 驗證與輸出
# ---------------------------------------------------------
qa_missing_rows = df[["ID", "PAY_0", "default"]].isna().any(axis=1).sum()
print(f"\n最終輸出筆數：{len(df)} 筆")
print(f"QA 驗收 missing_rate：{qa_missing_rows} / {len(df)} = {qa_missing_rows / len(df):.2%}（門檻 < 20%）")

# 輸出檔案包含所有原始欄位（含 ID, PAY_0, default）
df.to_csv("credit-clean.csv", index=False)
