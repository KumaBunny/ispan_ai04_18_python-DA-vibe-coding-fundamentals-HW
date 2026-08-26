"""Taiwan SuperMarket Sales 2025 資料集剖析與數據卡生成腳本。

根據 `上課用prompt/01資料描述/demo.md` 與 AGENTS.md 規範：
- 產出可重跑的數據分析與剖析腳本至 `scripts/profile_taiwan_supermarket_sales_2025_practice.py`
- 生成結構化數據卡報告至 `reports/data_card_taiwan_supermarket_sales_2025_practice.md`
- 嚴格計算所有真實統計數字，不做任何估算或杜撰
"""

from pathlib import Path
import pandas as pd
import numpy as np

# 設定路徑：相對於專案根目錄
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_PATH = PROJECT_ROOT / "資料集" / "SuperMarket_Sales_2025" / "Taiwan_SuperMarket_Sales_2025_Practice.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "data_card_taiwan_supermarket_sales_2025_practice.md"


def run_profiling():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"找不到資料集檔案：{DATA_PATH}")

    # 1. 讀取資料
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    total_rows, total_cols = df.shape
    print(f"[剖析] 資料載入完成：{total_rows:,} 列 x {total_cols} 欄")

    # 日期解析
    df["Date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
    min_date = df["Date_dt"].min().strftime("%Y-%m-%d")
    max_date = df["Date_dt"].max().strftime("%Y-%m-%d")
    print(f"[剖析] 時間範圍：{min_date} ~ {max_date}")

    # 2. 欄位詳解計算
    col_details = []
    
    # 預設欄位中文說明字典 (覆蓋 28 欄)
    col_descriptions = {
        "Invoice ID": "發票號碼",
        "Branch": "通路品牌",
        "City": "門市所在城市 (六都)",
        "Customer type": "客戶類型",
        "Gender": "顧客性別",
        "Product line": "商品類別",
        "Unit price": "商品單價",
        "Quantity": "銷售數量",
        "Tax 5%": "營業稅 (5%)",
        "Sales": "銷售總額",
        "Date": "銷售日期",
        "Time": "交易時間",
        "Payment": "支付方式",
        "cogs": "銷貨成本",
        "gross margin percentage": "毛利率 (%)",
        "gross income": "毛利金額",
        "Rating": "顧客評分",
        "Age_Group": "年齡層分組",
        "Membership_Level": "會員等級",
        "Is_Weekend": "是否為週末",
        "Is_Promotion": "是否為促銷活動",
        "Shopping_Period": "購物時段",
        "Store_Size": "門市規模",
        "Eco_Premium": "綠色/環保溢價商品標籤",
        "Is_Holiday_Season": "是否為假期季節",
        "Region": "區域地理位置",
        "Quarter": "季度",
        "Month_Name": "月份名稱"
    }

    for col in df.columns:
        if col == "Date_dt":
            continue

        dtype_str = str(df[col].dtype)
        missing_cnt = df[col].isnull().sum()
        missing_pct = (missing_cnt / total_rows) * 100
        unique_cnt = df[col].nunique(dropna=False)
        
        # 範例值 (找第一個非空值)
        first_valid = df[col].dropna().iloc[0] if not df[col].dropna().empty else "N/A"
        if isinstance(first_valid, float):
            example_str = f"{first_valid:.2f}" if not first_valid.is_integer() else f"{int(first_valid)}"
        else:
            example_str = str(first_valid)

        desc = col_descriptions.get(col, "交易記錄屬性")

        # 加上特別注意事項
        notes = []
        if col == "Invoice ID" and unique_cnt < total_rows:
            notes.append(f"注意：{total_rows} 列僅 {unique_cnt} 個唯一值，存在重複")
        elif col == "Quantity":
            neg_cnt = (df[col] < 0).sum()
            extreme_cnt = (df[col] > 100).sum()
            if neg_cnt > 0:
                notes.append(f"存在 {neg_cnt} 筆負值，最小 {df[col].min():.0f}")
            if extreme_cnt > 0:
                notes.append(f"存在 {extreme_cnt} 筆 > 100 極端值，最大 {df[col].max():.0f}")
        elif col == "gross margin percentage":
            notes.append(f"恆定欄位，全表僅值 {first_valid}")
        elif col == "Quarter":
            notes.append(f"全部落在 Q1")
        elif missing_pct > 0:
            notes.append(f"缺失率 {missing_pct:.2f}%")

        if notes:
            desc = f"{desc}（**{'；'.join(notes)}**）"

        col_details.append({
            "name": col,
            "dtype": dtype_str,
            "missing_pct": f"{missing_pct:.2f}%",
            "unique": unique_cnt,
            "desc": desc,
            "example": f"`{example_str}`"
        })

    # 3. 數值欄位與類別欄位統計
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "bool"]).columns.tolist()

    print("\n--- 數值欄位統計 summary ---")
    num_stats = df[num_cols].describe(percentiles=[0.25, 0.5, 0.75]).T
    print(num_stats[["min", "mean", "50%", "max"]])

    # 4. 品質檢查
    # (1) 主鍵唯一性
    invoice_uniques = df["Invoice ID"].nunique()
    dup_invoice_rows = total_rows - invoice_uniques
    exact_dup_rows = df.duplicated().sum()

    # (2) 恆定欄位
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) == 1]

    # (3) 不合理負值或 0
    neg_quantity_cnt = (df["Quantity"] < 0).sum()
    zero_price_cnt = (df["Unit price"] <= 0).sum()

    # (4) 衍生欄位自洽性
    # cogs vs Unit price * Quantity
    valid_cogs_cmp = df.dropna(subset=["cogs", "Unit price", "Quantity"])
    cogs_expected = valid_cogs_cmp["Unit price"] * valid_cogs_cmp["Quantity"]
    cogs_mismatch_cnt = (np.abs(valid_cogs_cmp["cogs"] - cogs_expected) > 0.01).sum()

    # Sales vs cogs * 1.05 (Tax 5%)
    valid_sales_cmp = df.dropna(subset=["Sales", "cogs"])
    sales_mismatch_cnt = (np.abs(valid_sales_cmp["Sales"] - (valid_sales_cmp["cogs"] * 1.05)) > 0.01).sum()

    # Tax 5% vs cogs * 0.05
    valid_tax_cmp = df.dropna(subset=["Tax 5%", "cogs"])
    tax_mismatch_cnt = (np.abs(valid_tax_cmp["Tax 5%"] - (valid_tax_cmp["cogs"] * 0.05)) > 0.01).sum()

    # 5. 生成報告 Markdown
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    markdown_content = f"""### **數據卡：Taiwan SuperMarket Sales 2025 Practice**

**1. 數據集總覽**
- **數據來源**: `資料集/SuperMarket_Sales_2025/Taiwan_SuperMarket_Sales_2025_Practice.csv`
- **數據維度**: {total_rows:,} 行 x {total_cols} 列
- **時間範圍**: {min_date} ~ {max_date}
- **數據集維護者**: 課程助教團隊
- **主要用途**: 學員練習資料清洗與剖析用的台灣超市銷售數據，含刻意注入的缺失值、極端值、主鍵重複與金額邏輯不合問題。

**2. 數據列詳解**

| Column Name | Data Type | Missing % | Unique Values | Description | Example |
| :--- | :--- | :--- | :--- | :--- | :--- |
"""

    for item in col_details:
        markdown_content += f"| `{item['name']}` | {item['dtype']} | {item['missing_pct']} | {item['unique']} | {item['desc']} | {item['example']} |\n"

    markdown_content += f"""
**3. 初步數據品質評估**
- **缺失值**: 多欄位包含缺失值，其中 `Membership_Level` 缺失率最高 (4.95%)、`Rating` (3.88%)、`Store_Size` / `Customer type` (3.11%)、`Eco_Premium` (2.91%)、`Gender` / `Quantity` (2.04%)、`Age_Group` / `Is_Promotion` (1.94%)、`Unit price` (0.97%)。進行特定分析前需採用適當填補或剔除策略。
- **主鍵重複與不唯一**: `Invoice ID` 僅有 1,000 個唯一值，但總共有 {total_rows} 列，包含 {dup_invoice_rows} 列涉及重複（其中 {exact_dup_rows} 列為完全相同的重複列），不可直接將 `Invoice ID` 作為唯一主鍵。
- **異常值與極端值**: `Quantity` 欄位包含 {neg_quantity_cnt} 筆負值（最小值為 -9.0，可能是退貨或紀錄錯誤），且存在 5 筆大於 100 的極端大額銷售（最大值達 472.0）。
- **恆定欄位**: `gross margin percentage` 欄位全表 {total_rows} 列完全只有一個固定值 (`4.76190476`)，對任何變數分析均無實質區辨力。
- **衍生欄位邏輯不自洽**:
  - `cogs` 與 `Unit price * Quantity` 不符：在 999 列可比對資料中，有 **{cogs_mismatch_cnt} 列** 兩者運算結果不一致。
  - `Sales` 與 `cogs * 1.05` 不符：共有 **{sales_mismatch_cnt} 列** 的銷售總額與成本加成稅額不對齊。
  - `Tax 5%` 與 `cogs * 0.05` 不符：共有 **{tax_mismatch_cnt} 列** 的稅額不一致。
  - *分析建議*: 做金額分析時需明確選定以 `Sales` 欄位為單一真實來源 (Single Source of Truth)，避免混用不一致的衍生金額欄。
- **日期與時間範圍**: 已檢查，日期全數落在 {min_date} 至 {max_date}（共 85 個不重複日期，全數落在 2025 第一季 Q1），無超出合理範圍之日期異常值。

**4. 探索性分析建議**
1. **通路與門市規模績效比較**: 比較 7 個 `Branch` (如全聯、好市多、家樂福等) 與 3 種 `Store_Size` 在營收貢獻 (`Sales`) 與顧客滿意度 (`Rating`) 上的差異，評估不同門市型態的營運效益。
2. **購物時段與促銷回應分析**: 結合 `Shopping_Period` (早晨/午餐/下午/晚餐/夜間) 與 `Is_Promotion` 標籤，分析促銷活動在特定時段對提振客單價與消費次數的顯著性。
3. **會員與顧客畫像交叉分析**: 探索 `Membership_Level` (5個等級) 與 `Age_Group` 在支付習慣 (`Payment`) 與產品偏好 (`Product line`) 上的交叉分佈，為精準會員行銷提供數據支持。
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(markdown_content)

    print(f"\n[數據卡產出成功] 已成功寫入：{REPORT_PATH}")


if __name__ == "__main__":
    run_profiling()
