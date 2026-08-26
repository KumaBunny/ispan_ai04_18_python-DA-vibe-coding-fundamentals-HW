"""報告數字獨立稽核與驗算腳本 (Data Auditor Script)。

對 `reports/analysis_report_sku_abc_elimination.md` (或 `上課用prompt/04報告呈現/數據分析報告.md`)
中的每一個數字進行獨立交叉計算與重算驗證。
"""

from pathlib import Path
import pandas as pd
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "資料集" / "Online Retail"

DEDUP_KEYS = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice"]


def audit_all_numbers():
    print("=== 啟動獨立數據稽核流程 ===")

    # 1. 載入原始資料
    files = sorted(DATA_DIR.glob("online_retail_*.csv"))
    raw_dfs = [pd.read_csv(f, encoding="utf-8-sig") for f in files]
    merged_raw = pd.concat(raw_dfs, ignore_index=True)
    raw_total_rows = len(merged_raw)

    # 去重
    deduped = merged_raw.drop_duplicates(subset=DEDUP_KEYS)
    dedup_removed = raw_total_rows - len(deduped)

    # 剔除退貨與異常
    returns = deduped[deduped["InvoiceNo"].astype(str).str.startswith("C")].copy()
    non_returns = deduped[~deduped["InvoiceNo"].astype(str).str.startswith("C")].copy()
    
    return_rows = len(returns)
    
    invalid_qty = non_returns[non_returns["Quantity"] <= 0]
    invalid_qty_rows = len(invalid_qty)
    
    valid_sales = non_returns[non_returns["Quantity"] > 0]
    
    invalid_price = valid_sales[valid_sales["UnitPrice"] <= 0]
    invalid_price_rows = len(invalid_price)
    
    clean_sales = valid_sales[valid_sales["UnitPrice"] > 0].copy()
    clean_sales_rows = len(clean_sales)
    retained_pct = (clean_sales_rows / raw_total_rows) * 100

    clean_sales["TotalSum"] = clean_sales["Quantity"] * clean_sales["UnitPrice"]
    returns["ReturnSum"] = returns["Quantity"].abs() * returns["UnitPrice"]

    print(f"\n[稽核 1 - 資料處理數值]")
    print(f"  原始總列數: {raw_total_rows:,} (報告對應: 1,067,371)")
    print(f"  重疊去重剔除: {dedup_removed:,} (報告對應: 34,337, 3.22%)")
    print(f"  退貨單分離列數: {return_rows:,} (報告對應: 19,104, 1.79%)")
    print(f"  銷量 <= 0 剔除: {invalid_qty_rows:,} (報告對應: 3,393, 0.32%)")
    print(f"  單價 <= 0 剔除: {invalid_price_rows:,} (報告對應: 2,626, 0.25%)")
    print(f"  最終有效銷售列數: {clean_sales_rows:,} (報告對應: 1,007,911, 保留率 {retained_pct:.2f}%)")

    # 2. 獨立重算 SKU 層級指標 (使用不同的 pivot/groupby 寫法)
    # 法二：使用 pivot_table 與字典映射
    sales_sku = clean_sales.pivot_table(index="StockCode", values=["TotalSum", "Quantity"], aggfunc={"TotalSum": "sum", "Quantity": "sum"}).reset_index()
    return_sku = returns.pivot_table(index="StockCode", values=["Quantity", "InvoiceNo"], aggfunc={"Quantity": lambda x: x.abs().sum(), "InvoiceNo": "nunique"}).reset_index()
    return_sku.rename(columns={"Quantity": "ReturnQty", "InvoiceNo": "ReturnCount"}, inplace=True)

    all_skus = pd.merge(sales_sku, return_sku, on="StockCode", how="left").fillna(0)
    total_skus = len(all_skus)
    total_net_rev = all_skus["TotalSum"].sum()

    # 按營收排序重算 ABC
    all_skus = all_skus.sort_values(by="TotalSum", ascending=False).reset_index(drop=True)
    all_skus["CumSum"] = all_skus["TotalSum"].cumsum()
    all_skus["CumPct"] = all_skus["CumSum"] / total_net_rev

    # A類: <= 80% (或首筆跨越80%)
    a_mask = (all_skus["CumPct"] <= 0.80) | ((all_skus["CumPct"] - all_skus["TotalSum"]/total_net_rev) < 0.80)
    b_mask = (~a_mask) & ((all_skus["CumPct"] <= 0.95) | ((all_skus["CumPct"] - all_skus["TotalSum"]/total_net_rev) < 0.95))
    c_mask = (~a_mask) & (~b_mask)

    a_skus = all_skus[a_mask]
    b_skus = all_skus[b_mask]
    c_skus = all_skus[c_mask]

    a_cnt, a_rev = len(a_skus), a_skus["TotalSum"].sum()
    b_cnt, b_rev = len(b_skus), b_skus["TotalSum"].sum()
    c_cnt, c_rev = len(c_skus), c_skus["TotalSum"].sum()

    a_sku_pct = (a_cnt / total_skus) * 100
    a_rev_pct = (a_rev / total_net_rev) * 100
    a_avg_rev = a_rev / a_cnt

    b_sku_pct = (b_cnt / total_skus) * 100
    b_rev_pct = (b_rev / total_net_rev) * 100
    b_avg_rev = b_rev / b_cnt

    c_sku_pct = (c_cnt / total_skus) * 100
    c_rev_pct = (c_rev / total_net_rev) * 100
    c_avg_rev = c_rev / c_cnt

    print(f"\n[稽核 2 - ABC 分析指標]")
    print(f"  總不重複 SKU 數: {total_skus:,} (報告對應: 4,917)")
    print(f"  總淨營收: £{total_net_rev:,.2f} (報告對應: £20,475,708.60)")
    print(f"  A類數量: {a_cnt:,} ({a_sku_pct:.2f}%) | 營收: £{a_rev:,.2f} ({a_rev_pct:.2f}%) | 均價: £{a_avg_rev:,.2f}")
    print(f"  B類數量: {b_cnt:,} ({b_sku_pct:.2f}%) | 營收: £{b_rev:,.2f} ({b_rev_pct:.2f}%) | 均價: £{b_avg_rev:,.2f}")
    print(f"  C類數量: {c_cnt:,} ({c_sku_pct:.2f}%) | 營收: £{c_rev:,.2f} ({c_rev_pct:.2f}%) | 均價: £{c_avg_rev:,.2f}")

    # 3. 雷品與淘汰清單重算
    all_skus["GrossQty"] = all_skus["Quantity"] + all_skus["ReturnQty"]
    all_skus["ReturnRate"] = np.where(all_skus["GrossQty"] > 0, all_skus["ReturnQty"] / all_skus["GrossQty"], 0)

    is_c = c_mask
    is_low_sales = all_skus["Quantity"] <= 20
    is_high_return = (all_skus["ReturnRate"] >= 0.15) & (all_skus["ReturnCount"] >= 2)

    high_risk_thunder = all_skus[is_c & is_high_return]
    dead_stock = all_skus[is_c & (~is_high_return) & is_low_sales]

    elim_list = pd.concat([high_risk_thunder, dead_stock])
    elim_cnt = len(elim_list)
    elim_sku_pct = (elim_cnt / total_skus) * 100
    elim_rev = elim_list["TotalSum"].sum()
    elim_rev_pct = (elim_rev / total_net_rev) * 100

    print(f"\n[稽核 3 - 淘汰清單指標]")
    print(f"  高風險雷品數量: {len(high_risk_thunder)} (報告對應: 52)")
    print(f"  死庫存滯銷品數量: {len(dead_stock)} (報告對應: 563)")
    print(f"  合計淘汰 SKU 數: {elim_cnt} ({elim_sku_pct:.2f}%) (報告對應: 615, 12.51%)")
    print(f"  合計淘汰營收: £{elim_rev:,.2f} ({elim_rev_pct:.2f}%) (報告對應: £49,214.83, 0.24%)")


if __name__ == "__main__":
    audit_all_numbers()
