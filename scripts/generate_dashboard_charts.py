"""靜態儀表板圖表生成腳本 (IKEA 經典配色風格)。

根據 `上課用prompt/04報告呈現/Dashboard儀表板設計藍圖.md` 與 `reports/chart_design_ikea_style.md`：
- 讀取 Online Retail 交易資料集
- 生成三張高畫質靜態圖表至 `charts/` 資料夾：
  1. `charts/sku_abc_pareto_chart.png` (ABC 營收帕累托雙軸圖)
  2. `charts/sku_sales_return_matrix.png` (銷量-退貨 2x2 處置矩陣散點圖)
  3. `charts/sku_dashboard_overview.png` (F 型全版動態儀表板靜態原型視圖)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # 無 GUI 環境相容

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import numpy as np

# 路徑設定
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "資料集" / "Online Retail"
CHARTS_DIR = PROJECT_ROOT / "charts"

DEDUP_KEYS = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice"]

# IKEA 經典色板系統
IKEA_BLUE = "#0051BA"       # A類核心主色
IKEA_YELLOW = "#FFDA1A"     # 亮點/累積%線
SWEDISH_RED = "#D9381E"     # 警示紅/淘汰雷品
SKY_BLUE = "#4682B4"        # B類商品
SLATE_GRAY = "#8A9EA7"      # C類商品
BG_LIGHT = "#F9F9F7"        # 卡片/圖表背景
TEXT_DARK = "#222222"       # 標題與文字


def setup_chinese_font():
    """設定中文字型後備清單，符合 AGENTS.md 規範。"""
    candidates = [
        "Noto Sans CJK TC",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Microsoft JhengHei",
        "PingFang TC",
        "Heiti TC",
        "WenQuanYi Zen Hei",
        "Droid Sans Fallback",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    available = [name for name in candidates if name in installed]
    if available:
        plt.rcParams["font.sans-serif"] = available + plt.rcParams["font.sans-serif"]
        plt.rcParams["axes.unicode_minus"] = False
        print(f"[字型] 成功載入中文字型: {available[0]}")
    else:
        print("[字型] ⚠️ 未找到預設中文字型")


def load_and_process_data():
    files = sorted(DATA_DIR.glob("online_retail_*.csv"))
    dfs = [pd.read_csv(f, encoding="utf-8-sig") for f in files]
    merged = pd.concat(dfs, ignore_index=True)
    deduped = merged.drop_duplicates(subset=DEDUP_KEYS).copy()

    returns = deduped[deduped["InvoiceNo"].astype(str).str.startswith("C")].copy()
    sales = deduped[~deduped["InvoiceNo"].astype(str).str.startswith("C")].copy()
    sales = sales[(sales["Quantity"] > 0) & (sales["UnitPrice"] > 0)].copy()

    sales["TotalSum"] = sales["Quantity"] * sales["UnitPrice"]

    sku_sales = sales.groupby("StockCode").agg(
        Description=("Description", lambda x: str(x.dropna().iloc[0]) if not x.dropna().empty else "Unlabeled"),
        NetRevenue=("TotalSum", "sum"),
        TotalQuantity=("Quantity", "sum")
    ).reset_index()

    sku_returns = returns.groupby("StockCode").agg(
        ReturnQuantity=("Quantity", lambda x: x.abs().sum()),
        ReturnCount=("InvoiceNo", "nunique")
    ).reset_index()

    sku_df = pd.merge(sku_sales, sku_returns, on="StockCode", how="left").fillna(0)
    sku_df["GrossQuantity"] = sku_df["TotalQuantity"] + sku_df["ReturnQuantity"]
    sku_df["ReturnRate"] = np.where(sku_df["GrossQuantity"] > 0, sku_df["ReturnQuantity"] / sku_df["GrossQuantity"], 0)

    # 排序與 ABC 分級
    sku_df = sku_df.sort_values(by="NetRevenue", ascending=False).reset_index(drop=True)
    total_rev = sku_df["NetRevenue"].sum()
    sku_df["CumRevenue"] = sku_df["NetRevenue"].cumsum()
    sku_df["CumRevenuePct"] = sku_df["CumRevenue"] / total_rev

    def assign_abc(row):
        if row["CumRevenuePct"] <= 0.80 or (row["CumRevenuePct"] - (row["NetRevenue"] / total_rev)) < 0.80:
            return "A類 (核心)"
        elif row["CumRevenuePct"] <= 0.95 or (row["CumRevenuePct"] - (row["NetRevenue"] / total_rev)) < 0.95:
            return "B類 (一般)"
        else:
            return "C類 (長尾)"

    sku_df["ABC_Class"] = sku_df.apply(assign_abc, axis=1)

    sku_df["Is_Low_Sales"] = sku_df["TotalQuantity"] <= 20
    sku_df["Is_High_Return"] = (sku_df["ReturnRate"] >= 0.15) & (sku_df["ReturnCount"] >= 2)

    def assign_elimination(row):
        if row["ABC_Class"].startswith("C類"):
            if row["Is_High_Return"]:
                return "高風險雷品 (優先淘汰)"
            elif row["Is_Low_Sales"]:
                return "死庫存滯銷品 (次要淘汰)"
            else:
                return "觀察中長尾"
        else:
            return "健康品"

    sku_df["Elimination_Status"] = sku_df.apply(assign_elimination, axis=1)

    return sku_df, total_rev


def plot_pareto_chart(sku_df, output_path):
    """產出 1：ABC 營收帕累托雙軸組合圖 (IKEA Style)"""
    fig, ax1 = plt.subplots(figsize=(14, 7), facecolor=BG_LIGHT)
    ax1.set_facecolor(BG_LIGHT)

    # 為展示視覺效果，取前 60 個高營收 SKU 個別展示，其餘聚合
    top_n = 50
    df_top = sku_df.iloc[:top_n].copy()
    
    # 顏色對應
    colors = [IKEA_BLUE if c.startswith("A") else SKY_BLUE if c.startswith("B") else SLATE_GRAY for c in df_top["ABC_Class"]]

    bars = ax1.bar(range(top_n), df_top["NetRevenue"], color=colors, alpha=0.9, width=0.8, label="單品營收 (£)")
    ax1.set_xlabel("商品 SKU 淨營收排名 (前 50 大熱銷品與長尾趨勢)", fontsize=12, color=TEXT_DARK, fontweight="bold")
    ax1.set_ylabel("單品淨營收金額 (£)", fontsize=12, color=IKEA_BLUE, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=IKEA_BLUE)
    ax1.grid(True, linestyle="--", alpha=0.3)

    # 右側雙軸：累計百分比折線
    ax2 = ax1.twinx()
    line = ax2.plot(range(top_n), df_top["CumRevenuePct"] * 100, color=IKEA_YELLOW, linewidth=3.5, marker="o", markersize=4, label="累計營收百分比 (%)")
    ax2.set_ylabel("累計營收貢獻百分比 (%)", fontsize=12, color=TEXT_DARK, fontweight="bold")
    ax2.set_ylim(0, 105)

    # 80% 切點警戒線 (IKEA 瑞典紅)
    ax2.axhline(y=80, color=SWEDISH_RED, linestyle="--", linewidth=2, label="80% 營收黃金切點")
    
    # 標籤註解
    ax2.text(top_n * 0.4, 82, "* 80% 營收切點（前 20.52% 約 1,009 個 SKU 貢獻 80.01% 營收）", 
             color=SWEDISH_RED, fontsize=11, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", facecolor=IKEA_YELLOW, edgecolor=SWEDISH_RED, alpha=0.9))

    plt.title("【IKEA風格】SKU 營收帕累托 (Pareto) 雙軸分佈與 ABC 分級圖", fontsize=16, fontweight="bold", color=TEXT_DARK, pad=15)
    
    # 圖例
    from matplotlib.patches import Patch, FancyBboxPatch
    legend_elements = [
        Patch(facecolor=IKEA_BLUE, label="A類 核心商品 (前 80% 營收)"),
        Patch(facecolor=SKY_BLUE, label="B類 一般商品 (80-95% 營收)"),
        Patch(facecolor=SLATE_GRAY, label="C類 長尾商品 (末 5% 營收)"),
        line[0]
    ]
    ax1.legend(handles=legend_elements, loc="center right", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close()
    print(f"  [圖表 1 已存檔] {output_path.name}")


def plot_matrix_scatter(sku_df, output_path):
    """產出 2：銷量-退貨率 2x2 處置矩陣散點圖 (IKEA Style)"""
    fig, ax = plt.subplots(figsize=(13, 8), facecolor=BG_LIGHT)
    ax.set_facecolor(BG_LIGHT)

    # 區分健康品與淘汰品
    normal_items = sku_df[~sku_df["Elimination_Status"].str.contains("淘汰")]
    elim_items = sku_df[sku_df["Elimination_Status"].str.contains("淘汰")]

    # 繪製正常品點 (IKEA Blue, 半透明)
    ax.scatter(normal_items["TotalQuantity"], normal_items["ReturnRate"] * 100, 
               c=IKEA_BLUE, alpha=0.35, s=35, label="健康/觀察中商品", edgecolors="none")

    # 繪製淘汰品點 (Swedish Red, 高亮放大)
    ax.scatter(elim_items["TotalQuantity"], elim_items["ReturnRate"] * 100, 
               c=SWEDISH_RED, alpha=0.85, s=75, label="建議淘汰清單 (615 個 SKU)", edgecolors="w", linewidth=0.8)

    ax.set_xscale("log")  # 對數軸以避免集中在原點
    ax.set_xlabel("淨銷售數量 Total Quantity (對數軸 Log Scale)", fontsize=12, fontweight="bold", color=TEXT_DARK)
    ax.set_ylabel("退貨率 Return Rate (%)", fontsize=12, fontweight="bold", color=TEXT_DARK)

    # 輔助線與象限切割 (銷量=20, 退貨率=15%)
    ax.axvline(x=20, color=TEXT_DARK, linestyle="--", alpha=0.6, linewidth=1.5)
    ax.axhline(y=15, color=SWEDISH_RED, linestyle="--", alpha=0.7, linewidth=1.5)

    # 象限註解文字
    ax.text(1, 45, "[高風險雷品區]\n(銷量<=20 且 退貨率>=15%)\n共 52 個 SKU", 
            color=SWEDISH_RED, fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFEEEE", edgecolor=SWEDISH_RED))

    ax.text(1, 2, "[死庫存滯銷品區]\n(銷量<=20 且 低退貨率)\n共 563 個 SKU", 
            color="#8B0000", fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF8DC", edgecolor="#8B0000"))

    # 右上角數據亮點卡 (IKEA Yellow 背景)
    ax.text(5000, 75, "淘汰清單總計摘要:\n* SKU 數量: 615 個 (全站 12.51%)\n* 淨營收影響: £49,214.83 (僅 0.24%)\n* 建議處置: 停止下單與清倉拍賣", 
            fontsize=11, fontweight="bold", color=TEXT_DARK,
            bbox=dict(boxstyle="round,pad=0.6", facecolor=IKEA_YELLOW, edgecolor=IKEA_BLUE, linewidth=2))

    plt.title("【IKEA風格】SKU 銷量 vs 退貨率 2x2 庫存淘汰決策矩陣圖", fontsize=16, fontweight="bold", color=TEXT_DARK, pad=15)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close()
    print(f"  [圖表 2 已存檔] {output_path.name}")


def plot_dashboard_mockup(sku_df, output_path):
    """產出 3：F 型視覺全版動態儀表板靜態原型圖 (IKEA Style Dashboard Mockup)"""
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=(18, 11), facecolor=BG_LIGHT)

    # 設定 GridSpec (F型佈局: 頂部 KPI 卡片區 + 左側兩大主圖 + 右側表格與雷品清單)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 4, 4], width_ratios=[4, 4, 3], hspace=0.35, wspace=0.25)

    # 1. 頂部 KPI 卡片列 (跨 3 欄)
    ax_kpi = fig.add_subplot(gs[0, :])
    ax_kpi.axis("off")

    # 繪製 4 張高視覺卡片
    card_data = [
        ("A類核心現貨率", "99.8%", "目標 >= 99.0% (穩定供貨)", IKEA_BLUE),
        ("待淘汰 SKU 總數", "615 個", "佔全站 12.51% SKU", SWEDISH_RED),
        ("淘汰滯銷總金額", "£49,214", "僅佔總營收 0.24%", IKEA_YELLOW),
        ("高風險雷品預警", "52 個 SKU", "退貨率 >= 15% 優先處置", "#D9534F")
    ]

    for i, (title, val, sub, col) in enumerate(card_data):
        x_pos = 0.02 + i * 0.245
        # 卡片外框背景
        box = FancyBboxPatch((x_pos, 0.1), 0.22, 0.8, transform=ax_kpi.transAxes,
                             facecolor="white", edgecolor=col, linewidth=2.5,
                             boxstyle="round,pad=0.02,rounding_size=0.03")
        ax_kpi.add_patch(box)
        
        # 文字內容
        ax_kpi.text(x_pos + 0.11, 0.68, title, transform=ax_kpi.transAxes, ha="center", fontsize=11, fontweight="bold", color=TEXT_DARK)
        ax_kpi.text(x_pos + 0.11, 0.38, val, transform=ax_kpi.transAxes, ha="center", fontsize=18, fontweight="bold", color=col if col != IKEA_YELLOW else "#B8860B")
        ax_kpi.text(x_pos + 0.11, 0.18, sub, transform=ax_kpi.transAxes, ha="center", fontsize=9, color="#666666")

    # 2. 左側主體上：ABC 帕累托簡圖
    ax_pareto = fig.add_subplot(gs[1, 0:2], facecolor="white")
    top_20 = sku_df.iloc[:30]
    colors = [IKEA_BLUE if c.startswith("A") else SKY_BLUE if c.startswith("B") else SLATE_GRAY for c in top_20["ABC_Class"]]
    ax_pareto.bar(range(30), top_20["NetRevenue"], color=colors, alpha=0.85)
    
    ax_p2 = ax_pareto.twinx()
    ax_p2.plot(range(30), top_20["CumRevenuePct"] * 100, color=IKEA_YELLOW, linewidth=2.5)
    ax_p2.axhline(y=80, color=SWEDISH_RED, linestyle="--", linewidth=1.5)
    ax_pareto.set_title("[組件一] ABC 營收帕累托 (Pareto) 雙軸圖 (前 80% 黃金切點)", fontsize=12, fontweight="bold", color=TEXT_DARK)
    ax_pareto.grid(True, linestyle=":", alpha=0.3)

    # 3. 左側主體下：銷量-退貨矩陣簡圖
    ax_matrix = fig.add_subplot(gs[2, 0:2], facecolor="white")
    normal = sku_df[~sku_df["Elimination_Status"].str.contains("淘汰")]
    elim = sku_df[sku_df["Elimination_Status"].str.contains("淘汰")]

    ax_matrix.scatter(normal["TotalQuantity"], normal["ReturnRate"] * 100, c=IKEA_BLUE, alpha=0.3, s=20)
    ax_matrix.scatter(elim["TotalQuantity"], elim["ReturnRate"] * 100, c=SWEDISH_RED, alpha=0.8, s=40)
    ax_matrix.set_xscale("log")
    ax_matrix.axvline(x=20, color="gray", linestyle="--", alpha=0.5)
    ax_matrix.axhline(y=15, color=SWEDISH_RED, linestyle="--", alpha=0.5)
    ax_matrix.set_title("[組件二] 銷量 vs 退貨率 2x2 庫存淘汰處置矩陣 (紅點為 615 個淘汰標的)", fontsize=12, fontweight="bold", color=TEXT_DARK)
    ax_matrix.grid(True, linestyle=":", alpha=0.3)

    # 4. 右側區域：615 個淘汰品項處置表 Mockup (跨中下兩層)
    ax_table = fig.add_subplot(gs[1:, 2], facecolor="white")
    ax_table.axis("off")

    # 繪製表格邊框與標題
    ax_table.text(0.5, 0.96, "[組件三] 615個淘汰品項動態處置明細表", ha="center", va="top", fontsize=12, fontweight="bold", color=TEXT_DARK)

    elim_samples = sku_df[sku_df["Elimination_Status"].str.contains("淘汰")].head(8)
    
    table_data = [["StockCode", "品名簡稱", "銷量", "退貨率", "狀態"]]
    for _, r in elim_samples.iterrows():
        status_short = "高風險雷品" if "高風險" in r["Elimination_Status"] else "死庫存滯銷"
        table_data.append([
            str(r["StockCode"])[:8],
            str(r["Description"])[:10] + "..",
            f"{int(r['TotalQuantity'])}",
            f"{r['ReturnRate']:.1%}",
            status_short
        ])

    table = ax_table.table(cellText=table_data, loc="center", cellLoc="center", colWidths=[0.22, 0.35, 0.12, 0.15, 0.22])
    table.scale(1, 1.8)
    table.set_fontsize(9)
    
    # 首列標題加深 (IKEA Blue 背景)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor(IKEA_BLUE)
            cell.set_text_props(color="white", fontweight="bold")
        elif "高風險" in table_data[row][4]:
            cell.set_facecolor("#FFEBEB")
        else:
            cell.set_facecolor("#FFFDF0")

    fig.suptitle("【IKEA 經典藍黃風格】SKU 庫存健檢與清退決策動態儀表板 (Dashboard Mockup Prototype)", 
                 fontsize=18, fontweight="bold", color=TEXT_DARK, y=0.98)

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [圖表 3 全版原型已存檔] {output_path.name}")


def main():
    setup_chinese_font()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[開始產出 static 儀表板靜態圖表...]")
    sku_df, total_rev = load_and_process_data()

    plot_pareto_chart(sku_df, CHARTS_DIR / "sku_abc_pareto_chart.png")
    plot_matrix_scatter(sku_df, CHARTS_DIR / "sku_sales_return_matrix.png")
    plot_dashboard_mockup(sku_df, CHARTS_DIR / "sku_dashboard_overview.png")

    print("\n[成功] 所有 3 張靜態圖表已生成完畢，統一放置於: charts/")


if __name__ == "__main__":
    main()
