"""台灣超市銷售 2025 數據分析與營運互動儀表板 (Streamlit App)。

根據 `上課用prompt/05儀表板上線_streamlit/Streamlit_App_Generator_Prompt.md`
與 `reports/data_card_taiwan_supermarket_sales_2025_practice.md` 規範：
- 採用 Streamlit + Plotly Express 打造高效互動式商業儀表板
- 嚴格遵守 AGENTS.md 數據契約（選定 `Sales` 作為營收單一真實來源）
- 模組化函數架構、@st.cache_data 效能快取、完整側邊欄動態篩選器
"""

from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# --- 專案路徑設定 ---
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "資料集" / "SuperMarket_Sales_2025" / "Taiwan_SuperMarket_Sales_2025_Practice.csv"

# --- 頁面配置 ---
st.set_page_config(
    page_title="台灣超市銷售 2025 數據分析儀表板",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 自訂 CSS 主題視覺 (IKEA 北歐風格調性) ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0051BA;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F9F9F7;
        border-left: 5px solid #0051BA;
        border-radius: 8px;
        padding: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .stMetric label {
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        color: #333333 !important;
    }
</style>
""", unsafe_allow_html=True)


# --- 數據加載與快取 ---
@st.cache_data
def load_data(file_path: Path) -> pd.DataFrame:
    """從指定 CSV 加載數據，並進行初步日期解析與欄位清洗"""
    if not file_path.exists():
        st.error(f"找不到數據集檔案：{file_path}")
        st.stop()

    df = pd.read_csv(file_path, encoding="utf-8-sig")
    
    # 日期轉型
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    
    # 填充類別欄位缺失值以防選單報錯
    cat_cols = ["Branch", "City", "Product line", "Customer type", "Membership_Level", 
                "Gender", "Age_Group", "Shopping_Period", "Store_Size", "Payment"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna("未標註")
            
    return df


# --- KPI 卡片模組 ---
def render_kpi_cards(df_filtered: pd.DataFrame):
    """繪製頂部核心監控 KPI 卡片組"""
    total_sales = df_filtered["Sales"].sum()
    total_invoices = df_filtered["Invoice ID"].nunique()
    avg_order_value = total_sales / total_invoices if total_invoices > 0 else 0
    
    # 計算有效評分平均 (過濾負數異常值)
    valid_ratings = df_filtered[df_filtered["Rating"] >= 0]["Rating"]
    avg_rating = valid_ratings.mean() if not valid_ratings.empty else 0

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="💵 總銷售額 (Sales)",
            value=f"NT$ {total_sales:,.0f}",
            delta=f"{len(df_filtered):,} 筆明細"
        )
    with col2:
        st.metric(
            label="🧾 總交易發票數 (Orders)",
            value=f"{total_invoices:,} 張",
            delta=f"{df_filtered['Branch'].nunique()} 個品牌通路"
        )
    with col3:
        st.metric(
            label="🛍️ 平均客單價 (AOV)",
            value=f"NT$ {avg_order_value:,.2f}"
        )
    with col4:
        st.metric(
            label="⭐ 顧客滿意度均分 (Rating)",
            value=f"{avg_rating:.2f} / 10.0",
            delta=f"{len(valid_ratings)} 筆有效評估"
        )


# --- 圖表模組 1：通路與門市績效 ---
def render_branch_performance(df_filtered: pd.DataFrame):
    """通路品牌營收與評分比較圖"""
    col1, col2 = st.columns(2)

    with col1:
        branch_sales = (
            df_filtered.groupby("Branch")["Sales"]
            .sum()
            .reset_index()
            .sort_values(by="Sales", ascending=False)
        )
        fig_bar = px.bar(
            branch_sales,
            x="Branch",
            y="Sales",
            title="7 大通路品牌總營收比較 (£/NT$)",
            labels={"Branch": "通路品牌", "Sales": "銷售總額 (Sales)"},
            color="Sales",
            color_continuous_scale="Blues",
            text_auto=".2s"
        )
        fig_bar.update_layout(xaxis_title="", yaxis_title="銷售總額", showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        product_sales = (
            df_filtered.groupby("Product line")["Sales"]
            .sum()
            .reset_index()
            .sort_values(by="Sales", ascending=True)
        )
        fig_pie = px.pie(
            product_sales,
            names="Product line",
            values="Sales",
            title="商品類別 (Product Line) 營收佔比",
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)


# --- 圖表模組 2：時段與促銷效益 ---
def render_period_and_promotion(df_filtered: pd.DataFrame):
    """購物時段與促銷活動回應分析"""
    col1, col2 = st.columns(2)

    with col1:
        period_order = ["早晨", "午餐", "下午", "晚餐", "夜間"]
        period_sales = (
            df_filtered.groupby("Shopping_Period")["Sales"]
            .mean()
            .reindex(period_order)
            .dropna()
            .reset_index()
        )
        fig_period = px.bar(
            period_sales,
            x="Shopping_Period",
            y="Sales",
            title="不同購物時段 (Shopping Period) 之平均交易金額",
            labels={"Shopping_Period": "購物時段", "Sales": "平均單筆 Sales"},
            color="Sales",
            color_continuous_scale="Teal",
            text_auto=".0f"
        )
        st.plotly_chart(fig_period, use_container_width=True)

    with col2:
        promo_df = df_filtered.copy()
        promo_df["Is_Promotion_Str"] = promo_df["Is_Promotion"].astype(str).map({"True": "有促銷", "False": "無促銷", "nan": "未標註"})
        fig_promo = px.box(
            promo_df,
            x="Is_Promotion_Str",
            y="Sales",
            color="Is_Promotion_Str",
            title="促銷活動 (Is Promotion) 對銷售金額之分布影響",
            labels={"Is_Promotion_Str": "促銷狀態", "Sales": "銷售額"},
            color_discrete_map={"有促銷": "#0051BA", "無促銷": "#8A9EA7", "未標註": "#E0E0E0"}
        )
        st.plotly_chart(fig_promo, use_container_width=True)


# --- 圖表模組 3：會員畫像與支付偏好 ---
def render_customer_insights(df_filtered: pd.DataFrame):
    """會員等級與支付方式交叉分析"""
    col1, col2 = st.columns(2)

    with col1:
        member_age = (
            df_filtered.groupby(["Membership_Level", "Age_Group"])["Sales"]
            .sum()
            .reset_index()
        )
        fig_sunburst = px.histogram(
            member_age,
            x="Membership_Level",
            y="Sales",
            color="Age_Group",
            barmode="group",
            title="會員等級 (Membership Level) x 年齡層營收分佈",
            labels={"Membership_Level": "會員等級", "Sales": "銷售總額", "Age_Group": "年齡層"}
        )
        st.plotly_chart(fig_sunburst, use_container_width=True)

    with col2:
        payment_df = (
            df_filtered.groupby("Payment")["Invoice ID"]
            .nunique()
            .reset_index()
        )
        fig_payment = px.pie(
            payment_df,
            names="Payment",
            values="Invoice ID",
            title="顧客支付方式 (Payment) 交易筆數比例",
            color_discrete_sequence=["#FFDA1A", "#0051BA", "#D9381E"]
        )
        st.plotly_chart(fig_payment, use_container_width=True)


# --- 主應用程式進入點 ---
def main():
    # 標題區
    st.markdown('<div class="main-header">🛒 台灣超市銷售 2025 數據分析與營運互動儀表板</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">基於 1,030 筆真實超市交易明細的動態商業智慧監控系統 | 數據來源：Taiwan_SuperMarket_Sales_2025_Practice.csv</div>', unsafe_allow_html=True)

    # 加載數據
    df_raw = load_data(DATA_PATH)

    # --- 側邊欄動態篩選器 ---
    st.sidebar.header("🔍 數據篩選與控制面板")

    # 1. 清洗數據關聯選項 (過濾髒數據)
    filter_dirty = st.sidebar.checkbox("過濾銷量負值與極端異常值 (Quantity > 0 & <= 100)", value=True)

    df_working = df_raw.copy()
    if filter_dirty:
        df_working = df_working[(df_working["Quantity"] > 0) & (df_working["Quantity"] <= 100)]

    # 2. 日期篩選
    min_date = df_working["Date"].min().date()
    max_date = df_working["Date"].max().date()
    date_range = st.sidebar.date_input(
        "選擇銷售日期範圍",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    # 3. 通路品牌多選
    all_branches = sorted(df_working["Branch"].unique().tolist())
    selected_branches = st.sidebar.multiselect("通路品牌 (Branch)", options=all_branches, default=all_branches)

    # 4. 門市城市多選
    all_cities = sorted(df_working["City"].unique().tolist())
    selected_cities = st.sidebar.multiselect("門市城市 (City)", options=all_cities, default=all_cities)

    # 5. 商品類別多選
    all_products = sorted(df_working["Product line"].unique().tolist())
    selected_products = st.sidebar.multiselect("商品類別 (Product Line)", options=all_products, default=all_products)

    # 6. 會員等級多選
    all_members = sorted(df_working["Membership_Level"].unique().tolist())
    selected_members = st.sidebar.multiselect("會員等級 (Membership)", options=all_members, default=all_members)

    # --- 資料過濾邏輯 ---
    if len(date_range) == 2:
        start_date, end_date = date_range
        df_filtered = df_working[
            (df_working["Date"].dt.date >= start_date) &
            (df_working["Date"].dt.date <= end_date) &
            (df_working["Branch"].isin(selected_branches)) &
            (df_working["City"].isin(selected_cities)) &
            (df_working["Product line"].isin(selected_products)) &
            (df_working["Membership_Level"].isin(selected_members))
        ]
    else:
        df_filtered = df_working

    # 資料筆數提醒
    st.sidebar.markdown(f"---")
    st.sidebar.info(f"📊 當前篩選筆數：**{len(df_filtered):,}** / {len(df_raw):,} 列")

    # --- 渲染 KPI 卡片 ---
    render_kpi_cards(df_filtered)
    st.markdown("---")

    # --- 分頁頁籤導覽 ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 通路與商品績效", 
        "⏰ 時段與促銷回應", 
        "👤 會員與支付畫像", 
        "🔍 原始資料探索與導出"
    ])

    with tab1:
        st.subheader("通路品牌與商品類別營收表現")
        render_branch_performance(df_filtered)

    with tab2:
        st.subheader("購物時段與促銷活動效益")
        render_period_and_promotion(df_filtered)

    with tab3:
        st.subheader("會員客群分佈與支付習慣")
        render_customer_insights(df_filtered)

    with tab4:
        st.subheader("篩選明細探索與 CSV 導出")
        st.dataframe(
            df_filtered[[
                "Invoice ID", "Date", "Branch", "City", "Store_Size", 
                "Product line", "Unit price", "Quantity", "Sales", 
                "Customer type", "Membership_Level", "Payment", "Rating"
            ]],
            use_container_width=True,
            height=400
        )
        
        # 下載按鈕
        csv_data = df_filtered.to_csv(index=False, encoding="utf-8-sig")
        st.download_button(
            label="📥 下載當前篩選數據 (CSV)",
            data=csv_data,
            file_name="filtered_supermarket_sales_2025.csv",
            mime="text/csv"
        )


if __name__ == "__main__":
    main()
