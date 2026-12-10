"""Step 07: Plotting and Visualization (Chapters 9.1, 9.2).

BU FAYLIN TAM ZƏNCİRİ (Böyük mənzərə):
- Step 05-in hazırladığı `state["enriched_sales"]` cədvəlini götürür (tək işlədiləndə özü Step 05-i çağırıb alır).
- Əvvəl `configure_plot_style()` ilə bütün şəkillər üçün ortaq görünüş ayarlarını qurur.
- Sonra həmin `df` cədvəlini 4 qrafik funksiyasına göndərib `output/charts/` qovluğunda 5 hazır PNG qrafik yaradır!
"""

import os  # `output/charts/` qovluğunu yaratmaq və PNG fayl yollarını qurmaq üçün
import matplotlib.pyplot as plt  # Qrafik fiqurlarını yaratmaq, qeyd qoymaq (`annotate`) və PNG saxlamaq üçün
import pandas as pd  # Qrafikdən əvvəl cədvəli qruplaşdırmaq və `.plot.bar()` çəkmək üçün
import seaborn as sns  # Histoqram+KDE, `regplot` və `catplot` çəkmək üçün
import step05_wrangling  # Bu fayl tək işlədiləndə `enriched_sales` cədvəlini hazırlamaq üçün

# Aşağıdakı bütün qrafik funksiyaları PNG fayllarını bu qovluğa yazacaq
CHARTS_DIR = os.path.join("output", "charts")


# [9.1 Matplotlib Configuration] & [9.2 Seaborn Styling]
def configure_plot_style() -> None:
    """ADDIM 1: `run()` bütün qrafikləri çəkməzdən əvvəl bu funksiyanı çağırır ki,
    aşağıdakı 5 qrafikin hamısı eyni ölçü, şrift və ağ tor (whitegrid) dizaynında çıxsın."""
    plt.rc("figure", figsize=(10, 6))
    plt.rc("font", size=10)
    sns.set_style("whitegrid")


# [9.1 Figures, Subplots, Ticks, Labels, Legends, Annotations, Saving]
def plot_monthly_revenue_line(df: pd.DataFrame, charts_dir: str = CHARTS_DIR) -> str:
    """QRAFİK 1: `df`-dən aylıq filial gəlirlərini hesablayıb pik nöqtəsi işarələnmiş `01_monthly_revenue.png` çıxarır."""

    # 1. `order_date`-dən `year_month` çıxarırıq -> dərhal növbəti sətirdə aylara görə qruplaşdırmaq üçün lazımdır.
    plot_df = df.copy()
    plot_df["year_month"] = plot_df["order_date"].str[:7]
    # 2. Ay x filial gəlir cədvəlini (`monthly`) qururuq -> aşağıdakı dövr hər sütunu (`branch`) bir xətt kimi çəkəcək!
    monthly = (
        plot_df.groupby(["year_month", "branch"], observed=True)["order_total"]
        .sum()
        .unstack(fill_value=0.0)
        .sort_index()
    )

    # 3. Boş qrafik lövhəsi (`fig`, `ax`), xətt stilləri və X koordinatlarını (`x_positions`) hazırlayırıq.
    fig, ax = plt.subplots()
    styles = [
        ("tab:blue", "o", "-"),
        ("tab:orange", "s", "--"),
        ("tab:green", "^", "-."),
        ("tab:red", "d", ":"),
        ("tab:purple", "v", "-"),
    ]
    x_positions = list(range(len(monthly.index)))

    # 4. `monthly` cədvəlindəki hər filial sütununu `ax` üzərinə ayrıca xətt kimi çəkirik.
    for idx, branch in enumerate(monthly.columns):
        color, marker, linestyle = styles[idx % len(styles)]
        ax.plot(
            x_positions,
            monthly[branch].values,
            color=color,
            marker=marker,
            linestyle=linestyle,
            label=str(branch),
        )

    # 5. Yuxarıdakı `x_positions` və `monthly.index`-ə əsasən ox yazılarını, başlıqları və açarı (legend) əlavə edirik.
    ax.set_xticks(x_positions)
    ax.set_xticklabels(list(monthly.index), rotation=30)
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.set_title("Monthly Revenue by Branch")
    ax.legend(loc="best")

    # 6. `monthly` cədvəlindən pik filialı, pik ayı və (peak_x, peak_y) koordinatını tapırıq -> dərhal `ax.annotate()`-ə göndərilir!
    peak_branch = monthly.max().idxmax()
    peak_month = monthly[peak_branch].idxmax()
    peak_x = list(monthly.index).index(peak_month)
    peak_y = float(monthly.loc[peak_month, peak_branch])
    ax.annotate(
        f"Peak: {peak_branch} ({peak_y:.0f})",
        xy=(peak_x, peak_y),
        xytext=(max(0, peak_x - 1), peak_y * 1.05),
        arrowprops={"facecolor": "black", "headwidth": 4, "width": 1.5, "headlength": 4},
    )

    # 7. ZƏNCİRİN YEKUN ÇIXIŞI: Qrafiki PNG faylına yazıb bağlayır və fayl yolunu `run()`-a qaytarırıq.
    out_path = os.path.join(charts_dir, "01_monthly_revenue.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# [9.2 Bar Plots with pandas and Seaborn]
def plot_category_bars(df: pd.DataFrame, charts_dir: str = CHARTS_DIR) -> str:
    """QRAFİK 2: `df`-dən bölgə x kateqoriya cədvəli qurub həm qruplaşdırılmış, həm yığılmış sütunları
    `02_region_category_bars.png` faylına yazır."""

    # 1. `reg_cat` xülasə matrisini qururuq -> dərhal aşağıda həm sol (`axes[0]`), həm sağ (`axes[1]`) qrafikə veriləcək.
    reg_cat = (
        df.groupby(["region", "category"], observed=True)["order_total"]
        .sum()
        .unstack(fill_value=0.0)
    )

    # 2. Yan-yana 2 boş panel yaradıb `reg_cat`-i solda qruplaşdırılmış, sağda yığılmış (`stacked=True`) çəkirik.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    reg_cat.plot.bar(ax=axes[0], alpha=0.85)
    axes[0].set_title("Grouped Revenue by Region & Category")
    axes[0].set_ylabel("Revenue")

    reg_cat.plot.bar(stacked=True, ax=axes[1], alpha=0.85)
    axes[1].set_title("Stacked Revenue by Region & Category")
    axes[1].set_ylabel("Revenue")

    # 3. Şəkli diskə yazıb bağlayır və yolunu `run()`-a qaytarırıq.
    out_path = os.path.join(charts_dir, "02_region_category_bars.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# [9.2 Histograms, Density Plots, Scatter/Regression Plots]
def plot_distribution_and_regression(df: pd.DataFrame, charts_dir: str = CHARTS_DIR) -> dict:
    """QRAFİK 3 və 4: `df`-dən məbləğ paylanmasını (`03_order_distribution.png`) və endirim-say reqressiyasını
    (`04_discount_vs_qty.png`) çəkib yollarını `run()`-a qaytarır."""

    # 1. QRAFİK 3: `df["order_total"]` sütununu boşsuz float64-ə çevirib `sns.histplot(..., kde=True)` ilə çəkir və saxlayırıq.
    fig1, ax1 = plt.subplots()
    sns.histplot(df["order_total"].dropna().astype("float64"), bins=15, kde=True, ax=ax1)
    ax1.set_title("Order Total Distribution (Histogram + KDE)")
    ax1.set_xlabel("Order Total")
    dist_path = os.path.join(charts_dir, "03_order_distribution.png")
    fig1.savefig(dist_path, dpi=150)
    plt.close(fig1)

    # 2. QRAFİK 4: Yalnız `discount` və `quantity` sütunlarından təmiz `reg_df` hazırlayırıq -> `sns.regplot()`-a ötürülüb saxlanır.
    reg_df = df[["discount", "quantity"]].dropna().astype("float64")
    fig2, ax2 = plt.subplots()
    sns.regplot(x="discount", y="quantity", data=reg_df, ax=ax2)
    ax2.set_title("Discount vs Quantity (Regression Plot)")
    reg_path = os.path.join(charts_dir, "04_discount_vs_qty.png")
    fig2.savefig(reg_path, dpi=150)
    plt.close(fig2)

    # 3. Hər iki şəklin yolunu `run()`-a qaytarırıq.
    return {"distribution": dist_path, "regression": reg_path}


# [9.2 Facet Grids and Categorical Data]
def plot_region_tier_facets(df: pd.DataFrame, charts_dir: str = CHARTS_DIR) -> str:
    """QRAFİK 5: Step 05-də yaratdığımız `order_tier` sütununu bölgələr üzrə ayrı panellərdə çəkib
    `05_region_tier_facets.png` faylına yazır."""

    # 1. Yalnız 3 lazımi sütunu götürüb `facet_df` hazırlayırıq -> növbəti sətirdə `sns.catplot()`-a göndərilir.
    facet_df = df[["region", "order_tier", "order_total"]].dropna().copy()
    facet_df["region"] = facet_df["region"].astype(str)
    facet_df["order_total"] = facet_df["order_total"].astype("float64")

    # 2. `col="region"` hər bölgəyə ayrıca sütun paneli açır; sonra `grid.figure` PNG kimi yadda saxlanır.
    grid = sns.catplot(
        x="order_tier",
        y="order_total",
        col="region",
        data=facet_df,
        kind="bar",
        height=4,
        aspect=0.9,
    )
    out_path = os.path.join(charts_dir, "05_region_tier_facets.png")
    grid.figure.savefig(out_path, dpi=150)
    plt.close(grid.figure)
    return out_path


def run(context: dict | None = None) -> dict:
    """ORCHESTRATOR: Step 05-dən `enriched_sales` alıb 5 qrafikin hamısını `output/charts/`-a çıxarır."""

    state = {} if context is None else context
    # 1. Qrafiklər üçün əsas cədvəli (`df`) tapırıq; tək icrada yoxdursa Step 05-i çağırıb hazırlayırıq.
    df = state.get("enriched_sales")
    if df is None:
        df = state.get("cleaned_sales")
    if df is None:
        state = step05_wrangling.run(state)
        df = state["enriched_sales"]

    # 2. Qovluğu və ümumi stili hazırlayıb eyni `df`-i bütün qrafik funksiyalarına göndəririk.
    os.makedirs(CHARTS_DIR, exist_ok=True)
    configure_plot_style()
    chart_paths = {
        "monthly_revenue": plot_monthly_revenue_line(df, CHARTS_DIR),
        "category_bars": plot_category_bars(df, CHARTS_DIR),
        "facets": plot_region_tier_facets(df, CHARTS_DIR),
    }
    chart_paths.update(plot_distribution_and_regression(df, CHARTS_DIR))
    plt.close("all")

    # 3. Yaranmış 5 PNG yolunu `state["chart_paths"]`-ə yazıb `main.py`-a qaytarırıq.
    state["chart_paths"] = chart_paths
    print(f"[Step 07] Saved {len(chart_paths)} charts into {CHARTS_DIR}/")
    return state


if __name__ == "__main__":
    run()
