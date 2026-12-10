"""Step 06: Data Aggregation and Group Operations (Chapters 10.1-10.5).

BU FAYLIN TAM ZƏNCİRİ (Böyük mənzərə):
- Step 05-in hazırladığı `state["enriched_sales"]` cədvəlini götürür (tək işlədiləndə özü Step 05-i çağırıb alır).
- Bu vahid `df` cədvəlini 4 analiz funksiyasına göndərir:
  1. `explore_groupby_mechanics(df)` -> bölgə/zona/səviyyə qruplaşdırmalarını çıxarır.
  2. `aggregate_sales_metrics(df)` -> `.agg()` ilə kateqoriya və bölgə KPI cədvəllərini çıxarır.
  3. `apply_split_combine_patterns(df)` -> kvartil, çəkili orta, korrelyasiya və (varsa) OLS reqressiyasını çıxarır.
  4. `normalize_and_export_pivots(df)` -> z-balını yoxlayıb YEKUN `output/final_report.xlsx` Excel hesabatını yazır!
"""

import os  # `output/` qovluğunu yoxlamaq və hesabat yolunu qurmaq üçün
import numpy as np  # 3-cü funksiyada `np.nan` və çəkili orta (`np.average`) üçün
import pandas as pd  # GroupBy, pivot_table, crosstab və ExcelWriter üçün
import step05_wrangling  # Bu fayl tək işlədiləndə `enriched_sales` cədvəlini hazırlamaq üçün

# 4-cü funksiya (`normalize_and_export_pivots`) yekun Excel hesabatını məhz bu ünvana yazacaq
OUTPUT_REPORT = os.path.join("output", "final_report.xlsx")


def _peak_to_peak(arr: pd.Series) -> float:
    """KÖMƏKÇİ: Aşağıdakı `aggregate_sales_metrics()` funksiyası bu funksiyanı `.agg([..., ("spread", _peak_to_peak)])`
    içinə ötürür ki, hər kateqoriyanın ən böyük və ən kiçik sifariş fərqi hesablansın."""
    return float(arr.max() - arr.min())


# [10.1 How to Think About Group Operations]
def explore_groupby_mechanics(df: pd.DataFrame) -> dict:
    """YEKUN MƏQSƏD: `enriched_sales` (`df`) üzərində 4 fərqli üsulla qruplaşdırma aparıb nəticələri `run()`-a qaytarmaq."""

    # 1. `df`-i bölgələrə görə dövr edib hər bölgənin sifariş sayını (`region_sizes`) yığırıq -> print() və return-a gedir.
    region_sizes = {
        str(name): len(group) for name, group in df.groupby("region", observed=True)
    }

    # 2. 4 bölgəni 2 iri zonaya bağlayan `zone_map` lüğəti qururuq -> dərhal növbəti sətirdə `groupby(zone_map)`-ə göndərilir!
    zone_map = {
        "North": "North-East",
        "East": "North-East",
        "South": "South-West",
        "West": "South-West",
    }
    zone_totals = df.set_index(df["region"].astype(str))["order_total"].groupby(zone_map).sum()

    # 3. `category` adının hərf sayına (`len`) görə qruplaşdırırıq -> print()-də qrup sayını yoxlamaq üçün.
    by_name_len = df.set_index(df["category"].astype(str))["order_total"].groupby(len).sum()

    # 4. MultiIndex qurub `level="region"` üzrə cəm alırıq (`multi_level`) -> return olunur.
    multi_level = (
        df.set_index(["region", "category"])
        .groupby(level="region", observed=True)["order_total"]
        .sum()
    )

    print(
        f"  [10.1] region_sizes={region_sizes}, zones={zone_totals.round(1).to_dict()}, "
        f"len_groups={len(by_name_len)}, level_groups={len(multi_level)}"
    )
    return {
        "region_sizes": region_sizes,
        "zone_totals": zone_totals,
        "multi_level": multi_level,
    }


# [10.2 Data Aggregation]
def aggregate_sales_metrics(df: pd.DataFrame) -> dict:
    """YEKUN MƏQSƏD: `df`-dən 3 fərqli aqreqasiya cədvəli (`category_stats`, `multi_col_stats`, `flat_region`)
    çıxarıb `run()`-a qaytarmaq."""

    # 1. Kateqoriya üzrə `order_total`-a 3 funksiya (o cümlədən yuxarıda yazdığımız `_peak_to_peak`) tətbiq edirik.
    category_stats = df.groupby("category", observed=True)["order_total"].agg(
        [("mean_rev", "mean"), ("total_rev", "sum"), ("spread", _peak_to_peak)]
    )
    # 2. Bölgə üzrə 3 müxtəlif sütuna özünə uyğun funksiyalar tətbiq edib `multi_col_stats` alırıq.
    multi_col_stats = df.groupby("region", observed=True).agg(
        {"order_total": ["sum", "mean"], "quantity": "sum", "discount": "max"}
    )
    # 3. `as_index=False` ilə düz cədvəl (`flat_region`) çıxarırıq.
    flat_region = df.groupby("region", observed=True, as_index=False)["order_total"].sum()

    print(
        f"  [10.2] category_stats={category_stats.shape}, "
        f"multi_col={multi_col_stats.shape}, as_index_false={flat_region.shape}"
    )
    return {
        "category_stats": category_stats,
        "multi_col_stats": multi_col_stats,
        "flat_region": flat_region,
    }


# [10.3 Apply: General split-apply-combine]
def apply_split_combine_patterns(df: pd.DataFrame) -> dict:
    """YEKUN MƏQSƏD: `df` üzərində `.apply()` ilə 6 real analitik şablonu (kvantil, qrup fillna,
    qrup sampling, çəkili orta, qrup korrelyasiyası, opsional OLS) hesablayıb `run()`-a qaytarmaq."""

    # 1. `order_total`-ı 4 kvartilə (`quartiles`) bölürük -> dərhal növbəti sətirdə `groupby(quartiles)` bu qruplar üzrə min/max/count/mean hesablayır.
    quartiles = pd.qcut(df["order_total"], 4)
    bucket_stats = (
        df["order_total"]
        .groupby(quartiles, observed=True)
        .apply(lambda g: pd.Series({"min": g.min(), "max": g.max(), "count": g.count(), "mean": g.mean()}))
        .unstack()
    )

    # 2. `df`-i pozmamaq üçün kiçik `temp` kopyası alıb 3 boşluq qoyuruq -> sonra hər kateqoriyanın öz ortalaması ilə doldurub (`filled_discount`) boş qalmadığını print()-də yoxlayırıq.
    temp = df[["category", "discount"]].copy()
    temp.iloc[:3, temp.columns.get_loc("discount")] = np.nan
    filled_discount = temp.groupby("category", observed=True, group_keys=False)["discount"].apply(
        lambda s: s.fillna(s.mean())
    )

    # 3. Hər bölgədən 2 təsadüfi sifariş seçirik -> `sampled` kimi return olunur.
    sampled = df.groupby("region", observed=True, group_keys=False)[
        ["order_id", "order_total"]
    ].apply(lambda g: g.sample(min(len(g), 2), random_state=42))

    # 4. Hər bölgənin satış sayına görə çəkili orta qiymətini hesablayırıq -> `weighted_price` kimi return olunur.
    weighted_price = df.groupby("region", observed=True)[["unit_price", "quantity"]].apply(
        lambda g: float(np.average(g["unit_price"], weights=g["quantity"]))
    )

    # 5. Hər kateqoriyada endirim ilə satış sayı arasındakı korrelyasiyanı hesablayırıq -> `group_corr` kimi return olunur.
    group_corr = df.groupby("category", observed=True)[["discount", "quantity"]].apply(
        lambda g: float(g["discount"].corr(g["quantity"]))
    )

    # 6. Əgər əlavə `statsmodels` paketi varsa, hər bölgə üçün `_regress_qty_on_discount` ilə OLS xətti əmsallarını (`ols_slopes`) hesablayırıq.
    ols_slopes = None
    try:
        import statsmodels.api as sm

        def _regress_qty_on_discount(group: pd.DataFrame) -> pd.Series:
            y = group["quantity"].astype("float64")
            x = sm.add_constant(group["discount"].astype("float64"))
            return sm.OLS(y, x).fit().params

        ols_slopes = df.groupby("region", observed=True)[["quantity", "discount"]].apply(
            _regress_qty_on_discount
        )
        print(f"  [10.3] OLS slopes computed for {len(ols_slopes)} regions")
    except ImportError:
        print("  [10.3] Optional 'statsmodels' not installed -> skipped OLS group regression")

    print(
        f"  [10.3] buckets={bucket_stats.shape}, group_fillna_na={int(filled_discount.isna().sum())}, "
        f"sampled={len(sampled)}, weighted_price={weighted_price.round(1).to_dict()}"
    )
    return {
        "bucket_stats": bucket_stats,
        "sampled": sampled,
        "weighted_price": weighted_price,
        "group_corr": group_corr,
        "ols_slopes": ols_slopes,
    }


# [10.4 Group Transforms and Unwrapped GroupBys] & [10.5 Pivot Tables and Cross-Tabulation]
def normalize_and_export_pivots(df: pd.DataFrame, output_path: str = OUTPUT_REPORT) -> dict:
    """YEKUN MƏQSƏD: Bölgə z-ballarını iki üsulla yoxlamaq, sonra `pivot` və `crosstab` cədvəllərini qurub
    LAYİHƏNİN YEKUN EXCEL HESABATINA (`output/final_report.xlsx`) yazmaq!"""

    # 1. `grouped` qrup obyektini bir dəfə yaradırıq -> dərhal növbəti 2 sətirdə hər iki z-bal üsulunda işlənəcək.
    grouped = df.groupby("region", observed=True)["order_total"]
    z_transform = grouped.transform(lambda x: (x - x.mean()) / x.std())
    z_unwrapped = (df["order_total"] - grouped.transform("mean")) / grouped.transform("std")
    # 2. İki üsul arasındakı fərqi (`max_diff`) hesablayıb print()-də 0-a bərabər olduğunu təsdiqləyirik.
    max_diff = float((z_transform - z_unwrapped).abs().max())

    # 3. `pivot` (bölgə x kateqoriya gəlir cəmi) və `crosstab` (sifariş sayları) qururuq ->
    #    dərhal aşağıdakı `ExcelWriter` bloku bu 2 cədvəli Excel faylının 2 ayrı vərəqinə yazacaq!
    pivot = pd.pivot_table(
        df,
        values="order_total",
        index="region",
        columns="category",
        aggfunc="sum",
        margins=True,
        observed=True,
    ).round(2)
    crosstab = pd.crosstab(df["region"], df["category"], margins=True)

    # 4. ZƏNCİRİN YEKUN ÇIXIŞI: `output/final_report.xlsx` faylını yaradır və 2 vərəqi içinə yazır!
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        pivot.to_excel(writer, sheet_name="Revenue_Pivot")
        crosstab.to_excel(writer, sheet_name="Order_Crosstab")

    print(
        f"  [10.4/10.5] z-score max diff={max_diff:.2e}, "
        f"pivot={pivot.shape}, crosstab={crosstab.shape}"
    )
    return {"z_max_diff": max_diff, "pivot": pivot, "crosstab": crosstab}


def run(context: dict | None = None) -> dict:
    """ORCHESTRATOR: Step 05-in `enriched_sales` cədvəlini götürüb 4 analiz funksiyasına paylayır və Excel hesabatı çıxarır."""

    state = {} if context is None else context
    # 1. Əsas cədvəli (`df`) tapırıq: əvvəl Step 05-in `enriched_sales`-i, yoxdursa Step 04-ün `cleaned_sales`-i, heç biri yoxdursa Step 05-i özümüz işlədirik.
    df = state.get("enriched_sales")
    if df is None:
        df = state.get("cleaned_sales")
    if df is None:
        state = step05_wrangling.run(state)
        df = state["enriched_sales"]

    # 2. Hazır `df`-i ardıcıl olaraq bu fayldakı 4 funksiyaya ötürürük.
    mechanics = explore_groupby_mechanics(df)
    metrics = aggregate_sales_metrics(df)
    applied = apply_split_combine_patterns(df)
    pivots = normalize_and_export_pivots(df, OUTPUT_REPORT)

    # 3. Bütün analiz nəticələrini `state["aggregations"]`-ə yığıb `main.py`-a qaytarırıq.
    state["aggregations"] = {
        "mechanics": mechanics,
        "metrics": metrics,
        "applied": applied,
        "pivots": pivots,
    }
    print(f"[Step 06] Aggregations complete; report saved to {OUTPUT_REPORT}")
    return state


if __name__ == "__main__":
    run()
