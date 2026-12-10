"""Step 03: Getting Started with pandas (Chapters 5.1, 5.2, 5.3).

BU FAYLIN TAM ZƏNCİRİ (Böyük mənzərə):
- `run()` əvvəlcə Step 01-in yüklədiyi `sales_q1` cədvəlini götürür (tək işlədiləndə özü `data_raw/sales_q1.csv`-dən oxuyur).
- Sonra bu `sales_df` cədvəlini 3 ayrı funksiyaya (`select_and_align`, `apply_sort_and_rank`, `compute_descriptive_stats`)
  göndərir, əlavə olaraq `build_core_objects()` ilə təməl Series/DataFrame/Index qurur və hamısını `state["pandas_core"]`-ə yığır.
"""

import pandas as pd  # Bu fayldakı bütün Series, DataFrame və statistika əməliyyatları üçün lazımdır


# [5.1 Series, DataFrame, Index Objects] & [5.2 Reindexing, Dropping]
def build_core_objects() -> dict:
    """YEKUN MƏQSƏD: Təməl `budgets` (Series), `kpis` (DataFrame) və təmizlənmiş `trimmed_kpis`
    obyektlərini qurub `run()`-a qaytarmaq."""

    # 1. 3 bölgəlik `budgets` yaradırıq -> aşağıda həm `kpis` ilə fərqini tapmaqda, həm də `reindex`-də istifadə olunacaq.
    budgets = pd.Series([18000, 14500, 16000], index=["North", "South", "East"], name="budget")
    # 2. 4 bölgəlik `kpis` cədvəli yaradırıq -> aşağıda `missing_regions` tapmaq və `trimmed_kpis` düzəltmək üçün lazımdır.
    kpis = pd.DataFrame(
        {"orders": [120, 95, 110, 88], "returns": [4, 2, 5, 3]},
        index=["North", "South", "East", "West"],
    )

    # 3. `budgets.index`-i dəyişməyə cəhd edib `immutable_verified` nəticəsini alırıq -> aşağıdakı print()-də göstərilir.
    immutable_verified = False
    try:
        budgets.index[0] = "Central"
    except TypeError:
        immutable_verified = True
    # 4. `kpis` və `budgets` indekslərini müqayisə edib əskik bölgəni ('West') tapırıq -> print()-də göstərilir.
    missing_regions = kpis.index.difference(budgets.index)

    # 5. Yuxarıda əskik olduğunu gördüyümüz 'West'-i `budgets`-ə əlavə edib yerinə 0 yazırıq (`reindexed_zero`).
    reindexed_zero = budgets.reindex(["North", "South", "East", "West"], fill_value=0)
    # 6. Aralıqlı kiçik bir seriyanı 0..4 indeksinə genişləndirib `.ffill()` ilə doldururuq -> print()-də son dəyər yoxlanılır.
    monthly = pd.Series([100.0, 140.0], index=[0, 3]).reindex(range(5)).ffill()
    # 7. ZƏNCİRİN NƏTİCƏSİ: Yuxarıdakı `kpis`-dən 'West' sətrini və 'returns' sütununu silib `trimmed_kpis` alırıq (return olunur).
    trimmed_kpis = kpis.drop(index=["West"]).drop(columns=["returns"])

    print(
        f"  [5.1/5.2] Index immutable={immutable_verified}, "
        f"diff={list(missing_regions)}, reindexed_west={reindexed_zero['West']}, "
        f"ffill_last={monthly.iloc[-1]}, trimmed shape={trimmed_kpis.shape}"
    )
    # 8. Qurulan əsas obyektləri `run()`-a qaytarırıq.
    return {"budgets": budgets, "kpis": kpis, "trimmed_kpis": trimmed_kpis}


# [5.2 Indexing/Selection, Arithmetic, Data Alignment]
def select_and_align(sales_df: pd.DataFrame) -> dict:
    """YEKUN MƏQSƏD: `run()`-dan gələn `sales_df` üzərində təhlükəsiz seçim/dəyişiklik edib,
    sonra iki qismən kəsişən cədvəli toplayıb xərci çıxaraq yekun `net_rev` cədvəlini qaytarmaq."""

    # 1. `sales_df`-in kopyasını (`df`) alırıq ki, aşağıda boş endirimləri 0 edəndə `state["sales_q1"]` dəyişməsin.
    df = sales_df.copy()

    # 2. Yuxarıdakı `df`-dən 4 fərqli metodla (.loc, .iloc, .at, .iat) kəsik və tək dəyər çıxarırıq -> aşağıdakı print()-ə gedir.
    first_slice = df.loc[0:3, ["order_id", "region", "unit_price"]]
    pos_slice = df.iloc[:3, :4]
    first_order = df.at[0, "order_id"]
    first_qty = df.iat[0, 7]
    # 3. `df`-dəki boş endirimləri `.loc` ilə təhlükəsiz şəkildə 0.0 edirik (zəncirvari indeks xətası olmadan).
    df.loc[df["discount"].isna(), "discount"] = 0.0

    # 4. İki fərqli dövr/bölgə cədvəli (`q1_rev` və `q2_rev`) yaradırıq -> növbəti sətirdə toplayıb `combined_rev` almaq üçün.
    q1_rev = pd.DataFrame({"Jan": [500, 400], "Feb": [600, 450]}, index=["North", "South"])
    q2_rev = pd.DataFrame({"Feb": [50, 30], "Mar": [700, 520]}, index=["North", "East"])
    # 5. Yuxarıdakı 2 cədvəli `fill_value=0` ilə toplayıb `combined_rev` alırıq -> bu cədvəl növbəti sətirdə xərc çıxmaq üçün işlənəcək.
    combined_rev = q1_rev.add(q2_rev, fill_value=0)

    # 6. Hər bölgənin sabit xərcini (`regional_cost`) yaradırıq -> növbəti sətirdə `combined_rev`-dən çıxmaq üçün.
    regional_cost = pd.Series({"North": 100, "South": 80, "East": 90})
    # 7. ZƏNCİRİN NƏTİCƏSİ: `combined_rev`-dən `regional_cost`-u sətir üzrə çıxıb yekun xalis gəlir (`net_rev`) alırıq.
    net_rev = combined_rev.sub(regional_cost, axis="index")

    print(
        f"  [5.2] loc={first_slice.shape}, iloc={pos_slice.shape}, "
        f"at={first_order}, iat={first_qty}, aligned shape={net_rev.shape}"
    )
    # 8. Həm birləşmiş, həm də xalis gəlir cədvəlini `run()`-a qaytarırıq.
    return {"combined_rev": combined_rev, "net_rev": net_rev}


# [5.2 Function Application, Sorting, Ranking, Duplicate Labels]
def apply_sort_and_rank(sales_df: pd.DataFrame) -> dict:
    """YEKUN MƏQSƏD: `sales_df`-in ədədi hissəsindən təmiz 10 sətirlik `numeric` cədvəli çıxarıb,
    onun üzərində formatlama, sıralama (`sorted`) və reytinq (`rank`) hesablayıb `run()`-a qaytarmaq."""

    # 1. `sales_df`-dən 3 ədədi sütunun boşsuz ilk 10 sətrini ayırırıq -> bu funksiyadakı BÜTÜN sonrakı əməliyyatlar bu `numeric` üzərində işləyir!
    numeric = sales_df[["quantity", "unit_price", "discount"]].dropna().head(10)

    # 2. Yuxarıdakı `numeric`-ə 3 fərqli funksiya tətbiqi edirik (apply, Series.map, DataFrame.map) -> nəticələr aşağıdakı print()-ə gedir.
    col_ranges = numeric.apply(lambda col: col.max() - col.min())
    price_tags = numeric["unit_price"].map(lambda val: f"${val:.2f}")
    formatted_grid = numeric.map(lambda val: f"{val:.1f}")

    # 3. `numeric`-i əvvəl dəyərlərə görə (`sorted_by_price`), sonra onu yenidən indeksə görə (`sorted_idx`) sıralayırıq (return olunacaq).
    sorted_by_price = numeric.sort_values(by=["unit_price", "quantity"], ascending=[False, True])
    sorted_idx = sorted_by_price.sort_index()
    # 4. `numeric["unit_price"]` sütununa ən bahadan başlayaraq sıx reytinq (`price_rank`) veririk (return olunacaq).
    price_rank = numeric["unit_price"].rank(method="dense", ascending=False)

    # 5. Təkrarlanan 'A' etiketli kiçik bir Series yaradırıq -> print()-də `is_unique` və `dup['A']` uzunluğunu yoxlamaq üçün.
    dup_series = pd.Series([10, 20, 30], index=["A", "A", "B"])
    print(
        f"  [5.2] ranges={col_ranges.to_dict()}, top_price_tag={price_tags.iloc[0]}, "
        f"formatted_cell={formatted_grid.iloc[0, 1]}, dup.is_unique={dup_series.index.is_unique}, "
        f"len(dup['A'])={len(dup_series['A'])}"
    )
    # 6. Sıralanmış cədvəli, qiymət reytinqini və təkrarlıq yoxlamasını `run()`-a qaytarırıq.
    return {"sorted": sorted_idx, "rank": price_rank, "dup_unique": dup_series.index.is_unique}


# [5.3 Summarizing and Computing Descriptive Statistics]
def compute_descriptive_stats(sales_df: pd.DataFrame) -> dict:
    """YEKUN MƏQSƏD: `sales_df` üzərində bütün əsas təsviri statistika cədvəllərini (`summary`, `corr`, `cov`,
    `corrwith`, `branch_counts`) hesablayıb `run()`-a qaytarmaq."""

    # 1. `sales_df`-dən 3 ədədi sütunu (`numeric`) ayırırıq -> aşağıdakı bütün statistika və korrelyasiyalar bunun üzərində hesablanacaq.
    numeric = sales_df[["quantity", "unit_price", "discount"]]
    # 2. `numeric` üzərindən xülasə cədvəli, skipna fərqi, min/maks indeksləri və kümülativ cəm çıxarırıq.
    summary = numeric.describe()
    sum_skip = numeric["unit_price"].sum(skipna=True)
    sum_keep_na = numeric["unit_price"].sum(skipna=False)
    max_idx = numeric["unit_price"].idxmax()
    min_idx = numeric["unit_price"].idxmin()
    cum_qty = numeric["quantity"].fillna(0).cumsum()

    # 3. Eyni `numeric` cədvəlindən korrelyasiya, kovariasiya və `quantity` ilə korrelyasiya çıxarırıq (sonda return olunacaq).
    corr_matrix = numeric.corr()
    cov_matrix = numeric.cov()
    corr_with_qty = numeric.corrwith(numeric["quantity"])

    # 4. İndi `sales_df`-in mətn sütunlarına (`region`, `branch`) baxırıq: unikal dəyərlər, filial tezlikləri, siyahı yoxlaması və kodlaşdırma.
    unique_regions = sales_df["region"].unique()
    branch_counts = sales_df["branch"].value_counts()
    is_north_branch = sales_df["branch"].isin(["North-A", "North-B"])
    branch_codes = pd.Index(["North-A", "North-B", "South-A", "East-A", "West-A"]).get_indexer(
        sales_df["branch"].head(5)
    )

    print(
        f"  [5.3] sum(skipna=True)={sum_skip:.1f}, skipna=False={sum_keep_na}, "
        f"idxmax={max_idx}, idxmin={min_idx}, cum_qty_end={cum_qty.iloc[-1]:.0f}"
    )
    print(
        f"  [5.3] unique_regions={len(unique_regions)}, top_branch={branch_counts.index[0]}, "
        f"north_rows={is_north_branch.sum()}, get_indexer={branch_codes.tolist()}"
    )
    # 5. Hesablanan 5 statistika nəticəsini `run()`-a qaytarırıq.
    return {
        "summary": summary,
        "corr": corr_matrix,
        "cov": cov_matrix,
        "corrwith": corr_with_qty,
        "branch_counts": branch_counts,
    }


def _load_fallback_sales() -> pd.DataFrame:
    """KÖMƏKÇİ: Yalnız Step 03 təkbaşına işlədiləndə `run()` bu funksiyanı çağırıb `sales_q1.csv`-ni diskdən oxuyur."""
    return pd.read_csv("data_raw/sales_q1.csv", skiprows=2, na_values=["N/A", "-"])


def run(context: dict | None = None) -> dict:
    """ORCHESTRATOR: `sales_q1` cədvəlini tapıb bu fayldakı funksiyalara ötürür və nəticələri `state["pandas_core"]`-ə yığır."""

    state = {} if context is None else context
    # 1. Əgər `main.py` əvvəl Step 01-i işlədibsə, hazır `state["sales_q1"]`-i götürürük; yoxsa `_load_fallback_sales()` ilə diskdən oxuyuruq.
    sales_df = state["sales_q1"] if "sales_q1" in state else _load_fallback_sales()

    # 2. Yuxarıdakı 4 funksiyanı çağırırıq; son 3 funksiya hamısı eyni `sales_df`-dən istifadə edir.
    core = build_core_objects()
    aligned = select_and_align(sales_df)
    ranked = apply_sort_and_rank(sales_df)
    stats = compute_descriptive_stats(sales_df)

    # 3. Bütün nəticələri `state["pandas_core"]` altına yığıb `main.py`-a qaytarırıq.
    state["pandas_core"] = {"core": core, "aligned": aligned, "ranked": ranked, "stats": stats}
    print(f"[Step 03] pandas core checks complete on {len(sales_df)} rows")
    return state


if __name__ == "__main__":
    run()
