"""Step 05: Data Wrangling — Join, Combine, and Reshape (Chapters 8.1-8.3).

BU FAYLIN TAM ZƏNCİRİ (Böyük mənzərə):
- Step 01-dən gələn 6 ayrı cədvəli (`sales_q1`, `sales_q2`, `sales_patch`, `catalog`, `customers`, `suppliers`) götürür:
  1. `combine_and_merge_tables(...)` -> hamısını birləşdirib tək zəngin `enriched` cədvəli yaradır.
  2. `demo_hierarchical_index(enriched)` -> həmin `enriched` üzərində MultiIndex əməliyyatları edir.
  3. `reshape_long_and_wide(enriched)` -> həmin `enriched` üzərində stack/unstack/pivot/melt edir.
- ƏN VACİB NƏTİCƏ: `state["enriched_sales"]` yaradılır ki, növbəti 2 fayl — Step 06 (Excel hesabatı) və
  Step 07 (5 PNG qrafik) — məhz bu vahid cədvəldən qidalanır!
"""

import pandas as pd  # Cədvəl birləşdirmə (concat, merge, join) və forma dəyişmə (pivot, melt) üçün


def _normalize_for_merge(df: pd.DataFrame) -> pd.DataFrame:
    """KÖMƏKÇİ: `combine_and_merge_tables()` tərəfindən `combine_first` və `pd.merge` etməzdən dərhal əvvəl çağırılır.
    Əgər `sku` və `order_id` burada təmizlənməsə, sonrakı birləşdirmələr xəta verər və ya boş qayıdar."""

    cleaned = df.copy()
    # 1. Mətn açarlarını təmizləyirik -> aşağıda `catalog` ilə `sku` üzərindən merge edəndə 100% uyğunluq olsun deyə.
    cleaned["region"] = (
        cleaned["region"].str.strip().str.replace(r"[!?]", "", regex=True).str.title()
    )
    cleaned["category"] = (
        cleaned["category"].str.strip().str.replace(r"[!?]", "", regex=True).str.title()
    )
    cleaned["sku"] = cleaned["sku"].str.strip().str.upper().str.extract(r"(SKU-\d+)", expand=False)
    # 2. Rəqəm sütunlarını numeric edirik -> aşağıda `order_total` hesablayanda xəta verməsin deyə.
    cleaned["quantity"] = pd.to_numeric(cleaned["quantity"], errors="coerce")
    cleaned["unit_price"] = pd.to_numeric(cleaned["unit_price"], errors="coerce")
    cleaned["discount"] = pd.to_numeric(cleaned["discount"], errors="coerce")
    # 3. Təkrar `order_id` sətirlərini silirik -> dərhal növbəti addımdakı `combine_first()` unikal indeks tələb edir!
    return cleaned.drop_duplicates(subset=["order_id"], keep="first")


# [8.2 Combining and Merging Datasets]
def combine_and_merge_tables(
    sales_q1: pd.DataFrame,
    sales_q2: pd.DataFrame,
    sales_patch: pd.DataFrame,
    catalog: pd.DataFrame,
    customers: pd.DataFrame,
    suppliers: pd.DataFrame,
) -> pd.DataFrame:
    """YEKUN MƏQSƏD: 6 ayrı cədvəli mərhələli birləşdirib tək `enriched` cədvəlinə çevirmək.
    Zəncir: (Q1 + Q2) -> `combined` -> (+ patch) `patched` -> (+ catalog + customers) `merged` -> (+ suppliers) `enriched`."""

    # 1. Q1 və Q2-ni alt-alta birləşdirib `combined` alırıq; `keys=["Q1", "Q2"]` rüb sütunu yaratmaq üçündür (sonra `reshape_long_and_wide()`-da lazım olacaq!).
    combined = pd.concat([sales_q1, sales_q2], keys=["Q1", "Q2"], names=["quarter", "row_id"])
    combined = combined.reset_index(level="quarter")
    # 2. `combined`-i `_normalize_for_merge()`-dən keçiririk ki, `order_id` unikal, `sku` isə təmiz olsun.
    combined = _normalize_for_merge(combined)

    # 3. `sales_patch`-ı `order_id` üzrə indeksləyib `combined`-dəki boş qiymət/endirimləri yamayırıq -> nəticə: `patched`.
    patch_indexed = sales_patch.drop_duplicates(subset=["order_id"]).set_index("order_id")
    patched = combined.set_index("order_id").combine_first(patch_indexed).reset_index()

    # 4. Yamamadan sonra hələ qalan boşluqları doldurur və kənar dəyərləri düzəldib `order_total` və `order_tier` yaradırıq ->
    #    bu 2 sütun Step 06-dakı Pivot/GroupBy və Step 07-dəki bütün 5 qrafikin əsas sütunlarıdır!
    patched["quantity"] = patched["quantity"].fillna(1.0).clip(lower=1.0, upper=50.0)
    patched["unit_price"] = (
        patched["unit_price"].abs().fillna(float(patched["unit_price"].median())).clip(upper=1000.0)
    )
    patched["discount"] = patched["discount"].fillna(0.0)
    patched["order_total"] = (
        patched["quantity"] * patched["unit_price"] * (1.0 - patched["discount"])
    ).round(2)
    patched["order_tier"] = pd.Categorical(
        pd.cut(
            patched["order_total"],
            bins=[0, 500, 1500, float("inf")],
            labels=["Low", "Medium", "High"],
        ),
        categories=["Low", "Medium", "High"],
        ordered=True,
    )

    # 5. Yuxarıdakı `patched`-ə `catalog`-u (məhsul adı, maya dəyəri, `supplier_id`) qoşuruq -> `supplier_id` bizə 7-ci addımda `suppliers` qoşmaq üçün lazımdır!
    merged = pd.merge(
        patched,
        catalog,
        how="left",
        left_on="sku",
        right_on="sku",
        suffixes=("_sales", "_cat"),
    )
    # 6. Merge zamanı `category_sales` və `category_cat` bölündüyü üçün vahid `category` sütununu bərpa edirik (Step 06/07 məhz 'category' axtarır!).
    merged["category"] = merged["category_cat"].fillna(merged["category_sales"])

    # 7. `merged`-ə müştəri şəhər və səviyyəsini (`customers`) inner merge ilə əlavə edirik.
    customer_cols = customers[["customer_id", "name", "city", "tier"]]
    merged = pd.merge(merged, customer_cols, how="inner", on="customer_id")

    # 8. 5-ci addımda `catalog`-dan gələn `supplier_id` vasitəsilə təchizatçıları (`suppliers`) indeksdən `.join()` edirik -> yekun `enriched` hazırdır!
    suppliers_indexed = suppliers.set_index("supplier_id")
    enriched = merged.join(suppliers_indexed, on="supplier_id")
    for col in ["region", "category", "branch"]:
        enriched[col] = enriched[col].astype("category")

    print(
        f"  [8.2] Concat + combine_first + merge/join complete: "
        f"rows={len(enriched)}, cols={enriched.shape[1]}"
    )
    # 9. Bu `enriched` cədvəli `run()`-a qayıdır -> oradan aşağıdakı 2 funksiyaya, sonra da Step 06 və Step 07-yə gedəcək!
    return enriched


# [8.1 Hierarchical Indexing]
def demo_hierarchical_index(df: pd.DataFrame) -> pd.DataFrame:
    """YEKUN MƏQSƏD: `combine_and_merge_tables()`-dan gələn `enriched` cədvəlini `(region, category)` MultiIndex-ə
    çevirib qismən kəsmə, səviyyə dəyişmə və səviyyə üzrə cəm əməliyyatlarını göstərmək."""

    # 1. `df`-dən 2 səviyyəli `multi` cədvəli qururuq -> növbəti 3 sətir HAMISI bu `multi` üzərində işləyir.
    multi = df.set_index(["region", "category"]).sort_index()
    # 2. `multi`-dən yalnız 'North' bölgəsini, səviyyələri dəyişilmiş versiyanı və bölgə cəmlərini çıxarıb print()-ə göndəririk.
    north_rows = multi.loc["North"]
    swapped = multi.swaplevel("region", "category").sort_index()
    region_totals = multi.groupby(level="region", observed=True)["order_total"].sum()

    print(
        f"  [8.1] MultiIndex levels={multi.index.names}, North rows={len(north_rows)}, "
        f"swapped={swapped.index.names}, top_region={region_totals.idxmax()}"
    )
    # 3. İndeksi sıfırlayıb `run()`-a qaytarırıq (`state["hierarchical_sales"]` üçün).
    return multi.reset_index()


# [8.3 Reshaping and Pivoting]
def reshape_long_and_wide(df: pd.DataFrame) -> dict:
    """YEKUN MƏQSƏD: `enriched` cədvəlindən həm enli (`wide_quarters`: Q1/Q2 sütunları), həm də uzun (`melted_quarters`)
    xülasə cədvəllərini çıxarıb `run()`-a qaytarmaq."""

    # 1. Bölgə x kateqoriya cəmini çıxarıb `.unstack()` ilə enli matrisə, `.stack()` ilə yenidən uzun seriyaya çeviririk -> print()-də yoxlanılır.
    reg_cat = df.groupby(["region", "category"], observed=True)["order_total"].sum()
    unstacked = reg_cat.unstack(fill_value=0.0)
    restacked = unstacked.stack()

    # 2. `combine_and_merge_tables()`-da yaratdığımız `quarter` sütunu ilə uzun cədvəl (`long_quarters`) qururuq ->
    #    dərhal növbəti sətirdə `.pivot()` ona görə işləyə bilir!
    long_quarters = df.groupby(["region", "quarter"], observed=True, as_index=False)[
        "order_total"
    ].sum()
    # 3. `long_quarters`-i enli formata (`wide_quarters`) çeviririk -> növbəti sətirdə `pd.melt()` bu enli cədvəli geri çevirəcək.
    wide_quarters = long_quarters.pivot(
        index="region", columns="quarter", values="order_total"
    ).reset_index()
    # 4. `wide_quarters`-i `pd.melt()` ilə yenidən uzun formata (`melted_quarters`) qaytarırıq.
    melted_quarters = pd.melt(
        wide_quarters, id_vars=["region"], var_name="quarter", value_name="revenue"
    )

    print(
        f"  [8.3] unstack={unstacked.shape}, stack={len(restacked)}, "
        f"pivot={wide_quarters.shape}, melt={melted_quarters.shape}"
    )
    # 5. Həm enli, həm uzun versiyanı `run()`-a qaytarırıq.
    return {"wide": wide_quarters, "long": melted_quarters}


def _load_fallback_tables() -> dict:
    """KÖMƏKÇİ: Yalnız Step 05 təkbaşına işlədiləndə 6 xam cədvəli diskdən oxuyub `run()`-a verir."""
    q1 = pd.read_csv("data_raw/sales_q1.csv", skiprows=2, na_values=["N/A", "-"])
    q2 = pd.read_csv("data_raw/sales_q2.csv", skiprows=2, na_values=["N/A", "-"])
    patch = pd.read_csv("data_raw/sales_patch.csv")
    customers = pd.read_json("data_raw/customers.json")
    xlsx = pd.ExcelFile("data_raw/products.xlsx")
    return {
        "sales_q1": q1,
        "sales_q2": q2,
        "sales_patch": patch,
        "customers": customers,
        "catalog": xlsx.parse("Catalog"),
        "suppliers": xlsx.parse("Suppliers"),
    }


def run(context: dict | None = None) -> dict:
    """ORCHESTRATOR: 6 cədvəli birləşdirib `enriched_sales` yaradır, sonra MultiIndex və reshape edib `main.py`-a qaytarır."""

    state = {} if context is None else context
    required = ["sales_q1", "sales_q2", "sales_patch", "catalog", "customers", "suppliers"]
    # 1. Əgər Step 01 bu 6 cədvəli artıq `state`-ə qoymayıbsa, özümüz diskdən yükləyirik.
    if not all(key in state for key in required):
        state.update(_load_fallback_tables())

    # 2. Əvvəl 6 cədvəldən vahid `enriched` yaradırıq -> növbəti 2 funksiya və sonrakı Step 06/07 HAMISI bundan asılıdır!
    enriched = combine_and_merge_tables(
        state["sales_q1"],
        state["sales_q2"],
        state["sales_patch"],
        state["catalog"],
        state["customers"],
        state["suppliers"],
    )
    hierarchical = demo_hierarchical_index(enriched)
    reshaped = reshape_long_and_wide(enriched)

    # 3. `enriched`-i `state["enriched_sales"]` adı ilə yadda saxlayırıq -> Step 06 və Step 07 məhz bu açarı axtaracaq!
    state["enriched_sales"] = enriched
    state["hierarchical_sales"] = hierarchical
    state["reshaped"] = reshaped
    print(f"[Step 05] Enriched sales shape={enriched.shape}")
    return state


if __name__ == "__main__":
    run()
