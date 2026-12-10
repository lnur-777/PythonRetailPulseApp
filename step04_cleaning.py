"""Step 04: Data Cleaning and Preparation (Chapters 7.1-7.5).

BU FAYLIN TAM ZƏNCİRİ (4 mərhələli konveyer — hər funksiya özündən əvvəlkinin nəticəsini alır):
  `raw_df` (Step 01-dən gələn çirkli Q1+Q2)
     │
     ▼  1. `clean_strings_and_types(raw_df)`   -> mətnləri (' north! ' -> 'North', 'SKU-1042_old' -> 'SKU-1042') və tipləri düzəldir
     ▼  2. `handle_missing_and_duplicates(df)` -> boşluqları doldurur, təkrar sətirləri silir, menecer kodu əlavə edir
     ▼  3. `transform_bins_outliers_dummies(df)` -> kənar rəqəmləri bağlayır, `order_total` və `order_tier` yaradır
     ▼  4. `optimize_categoricals(df)`         -> sütunları Categorical edib RAM-a qənaət edir
     ▼
  `state["cleaned_sales"]` (tam təmizlənmiş cədvəl!)
"""

import re  # 1-ci funksiyada SKU regex nümunəsi üçün
import numpy as np  # 3-cü funksiyada `np.sign()` və `np.random.permutation()` üçün
import pandas as pd  # Bütün təmizləmə mərhələləri üçün


# [7.3 Extension Data Types] & [7.4 String Manipulation & Regex]
def clean_strings_and_types(df: pd.DataFrame) -> pd.DataFrame:
    """MƏRHƏLƏ 1: Çirkli `raw_df`-in mətn və tiplərini təmizləyib 2-ci mərhələyə (`handle_missing_and_duplicates`) ötürür."""

    cleaned = df.copy()  # `raw_df`-i pozmadan üzərində işləmək üçün kopya

    # 1. Kiçik nümunə üzərində Python split/strip və `re.compile` məşqi (yalnız 7.4 nümunəsidir, cədvələ toxunmur).
    sample_text = "  SKU-1042_old | promo  "
    parts = [piece.strip() for piece in sample_text.split("|")]
    sku_pattern = re.compile(r"(SKU-\d+)", flags=re.IGNORECASE)
    regex_match = sku_pattern.search(parts[0])
    _ = regex_match.group(1) if regex_match else ""

    # 2. `region` sütununu təmizləyirik -> ona görə bu 1-ci mərhələdədir ki, 2-ci mərhələdəki `manager_map` təmiz 'North' açarını tanısın!
    cleaned["region"] = (
        cleaned["region"].str.strip().str.replace(r"[!?]", "", regex=True).str.title()
    )
    # 3. `category` və `sku` sütunlarını təmizləyirik -> 4-cü mərhələdəki Categorical və gələcək qruplaşdırmalar üçün təmiz adlar hazırdır.
    cleaned["category"] = (
        cleaned["category"].str.strip().str.replace(r"[!?]", "", regex=True).str.title()
    )
    cleaned["sku"] = cleaned["sku"].str.strip().str.upper().str.extract(r"(SKU-\d+)", expand=False)
    # 4. `tags` içindən 'Promo' bayrağı çıxarırıq -> aşağıda `boolean` tipinə çevriləcək.
    cleaned["is_promo_tag"] = cleaned["tags"].str.contains("Promo", na=False)

    # 5. Sütunları `pd.NA` dəstəkləyən tiplərə çeviririk -> 2-ci mərhələdəki `fillna()` və 3-cü mərhələdəki `order_total` bu tiplə işləyəcək.
    cleaned["quantity"] = pd.to_numeric(cleaned["quantity"], errors="coerce").astype("Int64")
    cleaned["notes"] = cleaned["notes"].astype("string")
    cleaned["is_promo_tag"] = cleaned["is_promo_tag"].astype("boolean")

    print(
        f"  [7.3/7.4] Clean regions={sorted(cleaned['region'].dropna().unique().tolist())}, "
        f"dtypes=(qty:{cleaned['quantity'].dtype}, notes:{cleaned['notes'].dtype}, "
        f"promo:{cleaned['is_promo_tag'].dtype})"
    )
    # 6. Mətnləri və tipləri təmizlənmiş cədvəli 2-ci mərhələyə göndəririk.
    return cleaned


# [7.1 Handling Missing Data] & [7.2 Duplicates, Mapping, Replacing, Renaming]
def handle_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """MƏRHƏLƏ 2: 1-ci mərhələdən gələn cədvəldəki boşluqları doldurur, təkrar sətirləri silir və 3-cü mərhələyə ötürür."""

    cleaned = df.copy()
    # 1. Əvvəlki boş xana sayını yadda saxlayırıq -> yalnız aşağıdakı print()-də "əvvəl -> sonra" fərqini göstərmək üçün.
    missing_before = int(cleaned.isna().sum().sum())

    # 2. Çox boş sətirləri atıb qalan boşluqları doldururuq -> bu addım vacibdir ki, 3-cü mərhələdə `order_total` hesablananda NaN çıxmasın!
    cleaned = cleaned.dropna(thresh=9)
    cleaned = cleaned.fillna(
        {
            "quantity": 1,
            "unit_price": float(cleaned["unit_price"].median()),
            "discount": 0.0,
            "notes": "No notes",
        }
    )

    # 3. Eyni `order_id`-li təkrar sətirləri silirik ki, sonrakı cəm və qrafiklərdə eyni sifariş 2 dəfə sayılmasın.
    dup_count = int(cleaned.duplicated(subset=["order_id"]).sum())
    cleaned = cleaned.drop_duplicates(subset=["order_id"], keep="first")

    # 4. 1-ci mərhələdə təmizlənmiş `region` sütununa əsasən `region_mgr` əlavə edirik, qeydləri standartlaşdırıb sütun adını yeniləyirik.
    manager_map = {"North": "MGR-N", "South": "MGR-S", "East": "MGR-E", "West": "MGR-W"}
    cleaned["region_mgr"] = cleaned["region"].map(manager_map)
    cleaned["notes"] = cleaned["notes"].replace("No notes", "Standard order")
    cleaned = cleaned.rename(columns={"notes": "order_notes"})

    print(
        f"  [7.1/7.2] Missing cells {missing_before} -> {int(cleaned.isna().sum().sum())}, "
        f"dropped {dup_count} duplicate orders"
    )
    # 5. Boşsuz və təkrarsız cədvəli 3-cü mərhələyə (`transform_bins_outliers_dummies`) göndəririk.
    return cleaned


# [7.2 Discretization, Outliers, Permutation/Sampling, Indicator Dummies]
def transform_bins_outliers_dummies(df: pd.DataFrame) -> dict:
    """MƏRHƏLƏ 3: 2-ci mərhələdən gələn cədvəldə kənar rəqəmləri düzəldib `order_total`, `order_tier`
    və dummy sütunları yaradır; nəticəni 4-cü mərhələyə (`optimize_categoricals`) ötürür."""

    cleaned = df.copy()

    # 1. Əvvəl kənar dəyərləri (120 ədəd, 9999.99 və -250 qiymət) düzəldirik -> ÇÜNKİ dərhal aşağıda `order_total` hesablanacaq!
    qty_num = cleaned["quantity"].astype("float64")
    qty_outliers = int((qty_num.abs() > 50).sum())
    cleaned.loc[qty_num.abs() > 50, "quantity"] = (
        np.sign(qty_num[qty_num.abs() > 50]) * 50
    ).astype("Int64")
    cleaned.loc[cleaned["unit_price"] < 0, "unit_price"] = cleaned["unit_price"].abs()
    cleaned.loc[cleaned["unit_price"] > 1000, "unit_price"] = 1000.0

    # 2. Yuxarıda düzəldilmiş `quantity`, `unit_price`, `discount`-dan `order_total` alırıq -> növbəti 2 sətir (`cut`, `qcut`) bundan asılıdır!
    cleaned["order_total"] = (
        cleaned["quantity"].astype("float64") * cleaned["unit_price"] * (1.0 - cleaned["discount"])
    ).round(2)
    # 3. Yuxarıdakı `order_total`-dan `order_tier` yaradırıq -> bu sütun 4-cü mərhələdə sıralı `Categorical` ediləcək!
    cleaned["order_tier"] = pd.cut(
        cleaned["order_total"],
        bins=[0, 500, 1500, float("inf")],
        labels=["Low", "Medium", "High"],
    )
    cleaned["order_quartile"] = pd.qcut(cleaned["order_total"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])

    # 4. Nümunə götürmə (`sample`) və qarışdırma (`permutation + take`) -> yalnız aşağıdakı print()-də saylarını göstərmək üçün.
    sample_rows = cleaned.sample(n=5, random_state=42)
    sampler = np.random.permutation(len(cleaned))
    permuted = cleaned.take(sampler[:5])

    # 5. `region` və `tags` sütunlarından 0/1 dummy cədvəlləri yaradırıq -> `tag_dummies` sonda `state`-də saxlanacaq.
    region_dummies = pd.get_dummies(cleaned["region"], prefix="reg", dtype=float)
    tag_dummies = cleaned["tags"].str.get_dummies("|")

    print(
        f"  [7.2] Capped {qty_outliers} qty outliers, sample={len(sample_rows)}, "
        f"permuted={len(permuted)}, region_dummies={region_dummies.shape[1]}, "
        f"tag_dummies={tag_dummies.shape[1]}"
    )
    # 6. `cleaned` cədvəlini 4-cü mərhələyə, `tag_dummies`-i isə `state`-ə göndərmək üçün qaytarırıq.
    return {"cleaned": cleaned, "region_dummies": region_dummies, "tag_dummies": tag_dummies}


# [7.5 Categorical Data]
def optimize_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """MƏRHƏLƏ 4 (SON): 3-cü mərhələdən gələn cədvəlin təkrarlanan sütunlarını Categorical edib
    yekun `cleaned_sales` cədvəlini `run()`-a qaytarır."""

    cleaned = df.copy()
    cols = ["region", "category", "branch"]
    # 1. Çevirmədən əvvəlki yaddaşı ölçürük -> aşağıda `mem_after` ilə müqayisə etmək üçün.
    mem_before = int(cleaned[cols].memory_usage(deep=True).sum())

    # 2. `cols` sütunlarını və 3-cü mərhələdə yaranan `order_tier`-i Categorical tipinə çeviririk.
    for col in cols:
        cleaned[col] = cleaned[col].astype("category")
    cleaned["order_tier"] = pd.Categorical(
        cleaned["order_tier"], categories=["Low", "Medium", "High"], ordered=True
    )
    cleaned["region"] = cleaned["region"].cat.remove_unused_categories()

    # 3. Çevirmədən sonrakı yaddaşı ölçüb qənaəti ekranda göstəririk.
    mem_after = int(cleaned[cols].memory_usage(deep=True).sum())
    print(
        f"  [7.5] Categorical categories={list(cleaned['region'].cat.categories)}, "
        f"sample codes={cleaned['order_tier'].cat.codes.head(4).tolist()}, "
        f"RAM {mem_before}B -> {mem_after}B"
    )
    # 4. Tam təmizlənmiş yekun cədvəli `run()`-a qaytarırıq (o da `state["cleaned_sales"]`-ə qoyacaq).
    return cleaned


def _load_fallback_sales() -> pd.DataFrame:
    """KÖMƏKÇİ: Yalnız Step 04 təkbaşına işlədiləndə Q1 və Q2-ni diskdən oxuyub birləşdirir."""
    q1 = pd.read_csv("data_raw/sales_q1.csv", skiprows=2, na_values=["N/A", "-"])
    q2 = pd.read_csv("data_raw/sales_q2.csv", skiprows=2, na_values=["N/A", "-"])
    return pd.concat([q1, q2], ignore_index=True)


def run(context: dict | None = None) -> dict:
    """ORCHESTRATOR: 4 təmizləmə funksiyasını konveyer kimi ard-arda çağırıb `state["cleaned_sales"]` yaradır."""

    state = {} if context is None else context
    # 1. Step 01 artıq `sales_q1` və `sales_q2`-ni yükləyibsə onları birləşdiririk, yoxsa diskdən oxuyuruq.
    if "sales_q1" in state and "sales_q2" in state:
        raw_df = pd.concat([state["sales_q1"], state["sales_q2"]], ignore_index=True)
    else:
        raw_df = _load_fallback_sales()

    # 2. Konveyer zənciri: hər funksiyanın çıxışı birbaşa növbəti funksiyanın girişinə ötürülür!
    df = clean_strings_and_types(raw_df)
    df = handle_missing_and_duplicates(df)
    transformed = transform_bins_outliers_dummies(df)
    cleaned_df = optimize_categoricals(transformed["cleaned"])

    # 3. Yekun təmiz cədvəli `state`-ə qoyuruq ki, sonrakı addımlar istifadə edə bilsin.
    state["cleaned_sales"] = cleaned_df
    state["tag_dummies"] = transformed["tag_dummies"]
    print(f"[Step 04] Cleaned sales shape={cleaned_df.shape}")
    return state


if __name__ == "__main__":
    run()
