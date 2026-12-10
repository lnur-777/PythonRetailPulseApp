"""Step 01: Data Loading, Storage, and File Formats (Chapters 6.1, 6.2 ONLY).

BU FAYLIN TAM ZƏNCİRİ (Böyük mənzərə):
- Step 00-ın `data_raw/` qovluğunda yaratdığı 8 xam faylın HAMISINI burda oxuyub DataFrame-lərə çeviririk:
  1. `load_sales_csvs()` -> `sales_q1`, `sales_q2`, `sales_patch` cədvəllərini yükləyir.
  2. `parse_returns_with_dialect()` -> `returns` cədvəlini yükləyir.
  3. `load_structured_sources()` -> `customers`, `promos`, `targets`, `catalog`, `suppliers` cədvəllərini yükləyir.
  4. `run_binary_cache(sales_q1)` -> 1-ci funksiyadan gələn `sales_q1`-i `data_cache/`-ə pickle/parquet/HDF5 kimi yazıb yoxlayır.
- Sonda `run()` bunların hamısını `state` lüğətinə qoyur ki, Step 03, Step 04 və Step 05 diskdən yenidən oxumadan hazır cədvəllərlə işləsin!
"""

import csv  # `PipeDialect` və `parse_returns_with_dialect()` içində `returns_broken.txt`-ni oxumaq üçün
import json  # `load_structured_sources()` içində `customers.json`-u oxuyub yazmaq üçün
import os  # Fayl yollarını birləşdirmək və `data_cache/` qovluğunu yaratmaq üçün
from lxml import objectify  # `load_structured_sources()` içində `targets.xml`-i ağac kimi oxumaq üçün
import pandas as pd  # Bütün oxunan faylları DataFrame-ə çevirmək və keşləmək üçün

# Aşağıdakı bütün funksiyalar giriş fayllarını `RAW_DIR`-dən oxuyur, ixrac/keş fayllarını `CACHE_DIR`-ə yazır
RAW_DIR = "data_raw"
CACHE_DIR = "data_cache"


class PipeDialect(csv.Dialect):
    """QAYDA DƏSTİ: Aşağıdakı `parse_returns_with_dialect()` funksiyası `returns_broken.txt` faylını
    oxuyanda `csv.reader(..., dialect=PipeDialect)` şəklində bu sinfi ötürür."""

    lineterminator = "\n"
    delimiter = "|"
    quotechar = '"'
    quoting = csv.QUOTE_MINIMAL


# [6.1 Reading and Writing Data in Text Format]
def load_sales_csvs(raw_dir: str = RAW_DIR, cache_dir: str = CACHE_DIR) -> dict:
    """YEKUN MƏQSƏD: `sales_q1`, `sales_q2`, `sales_patch` cədvəllərini oxuyub `run()`-a qaytarmaq.
    Bu 3 cədvəl sonda `state`-ə düşəcək və Step 03, Step 04, Step 05-in əsas giriş məlumatı olacaq."""

    # 1. Oxunacaq 3 CSV faylının yollarını qururuq -> dərhal aşağıdakı `pd.read_csv()` çağırışlarına göndərilir.
    q1_path = os.path.join(raw_dir, "sales_q1.csv")
    q2_path = os.path.join(raw_dir, "sales_q2.csv")
    patch_path = os.path.join(raw_dir, "sales_patch.csv")

    # 2. `sentinels` siyahısını hazırlayırıq ki, aşağıdakı bütün `read_csv()` çağırışları 'N/A' və '-'-ni NaN kimi tanısın.
    sentinels = ["N/A", "-"]
    # 3. Əsas 3 cədvəli oxuyuruq -> `sales_q1` həm aşağıda ixrac və keşləməyə, həm də Step 03/04/05-ə gedəcək!
    sales_q1 = pd.read_csv(q1_path, skiprows=2, na_values=sentinels, keep_default_na=True)
    sales_q2 = pd.read_csv(q2_path, skiprows=2, na_values=sentinels, keep_default_na=True)
    sales_patch = pd.read_csv(patch_path)

    # 4. Eyni `q1_path`-dən kiçik 5 sətirlik MultiIndex önizləməsi oxuyuruq -> yalnız aşağıdakı print()-də yoxlamaq üçün.
    multi_preview = pd.read_csv(
        q1_path, skiprows=2, na_values=sentinels, index_col=["region", "order_id"], nrows=5
    )

    # 5. Boş `chunk_counts` yaradıb `q1_path`-i 15 sətirlik hissələrlə gəzərək kateqoriya saylarını toplayırıq -> sonda return olunur.
    chunk_counts = pd.Series(dtype="int64")
    for chunk in pd.read_csv(q1_path, skiprows=2, na_values=sentinels, chunksize=15):
        chunk_counts = chunk_counts.add(chunk["category"].value_counts(), fill_value=0)
    chunk_counts = chunk_counts.sort_values(ascending=False)

    # 6. Yuxarıda oxuduğumuz `sales_q1`-in 4 sütununu ';' ayırıcısı ilə `data_cache/sales_q1_preview.csv` faylına yazırıq.
    preview_out = os.path.join(cache_dir, "sales_q1_preview.csv")
    sales_q1.to_csv(
        preview_out,
        sep=";",
        na_rep="NULL",
        index=False,
        columns=["order_id", "region", "sku", "unit_price"],
    )

    print(f"  [6.1] MultiIndex preview shape={multi_preview.shape}, chunk categories={len(chunk_counts)}")
    # 7. Oxunan 3 əsas cədvəli və hissə-hissə hesablanmış sayları `run()`-a ötürürük.
    return {
        "sales_q1": sales_q1,
        "sales_q2": sales_q2,
        "sales_patch": sales_patch,
        "chunk_counts": chunk_counts,
    }


# [6.1 Working with Other Delimited Formats]
def parse_returns_with_dialect(raw_dir: str = RAW_DIR) -> pd.DataFrame:
    """YEKUN MƏQSƏD: `returns_broken.txt` faylını yuxarıdakı `PipeDialect` ilə oxuyub təmiz `returns_df` cədvəlinə çevirmək."""

    # 1. Fayl yolunu qurub `PipeDialect` qaydaları ilə bütün sətirləri `lines` siyahısına yığırıq.
    returns_path = os.path.join(raw_dir, "returns_broken.txt")
    with open(returns_path, "r", encoding="utf-8") as handle:
        lines = list(csv.reader(handle, dialect=PipeDialect))

    # 2. `lines`-ı başlıq (`header`) və məlumatlar (`values`) hissələrinə bölürük -> növbəti sətirdə lüğət qurmaq üçün.
    header, values = lines[0], lines[1:]
    # 3. `header` və `values`-u `data_dict`-ə çeviririk -> dərhal növbəti sətirdə `pd.DataFrame(data_dict)` yaratmaq üçün.
    data_dict = {col: vals for col, vals in zip(header, zip(*values))}
    returns_df = pd.DataFrame(data_dict)
    # 4. Mətn kimi oxunmuş `refund_amount` sütununu kəsr ədədə çeviririk ki, üzərində riyazi əməliyyat mümkün olsun.
    returns_df["refund_amount"] = returns_df["refund_amount"].astype("float64")
    print(f"  [6.1] Parsed returns via PipeDialect: {len(returns_df)} rows")
    # 5. Hazır qaytarma cədvəlini `run()`-a qaytarırıq (o da `state["returns"]`-ə yazacaq).
    return returns_df


# [6.1 JSON, XML, HTML] & [6.2 Reading Microsoft Excel Files]
def load_structured_sources(raw_dir: str = RAW_DIR, cache_dir: str = CACHE_DIR) -> dict:
    """YEKUN MƏQSƏD: JSON, HTML, XML və 2 vərəqli Excel fayllarını oxuyub 5 cədvəl qaytarmaq.
    Xüsusilə `customers`, `catalog` və `suppliers` cədvəlləri sonradan Step 05-də satışlarla birləşdiriləcək!"""

    # 1. `customers.json`-u əvvəl standart `json.loads` ilə, sonra `pd.read_json` ilə `customers` DataFrame-ə oxuyuruq.
    customers_path = os.path.join(raw_dir, "customers.json")
    with open(customers_path, "r", encoding="utf-8") as handle:
        raw_customers = json.loads(handle.read())
    _ = json.dumps(raw_customers[:2])  # JSON mətninə geri çevirmə yoxlaması

    #    Bu `customers` cədvəli sonda `state["customers"]`-ə düşüb Step 05-də satışlarla inner merge ediləcək!
    customers = pd.read_json(customers_path)
    customers_json_str = customers.head(2).to_json(orient="records")  # Yalnız print()-də uzunluğunu yoxlamaq üçün

    # 2. `promos.html` içindəki cədvəli oxuyub `promos` DataFrame-i alırıq -> `state["promos"]`-ə gedəcək.
    promos = pd.read_html(os.path.join(raw_dir, "promos.html"))[0]

    # 3. `targets.xml`-i əvvəl `lxml.objectify` ilə `xml_records` siyahısına, sonra `pd.read_xml` ilə `targets` cədvəlinə oxuyuruq.
    xml_path = os.path.join(raw_dir, "targets.xml")
    with open(xml_path, "rb") as handle:
        parsed_xml = objectify.parse(handle)
    root = parsed_xml.getroot()
    xml_records = [
        {child.tag: child.pyval for child in target.getchildren()}
        for target in root.target
    ]
    targets = pd.read_xml(xml_path)  # `state["targets"]`-ə yazılacaq

    # 4. `products.xlsx`-i açıb 2 vərəqi (`catalog`, `suppliers`) ayırırıq -> bu ikisi Step 05-də satışlarla birləşdiriləcək!
    xlsx = pd.ExcelFile(os.path.join(raw_dir, "products.xlsx"))
    catalog = xlsx.parse("Catalog")
    suppliers = xlsx.parse("Suppliers")
    # 5. Oxuduğumuz `catalog` və `suppliers`-ı `data_cache/products_copy.xlsx`-ə yazaraq ExcelWriter ixracını yoxlayırıq.
    copy_path = os.path.join(cache_dir, "products_copy.xlsx")
    with pd.ExcelWriter(copy_path, engine="openpyxl") as writer:
        catalog.to_excel(writer, sheet_name="Catalog", index=False)
        suppliers.to_excel(writer, sheet_name="Suppliers", index=False)

    print(
        f"  [6.1/6.2] JSON={len(customers)} (sample len={len(customers_json_str)}), "
        f"HTML={len(promos)}, XML={len(xml_records)}/{len(targets)}, "
        f"Excel sheets={xlsx.sheet_names}"
    )
    # 6. Bütün 5 cədvəli `run()`-a qaytarırıq ki, `state`-ə əlavə edib Step 05-ə ötürsün.
    return {
        "customers": customers,
        "promos": promos,
        "targets": targets,
        "catalog": catalog,
        "suppliers": suppliers,
    }


# [6.2 Binary Data Formats: Pickle, Parquet, HDF5]
def run_binary_cache(sales_q1: pd.DataFrame, cache_dir: str = CACHE_DIR) -> dict:
    """YEKUN MƏQSƏD: `load_sales_csvs()`-dən gələn `sales_q1` cədvəlini `data_cache/`-ə pickle, parquet
    və (varsa) HDF5 formatında yazıb geri oxuyaraq keşləmənin uğurlu olduğunu təsdiqləmək."""

    # 1. `sales_q1`-i pickle faylına yazır və dərhal geri oxuyub (`from_pkl`) sətir sayını yoxlayırıq.
    pkl_path = os.path.join(cache_dir, "sales_q1.pkl")
    sales_q1.to_pickle(pkl_path)
    from_pkl = pd.read_pickle(pkl_path)

    # 2. Eyni `sales_q1`-i Parquet faylına yazır və geri oxuyub (`from_pq`) sətir sayını yoxlayırıq.
    pq_path = os.path.join(cache_dir, "sales_q1.parquet")
    sales_q1.to_parquet(pq_path, index=False)
    from_pq = pd.read_parquet(pq_path)

    # 3. Əgər əlavə `tables` paketi varsa, `sales_q1`-in ədədi sütunlarını HDF5 faylına yazıb `where` sorğusu ilə oxuyuruq.
    hdf_rows = 0
    try:
        import tables  # noqa: F401

        h5_path = os.path.join(cache_dir, "retail.h5")
        numeric_subset = sales_q1[["quantity", "unit_price", "discount"]].fillna(0.0)
        with pd.HDFStore(h5_path, mode="w") as store:
            store.put("sales_num", numeric_subset, format="table")
        queried = pd.read_hdf(h5_path, "sales_num", where="index < 10")
        hdf_rows = len(queried)
        print(f"  [6.2] Binary cache OK: pickle={len(from_pkl)}, parquet={len(from_pq)}, hdf5_query={hdf_rows}")
    except ImportError:
        print(
            f"  [6.2] Binary cache OK: pickle={len(from_pkl)}, parquet={len(from_pq)} "
            "(optional 'tables' not installed -> skipped HDF5)"
        )

    # 4. Keş yoxlama saylarını `run()`-a qaytarırıq.
    return {"pickle_rows": len(from_pkl), "parquet_rows": len(from_pq), "hdf_rows": hdf_rows}


def run(context: dict | None = None) -> dict:
    """ORCHESTRATOR: Bütün 8 xam faylı yükləyib `state` lüğətinə yığır ki, növbəti addımlar (Step 03, 04, 05) onları hazır götürsün."""

    os.makedirs(CACHE_DIR, exist_ok=True)
    state = {} if context is None else context
    # 1. Əvvəl CSV-ləri yükləyirik (`csv_data` içində `sales_q1`, `sales_q2`, `sales_patch` var).
    csv_data = load_sales_csvs(RAW_DIR, CACHE_DIR)
    # 2. Qaytarmalar mətn faylını yükləyirik.
    returns_df = parse_returns_with_dialect(RAW_DIR)
    # 3. JSON, HTML, XML və Excel cədvəllərini yükləyirik.
    structured = load_structured_sources(RAW_DIR, CACHE_DIR)
    # 4. 1-ci addımdan gələn `csv_data["sales_q1"]`-i binari keş funksiyasına ötürürük.
    cache_info = run_binary_cache(csv_data["sales_q1"], CACHE_DIR)

    # 5. Yuxarıda yüklənən BÜTÜN cədvəlləri ortaq `state` lüğətinə yerləşdirib `main.py`-a qaytarırıq.
    state.update(csv_data)
    state.update(structured)
    state["returns"] = returns_df
    state["cache_info"] = cache_info
    print(f"[Step 01] Loaded Q1={csv_data['sales_q1'].shape}, Returns={returns_df.shape}")
    return state


if __name__ == "__main__":
    run()
