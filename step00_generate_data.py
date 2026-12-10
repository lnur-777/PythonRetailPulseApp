"""Step 00: Deterministic offline dirty-data generator for RetailPulse."""

import json  # NƏ: json modulunu daxil edir | NİYƏ: Step 01-də JSON oxumağı məşq etmək üçün customers.json faylı yaratmaq üçün
import os  # NƏ: os modulunu daxil edir | NİYƏ: Qovluqları yaratmaq və fayl yollarını platformadan asılı olmadan qurmaq üçün
import numpy as np  # NƏ: NumPy-ı daxil edir | NİYƏ: Sabit seed ilə təkrarlanan süni satış rəqəmləri yaratmaq üçün
import pandas as pd  # NƏ: pandas-ı daxil edir | NİYƏ: Hazırlanan sətirləri CSV və çoxvərəqli Excel faylı kimi yazmaq üçün

RAW_DIR = "data_raw"  # NƏ: Xam data qovluğu | NİYƏ: Bütün giriş test fayllarını bir mərkəzdə toplamaq üçün


def ensure_directories() -> None:
    """Create required project folders if they do not exist."""
    # NƏ: Layihənin 4 əsas qovluğunu yaradır | NİYƏ: Sonrakı addımlar fayl yazanda 'qovluq tapılmadı' xətası almasın deyə
    for folder in ["data_raw", "data_cache", "output", "output/charts"]:
        os.makedirs(folder, exist_ok=True)


def _build_quarter_sales(quarter: str, start_id: int, months: list[str]) -> pd.DataFrame:
    """Create one quarter of messy retail sales records."""
    # NƏ: Sabit bölgə, filial, SKU, kateqoriya və teq hovuzları qurur | NİYƏ: İnternetsiz (oflayn) real e-ticarət mağazasını simulyasiya etmək üçün
    regions = ["North", "South", "East", "West"]
    branches = {
        "North": ["North-A", "North-B"],
        "South": ["South-A"],
        "East": ["East-A"],
        "West": ["West-A"],
    }
    skus = ["SKU-1001", "SKU-1005", "SKU-1012", "SKU-1018", "SKU-1025", "SKU-1042"]
    sku_categories = {
        "SKU-1001": "Electronics",
        "SKU-1005": "Electronics",
        "SKU-1012": "Apparel",
        "SKU-1018": "Home",
        "SKU-1025": "Home",
        "SKU-1042": "Sports",
    }
    tag_pool = ["Promo|Online|VIP", "Online|Standard", "InStore|Clearance", "Promo|InStore", "Online|VIP"]

    rows = []
    for i in range(36):  # NƏ: 36 sifariş sətri yaradır | NİYƏ: Həm sürətli oxunsun, həm də qruplaşdırma/qrafik üçün kifayət qədər data olsun
        order_id = f"ORD-{start_id + i}"
        month = np.random.choice(months)
        day = int(np.random.randint(1, 29))  # NİYƏ 1..28: Fevral ayı daxil bütün aylarda etibarlı tarix alınsın deyə
        region = str(np.random.choice(regions))
        branch = str(np.random.choice(branches[region]))
        customer_id = f"CUST-{int(np.random.randint(1, 21)):03d}"
        sku = str(np.random.choice(skus))
        category = sku_categories[sku]
        qty = int(np.random.randint(1, 11))
        price = round(float(np.random.uniform(20.0, 420.0)), 2)
        discount = round(float(np.random.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])), 2)
        tags = str(np.random.choice(tag_pool))
        notes = f"Order {order_id} via {branch.lower()}"

        # NƏ: Bilərəkdən səhv yazılar, boşluq işarələri ('N/A', '-') və '_old' sonluqları əlavə edir
        # NİYƏ: Real data heç vaxt təmiz olmur; Step 01 (na_values) və Step 04 (regex/təmizləmə) məşq edə bilsin deyə
        if i % 7 == 0:
            region = f" {region.lower()}! "
        if i % 6 == 0:
            sku = f"  {sku}_old "
        if i % 8 == 0:
            category = f" {category}? "
        if i in (4, 15, 27):
            price = "N/A"
        if i in (9, 22):
            qty = "-"
        if i in (6, 18, 30):
            discount = "N/A"
        if i % 5 == 0:
            notes = "N/A"

        rows.append(
            {
                "order_id": order_id,
                "order_date": f"{month}-{day:02d}",
                "region": region,
                "branch": branch,
                "customer_id": customer_id,
                "sku": sku,
                "category": category,
                "quantity": qty,
                "unit_price": price,
                "discount": discount,
                "tags": tags,
                "notes": notes,
            }
        )

    df = pd.DataFrame(rows)
    # NƏ: Kənar dəyərlər (120, 9999.99, -250.0) və 2 təkrar sətir daxil edir | NİYƏ: Step 04-də outlier məhdudlaşdırmanı və drop_duplicates() metodunu real test etmək üçün
    df.loc[2, "quantity"] = 120
    df.loc[11, "unit_price"] = 9999.99 if quarter == "Q1" else -250.0
    duplicates = df.iloc[[1, 10]].copy()
    return pd.concat([df, duplicates], ignore_index=True)


def generate_sales_csvs(raw_dir: str = RAW_DIR) -> None:
    """Write sales_q1.csv, sales_q2.csv (with comment headers), and sales_patch.csv."""
    q1 = _build_quarter_sales("Q1", start_id=1001, months=["2024-01", "2024-02", "2024-03"])
    q2 = _build_quarter_sales("Q2", start_id=2001, months=["2024-04", "2024-05", "2024-06"])

    # NƏ: CSV-lərin əvvəlinə 2 '# ...' şərh sətri yazır | NİYƏ: Step 01-də read_csv(..., skiprows=2) parametrini məşq etmək üçün
    for filename, df, label in [("sales_q1.csv", q1, "Q1"), ("sales_q2.csv", q2, "Q2")]:
        path = os.path.join(raw_dir, filename)
        with open(path, "w", encoding="utf-8", newline="") as handle:  # NİYƏ newline="": Windows-da CSV sətirləri arasında artıq boş sətir yaranmasın deyə
            handle.write(f"# RetailPulse POS Export ({label})\n")
            handle.write("# Columns contain intentional NA sentinels: N/A and -\n")
            df.to_csv(handle, index=False)

    # NƏ: Qismən üst-üstə düşən yamaq faylı yaradır | NİYƏ: Step 05-də combine_first() ilə boş qiymət/endirimləri yamamağı məşq etmək üçün
    patch_rows = [
        {"order_id": "ORD-1005", "unit_price": 129.50, "discount": 0.10},
        {"order_id": "ORD-1007", "unit_price": 88.00, "discount": 0.05},
        {"order_id": "ORD-1016", "unit_price": 245.00, "discount": 0.15},
        {"order_id": "ORD-1019", "unit_price": 199.00, "discount": 0.00},
        {"order_id": "ORD-1028", "unit_price": 310.25, "discount": 0.20},
        {"order_id": "ORD-2005", "unit_price": 154.00, "discount": 0.10},
        {"order_id": "ORD-2016", "unit_price": 275.00, "discount": 0.05},
        {"order_id": "ORD-2028", "unit_price": 92.50, "discount": 0.15},
    ]
    pd.DataFrame(patch_rows).to_csv(os.path.join(raw_dir, "sales_patch.csv"), index=False)


def generate_returns_text(raw_dir: str = RAW_DIR) -> None:
    """Write pipe-delimited returns_broken.txt with quotes and messy rows."""
    # NƏ: '|' ayırıcılı və dırnaq içi '|' olan mətn faylı yaradır | NİYƏ: Step 01-də csv.reader + xüsusi csv.Dialect-in niyə lazım olduğunu görmək üçün
    lines = [
        '"return_id"|"order_id"|"reason"|"refund_amount"',
        '"RET-01"|"ORD-1002"|"Damaged box"|"85.50"',
        '"RET-02"|"ORD-1014"|"Wrong size | exchange requested"|"49.00"',
        '"RET-03"|"ORD-1025"|"Late delivery"|"120.00"',
        '"RET-04"|"ORD-2003"|"Defective item"|"210.75"',
        '"RET-05"|"ORD-2019"|"Customer changed mind"|"64.20"',
        '"RET-06"|"ORD-2031"|"Missing accessory"|"32.00"',
    ]
    path = os.path.join(raw_dir, "returns_broken.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def generate_customers_json(raw_dir: str = RAW_DIR) -> None:
    """Write nested customer records to customers.json."""
    # NƏ: İç-içə 'profile' obyektli 20 müştəri JSON-u yazır | NİYƏ: Step 01-də JSON oxumağı və Step 05-də inner merge-i məşq etmək üçün
    cities = ["Baku", "Ganja", "Sumqayit", "Sheki", "Lankaran"]
    tiers = ["Bronze", "Silver", "Gold"]
    records = []
    for i in range(1, 21):
        records.append(
            {
                "customer_id": f"CUST-{i:03d}",
                "name": f"Customer {i:02d}",
                "city": cities[i % len(cities)],
                "tier": tiers[i % len(tiers)],
                "profile": {
                    "age_group": ["18-29", "30-44", "45-60"][i % 3],
                    "loyalty_years": int(i % 6) + 1,
                },
            }
        )
    path = os.path.join(raw_dir, "customers.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)  # NİYƏ indent=2: Faylı açanda insan gözü ilə rahat oxunsun deyə


def generate_products_excel(raw_dir: str = RAW_DIR) -> None:
    """Write products.xlsx with two sheets: Catalog and Suppliers."""
    # NƏ: 2 vərəqli (Catalog və Suppliers) Excel faylı yaradır | NİYƏ: Step 01-də pd.ExcelFile-ı, Step 05-də isə left merge və .join() metodlarını məşq etmək üçün
    catalog = pd.DataFrame(
        [
            {"sku": "SKU-1001", "product_name": "Wireless Headphones", "category": "Electronics", "base_cost": 65.0, "supplier_id": "SUP-01"},
            {"sku": "SKU-1005", "product_name": "Mechanical Keyboard", "category": "Electronics", "base_cost": 48.0, "supplier_id": "SUP-01"},
            {"sku": "SKU-1012", "product_name": "Running Jacket", "category": "Apparel", "base_cost": 35.0, "supplier_id": "SUP-02"},
            {"sku": "SKU-1018", "product_name": "Ceramic Lamp", "category": "Home", "base_cost": 28.0, "supplier_id": "SUP-03"},
            {"sku": "SKU-1025", "product_name": "Coffee Grinder", "category": "Home", "base_cost": 42.0, "supplier_id": "SUP-03"},
            {"sku": "SKU-1042", "product_name": "Yoga Mat Pro", "category": "Sports", "base_cost": 18.0, "supplier_id": "SUP-02"},
        ]
    )
    suppliers = pd.DataFrame(
        [
            {"supplier_id": "SUP-01", "supplier_name": "TechSupply Co", "lead_days": 5, "country": "Germany"},
            {"supplier_id": "SUP-02", "supplier_name": "NordicWear Ltd", "lead_days": 8, "country": "Poland"},
            {"supplier_id": "SUP-03", "supplier_name": "HomeCraft GmbH", "lead_days": 6, "country": "Turkey"},
        ]
    )
    path = os.path.join(raw_dir, "products.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        catalog.to_excel(writer, sheet_name="Catalog", index=False)
        suppliers.to_excel(writer, sheet_name="Suppliers", index=False)


def generate_targets_xml_and_promos_html(raw_dir: str = RAW_DIR) -> None:
    """Write regional targets.xml and local promo schedule promos.html."""
    # NƏ: Strukturlu XML faylı yazır | NİYƏ: Step 01-də həm lxml.objectify, həm pd.read_xml üsullarını oflayn yoxlamaq üçün
    xml_lines = ["<targets>"]
    for region, base in [("North", 18000), ("South", 14500), ("East", 16000), ("West", 15000)]:
        for q_idx, quarter in enumerate(["Q1", "Q2"]):
            xml_lines.append(
                f"  <target><region>{region}</region><quarter>{quarter}</quarter>"
                f"<revenue_target>{base + q_idx * 1500}</revenue_target>"
                f"<margin_target>{0.25 + q_idx * 0.02:.2f}</margin_target></target>"
            )
    xml_lines.append("</targets>\n")
    with open(os.path.join(raw_dir, "targets.xml"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(xml_lines))

    # NƏ: Cədvəlli lokal HTML səhifəsi yazır | NİYƏ: İnternet olmadan Step 01-də pd.read_html() funksiyasını test etmək üçün
    html_content = """<!DOCTYPE html>
<html>
<head><title>RetailPulse Promo Schedule</title></head>
<body>
  <h2>Offline Promo Calendar</h2>
  <table>
    <thead>
      <tr><th>promo_code</th><th>quarter</th><th>category</th><th>min_discount</th><th>status</th></tr>
    </thead>
    <tbody>
      <tr><td>WINTER10</td><td>Q1</td><td>Electronics</td><td>0.10</td><td>Closed</td></tr>
      <tr><td>FIT15</td><td>Q1</td><td>Sports</td><td>0.15</td><td>Closed</td></tr>
      <tr><td>SPRING20</td><td>Q2</td><td>Apparel</td><td>0.20</td><td>Active</td></tr>
      <tr><td>HOME05</td><td>Q2</td><td>Home</td><td>0.05</td><td>Active</td></tr>
    </tbody>
  </table>
</body>
</html>
"""
    with open(os.path.join(raw_dir, "promos.html"), "w", encoding="utf-8") as handle:
        handle.write(html_content)


def run(context: dict | None = None) -> dict:
    """Generate all deterministic offline raw files in data_raw/."""
    # NƏ: Təsadüfi generatoru 42 rəqəminə kilidləyir | NİYƏ: Proqramı hər dəfə işlədəndə tam eyni test rəqəmləri yaransın və nəticələr müqayisə oluna bilsin (reproducibility)
    np.random.seed(42)
    ensure_directories()
    generate_sales_csvs(RAW_DIR)
    generate_returns_text(RAW_DIR)
    generate_customers_json(RAW_DIR)
    generate_products_excel(RAW_DIR)
    generate_targets_xml_and_promos_html(RAW_DIR)

    files = sorted(os.listdir(RAW_DIR))
    print(f"[Step 00] Generated {len(files)} offline files in {RAW_DIR}/: {', '.join(files)}")
    result = {} if context is None else context
    result["raw_files"] = files
    return result


if __name__ == "__main__":  # NİYƏ: Yalnız fayl birbaşa açıldıqda işləsin deyə
    run()
