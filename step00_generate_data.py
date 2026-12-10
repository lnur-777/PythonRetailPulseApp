"""Step 00: Deterministic offline dirty-data generator for RetailPulse.

BU FAYLIN TAM ZƏNCİRİ (Böyük mənzərə — hər yaratdığımız fayl hansı sonrakı addıma xidmət edir?):
- `run()` əvvəlcə `np.random.seed(42)` ilə eyni test rəqəmlərini kilidləyir, qovluqları yaradır, sonra 5 generator funksiyasını çağırır:
  1. `generate_sales_csvs()` -> `_build_quarter_sales()` köməyi ilə `sales_q1.csv`, `sales_q2.csv`, `sales_patch.csv` yaradır
     (Step 01 oxuyacaq -> Step 03/04 təmizləyəcək -> Step 05 birləşdirəcək -> Step 06/07 hesabat və qrafik çıxaracaq!).
  2. `generate_returns_text()` -> `returns_broken.txt` yaradır (Step 01-də `PipeDialect` oxuyacaq).
  3. `generate_customers_json()` -> `customers.json` yaradır (Step 01 oxuyacaq -> Step 05 satışlarla inner merge edəcək).
  4. `generate_products_excel()` -> `products.xlsx` (`Catalog` + `Suppliers`) yaradır (Step 01 oxuyacaq -> Step 05 satışlarla merge/join edəcək).
  5. `generate_targets_xml_and_promos_html()` -> `targets.xml` və `promos.html` yaradır (Step 01-də XML və HTML oxumaq üçün).
"""

import json  # Aşağıda `generate_customers_json()` içində `customers.json` faylını yazmaq üçün
import os  # Qovluq yaratmaq, fayl yollarını qurmaq və sonda `data_raw/`-dakı faylları siyahılamaq üçün
import numpy as np  # `run()`-da `seed(42)` vermək və `_build_quarter_sales()`-da təsadüfi rəqəmlər seçmək üçün
import pandas as pd  # `_build_quarter_sales()`-da cədvəl qurub CSV və Excel fayllarına yazmaq üçün

# Aşağıdakı bütün 5 generator funksiyası yaratdığı 8 faylı məhz bu `RAW_DIR` qovluğuna yazacaq
RAW_DIR = "data_raw"


def ensure_directories() -> None:
    """ADDIM 1: `run()` heç bir fayl yazmazdan əvvəl bütün layihənin 4 qovluğunu hazırlayır ki,
    aşağıdakı generatorlar və sonrakı addımlar fayl yazanda 'qovluq tapılmadı' xətası almasın."""
    for folder in ["data_raw", "data_cache", "output", "output/charts"]:
        os.makedirs(folder, exist_ok=True)


def _build_quarter_sales(quarter: str, start_id: int, months: list[str]) -> pd.DataFrame:
    """KÖMƏKÇİ: Aşağıdakı `generate_sales_csvs()` bu funksiyanı 2 dəfə (Q1 və Q2 üçün) çağırır.
    YEKUN MƏQSƏD: Təmiz və çirkli sətirlərdən ibarət 1 rüblük satış cədvəli qurub CSV yazmaq üçün qaytarmaq."""

    # 1. Əsas məlumat hovuzlarını qururuq -> aşağıdakı `for` dövrü hər sifariş sətrini məhz bunlardan seçib dolduracaq.
    #    Diqqət: `skus` kodları aşağıda `generate_products_excel()`-dəki `Catalog` vərəqi ilə EYNİDİR ki, Step 05-də merge tutsun!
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
    #    `|` ilə ayrılmış teqlər yaradırıq -> Step 04-də `str.get_dummies("|")` məhz bu sütunu böləcək!
    tag_pool = ["Promo|Online|VIP", "Online|Standard", "InStore|Clearance", "Promo|InStore", "Online|VIP"]

    # 2. 36 əsas sifariş sətri yaradıb `rows` siyahısına yığırıq -> dövr bitəndə `pd.DataFrame(rows)`-a çevriləcək.
    rows = []
    for i in range(36):
        # `order_id` nömrələri (ORD-1001..1036, ORD-2001..2036) aşağıda `sales_patch.csv`-dəki açarlarla üst-üstə düşür!
        order_id = f"ORD-{start_id + i}"
        month = np.random.choice(months)
        day = int(np.random.randint(1, 29))
        region = str(np.random.choice(regions))
        branch = str(np.random.choice(branches[region]))
        # `CUST-001..CUST-020` açarları `generate_customers_json()`-dakı 20 müştəri ilə EYNİDİR ki, Step 05-də inner merge işləsin!
        customer_id = f"CUST-{int(np.random.randint(1, 21)):03d}"
        sku = str(np.random.choice(skus))
        category = sku_categories[sku]
        qty = int(np.random.randint(1, 11))
        price = round(float(np.random.uniform(20.0, 420.0)), 2)
        discount = round(float(np.random.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])), 2)
        tags = str(np.random.choice(tag_pool))
        notes = f"Order {order_id} via {branch.lower()}"

        # 3. Hər bir süni "çirk" sonrakı konkret bir addım üçün qoyulur:
        if i % 7 == 0:
            region = f" {region.lower()}! "  # -> Step 04-də `.str.strip().str.replace().str.title()` bunu düzəldəcək
        if i % 6 == 0:
            sku = f"  {sku}_old "  # -> Step 04 və 05-də `.str.extract(r"(SKU-\d+)")` bunu təmizləyəcək
        if i % 8 == 0:
            category = f" {category}? "  # -> Step 04-də `.str.replace(r"[!?]", "")` bunu təmizləyəcək
        if i in (4, 15, 27):
            price = "N/A"  # -> Step 01-də `na_values=["N/A", "-"]` bunu NaN edəcək, Step 05-də `sales_patch` yamayacaq!
        if i in (9, 22):
            qty = "-"  # -> Step 01-də NaN olacaq, Step 04-də `Int64` + `fillna` ilə düzələcək
        if i in (6, 18, 30):
            discount = "N/A"  # -> Step 05-də `combine_first()` və Step 04-də `fillna()` bunu dolduracaq
        if i % 5 == 0:
            notes = "N/A"  # -> Step 04-də `fillna("No notes")` -> `replace("Standard order")` bunu düzəldəcək

        rows.append(
            {
                "order_id": order_id,
                "order_date": f"{month}-{day:02d}",  # -> Step 07-də `.str[:7]` ilə '2024-01' ayı çıxarılacaq!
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

    # 4. Siyahını `df` cədvəlinə çevirib kənar dəyərlər (outlier) və 2 təkrar sətir (duplicate) əlavə edirik ->
    #    Step 04-də outlier capping (`>50`, `<0`, `>1000`) və `drop_duplicates()` məhz bunları tutub düzəldəcək!
    df = pd.DataFrame(rows)
    df.loc[2, "quantity"] = 120
    df.loc[11, "unit_price"] = 9999.99 if quarter == "Q1" else -250.0
    duplicates = df.iloc[[1, 10]].copy()
    # 5. Hazır rüblük cədvəli `generate_sales_csvs()`-ə qaytarırıq.
    return pd.concat([df, duplicates], ignore_index=True)


def generate_sales_csvs(raw_dir: str = RAW_DIR) -> None:
    """ADDIM 2: `_build_quarter_sales()` ilə Q1 və Q2 cədvəllərini alıb `sales_q1.csv`, `sales_q2.csv`
    və `sales_patch.csv` fayllarını `data_raw/`-a yazır (Step 01, 03, 04, 05-in əsas girişi!)."""

    # 1. Yuxarıdakı köməkçi funksiyadan iki rübün cədvəlini alırıq.
    q1 = _build_quarter_sales("Q1", start_id=1001, months=["2024-01", "2024-02", "2024-03"])
    q2 = _build_quarter_sales("Q2", start_id=2001, months=["2024-04", "2024-05", "2024-06"])

    # 2. Hər iki CSV-nin əvvəlinə 2 `# ...` şərh sətri yazıb altına cədvəli əlavə edirik ->
    #    Step 01-də `pd.read_csv(..., skiprows=2)` məhz bu 2 sətri atlayıb oxuyacaq!
    for filename, df, label in [("sales_q1.csv", q1, "Q1"), ("sales_q2.csv", q2, "Q2")]:
        path = os.path.join(raw_dir, filename)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(f"# RetailPulse POS Export ({label})\n")
            handle.write("# Columns contain intentional NA sentinels: N/A and -\n")
            df.to_csv(handle, index=False)

    # 3. Yuxarıda `i in (4, 6, 15, 18, 27)` sətirlərində bilərəkdən "N/A" qoyduğumuz sifarişlər (`ORD-1005`, `ORD-1007` və s.)
    #    üçün yamaq qiymət/endirim cədvəli yazırıq -> Step 05-də `combine_first()` məhz bu fayldan boşluqları yamayacaq!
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
    """ADDIM 3: `returns_broken.txt` faylını yaradır -> Step 01-dəki `parse_returns_with_dialect()` funksiyası
    xüsusi `PipeDialect` (delimiter='|') ilə məhz bu faylı oxuyacaq."""

    # 2-ci sətirdə dırnaq içində bilərəkdən '|' qoyuruq ("Wrong size | exchange requested") ki, `PipeDialect`-in gücü görünsün.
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
    """ADDIM 4: 20 müştəridən ibarət `customers.json` yaradır -> Step 01-də `json.loads` + `pd.read_json` oxuyacaq,
    sonra Step 05 satışlarla `customer_id` üzrə inner merge edib şəhər və müştəri səviyyəsini əlavə edəcək."""

    cities = ["Baku", "Ganja", "Sumqayit", "Sheki", "Lankaran"]
    tiers = ["Bronze", "Silver", "Gold"]
    records = []
    # `CUST-001`..`CUST-020` siyahısı `_build_quarter_sales()`-dakı müştəri ID-ləri ilə 1-ə-1 uyğunlaşır.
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
        json.dump(records, handle, indent=2)


def generate_products_excel(raw_dir: str = RAW_DIR) -> None:
    """ADDIM 5: 2 vərəqli (`Catalog`, `Suppliers`) `products.xlsx` yaradır -> Step 01 `pd.ExcelFile` ilə oxuyacaq,
    Step 05 isə əvvəl `Catalog`-u `sku` ilə left merge, sonra `Suppliers`-ı `supplier_id` ilə `.join()` edəcək!"""

    # 1. `Catalog` vərəqi: `sku` sütunu satışlarla, `supplier_id` sütunu isə aşağıdakı `Suppliers` vərəqi ilə bağlanır (körpü rolu).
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
    # 2. `Suppliers` vərəqi: Step 05-də indeksə çevrilib `Catalog`-dan gələn `supplier_id` ilə birləşdiriləcək.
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
    """ADDIM 6: `targets.xml` və `promos.html` yaradır -> Step 01-dəki `load_structured_sources()` funksiyası
    XML (`lxml.objectify` + `pd.read_xml`) və HTML (`pd.read_html`) oxumağı məhz bu 2 faylda tətbiq edəcək."""

    # 1. 4 bölgə x 2 rüb (8 `<target>` elementi) olan XML faylını yığıb yazırıq.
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

    # 2. İçində `<table>` olan oflayn HTML səhifəsini yazırıq -> Step 01-də `pd.read_html()` bu cədvəli oxuyacaq.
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
    """ORCHESTRATOR: `main.py`-ın ən birinci çağırdığı funksiya.
    Bütün 8 xam faylı `data_raw/`-a yazıb hazır edir ki, sonrakı bütün addımlar (Step 01–07) işləyə bilsin!"""

    # 1. Təsadüfi generatoru 42-yə kilidləyirik ki, hər icrada eyni fayllar və eyni nəticələr alınsın.
    np.random.seed(42)
    # 2. Əvvəl qovluqları yaradır, sonra 5 generator funksiyasını ard-arda çağırıb 8 faylı diskə yazırıq.
    ensure_directories()
    generate_sales_csvs(RAW_DIR)
    generate_returns_text(RAW_DIR)
    generate_customers_json(RAW_DIR)
    generate_products_excel(RAW_DIR)
    generate_targets_xml_and_promos_html(RAW_DIR)

    # 3. Yaranan 8 faylın siyahısını çap edib `context["raw_files"]` kimi `main.py`-a qaytarırıq.
    files = sorted(os.listdir(RAW_DIR))
    print(f"[Step 00] Generated {len(files)} offline files in {RAW_DIR}/: {', '.join(files)}")
    result = {} if context is None else context
    result["raw_files"] = files
    return result


if __name__ == "__main__":
    run()
