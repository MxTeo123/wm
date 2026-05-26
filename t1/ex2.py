import os
os.environ.pop("SSLKEYLOGFILE", None)

import requests
from bs4 import BeautifulSoup
import pandas as pd

URL = "https://webscraper.io/test-sites/e-commerce/allinone/computers/laptops"

response = requests.get(URL, timeout=10)
response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")

products = soup.select(".thumbnail")

rows = []

for product in products:
    title_tag = product.select_one("a.title")
    price_tag = product.select_one(".price")
    description_tag = product.select_one(".description")
    reviews_tag = product.select_one(".ratings p")

    if title_tag is None or price_tag is None:
        continue

    title = title_tag.get_text(strip=True)

    price_text = price_tag.get_text(strip=True)
    price = float(price_text.replace("$", ""))

    description = description_tag.get_text(strip=True) if description_tag else ""

    reviews_text = reviews_tag.get_text(" ", strip=True) if reviews_tag else "0 reviews"
    reviews = int(reviews_text.split()[0])

    rows.append({
        "title": title,
        "price": price,
        "description": description,
        "reviews": reviews
    })

df = pd.DataFrame(rows)

df_cleaned = df.drop_duplicates()

df_cleaned.to_csv("scraped_products.csv", index=False)

print(df_cleaned.head())
print(f"Am extras {len(df_cleaned)} produse.")