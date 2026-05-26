# Exercițiul 1: Extrageți titlul, prețul și disponibilitatea cărților de pe pagina principală
# a site-ului http://books.toscrape.com. Normalizați prețurile (float) și disponibilitatea
# (1 pentru "In stock", 0 altfel), apoi stocați-le într-un DataFrame pandas.

import os
os.environ.pop("SSLKEYLOGFILE", None)

import re
import requests
from bs4 import BeautifulSoup
import pandas as pd


url = "http://books.toscrape.com/"

response = requests.get(url, timeout=10)
response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")

books = soup.find_all("article", class_="product_pod")

rows = []

for book in books:
    # Titlul complet se află în atributul "title" al tagului <a>
    title = book.find("h3").find("a")["title"]

    # Prețul este text de forma "£51.77"
    price_text = book.find("p", class_="price_color").get_text(strip=True)

    # Extragem doar numărul din text, ca să evităm probleme cu simbolul £
    price_match = re.search(r"\d+\.\d+", price_text)
    price = float(price_match.group()) if price_match else None

    # Disponibilitatea este text de forma "In stock"
    availability_text = book.find("p", class_="instock availability").get_text(" ", strip=True)

    availability = 1 if "In stock" in availability_text else 0

    rows.append({
        "title": title,
        "price": price,
        "availability": availability
    })

df = pd.DataFrame(rows)

print(df)
print()
print(df.info())