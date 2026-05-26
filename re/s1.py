# Exercițiul 1: Accesați pagina http://quotes.toscrape.com și extrageți toate citatele,
# autorii și tag-urile de pe prima pagină. Salvați rezultatul într-un DataFrame pandas
# cu coloanele: 'quote', 'author', 'tags' (tags este o listă de șiruri).

import os
os.environ.pop("SSLKEYLOGFILE", None)

import requests
from bs4 import BeautifulSoup
import pandas as pd

url = "http://quotes.toscrape.com"

response = requests.get(url, timeout=10)
response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")

quotes = soup.find_all("div", class_="quote")

rows = []

for q in quotes:
    quote_text = q.find("span", class_="text").get_text(strip=True)
    author = q.find("small", class_="author").get_text(strip=True)

    tags = []
    tag_elements = q.find_all("a", class_="tag")

    for tag in tag_elements:
        tags.append(tag.get_text(strip=True))

    rows.append({
        "quote": quote_text,
        "author": author,
        "tags": tags
    })

df = pd.DataFrame(rows)

print(df)