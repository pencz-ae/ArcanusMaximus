#!/usr/bin/env python3
"""
market_analysis_etsy.py

Exemplo de uso:
    python market_analysis_etsy.py \
        --keywords "art print" \
        --country PL \
        --year 2025 \
        --api_key YOUR_API_KEY \
        [--use_oauth] \
        [--start_date YYYY-MM-DD] \
        [--end_date YYYY-MM-DD]

Requisitos:
    pip install requests pandas python-dateutil pytrends holidays aiohttp pytest
"""

import os
import sys
import argparse
import logging
import asyncio
from datetime import datetime
from typing import List, Dict, Tuple

import aiohttp
import pandas as pd
from dateutil import tz
from pytrends.request import TrendReq
import holidays

# -------------------- Configurações --------------------

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

BASE_URL = os.getenv("ETSY_API_URL", "https://openapi.etsy.com/v2")
EXCHANGE_API = os.getenv("EXCHANGE_API_URL", "https://api.exchangerate.host/convert")
TIMEZONE = tz.gettz("Europe/Warsaw")

# -------------------- Autenticação --------------------

class EtsyClient:
    def __init__(self, api_key: str, shared_secret: str = None, use_oauth: bool = False):
        self.api_key = api_key
        self.shared_secret = shared_secret
        self.use_oauth = use_oauth
        # OAuth placeholder if needed
        self.auth_header = {"x-api-key": api_key}

    async def fetch(self, session: aiohttp.ClientSession, url: str, params: dict) -> dict:
        for attempt in range(3):
            async with session.get(url, params=params, headers=self.auth_header) as resp:
                text = await resp.text()
                if resp.status == 200:
                    return await resp.json()
                if resp.status in (429, 500, 502, 503):
                    logger.warning(f"{url} -> {resp.status}, retry {attempt+1}/3")
                    await asyncio.sleep(2 ** attempt)
                    continue
                logger.error(f"{url} -> Unexpected status {resp.status}: {text[:200]}")
                return {}
        logger.error(f"{url} -> Failed after retries")
        return {}

# -------------------- ETL Assíncrono --------------------

async def fetch_listings(client: EtsyClient, keywords: str, country: str, limit: int = 100) -> pd.DataFrame:
    logger.info(f"Fetching listings for {keywords} -> {country}")
    async with aiohttp.ClientSession() as session:
        listings = []
        offset = 0
        fields = ",".join([
            "listing_id,shop_id,creation_tsz,views,num_favorers",
            "title,price,currency_code,quantity,sold_quantity",
            "tags,materials,image_count,category_path"
        ])
        while True:
            params = {
                "api_key": client.api_key,
                "keywords": keywords,
                "shipping_country": country,
                "limit": limit,
                "offset": offset,
                "fields": fields
            }
            data = await client.fetch(session, f"{BASE_URL}/listings/active", params)
            batch = data.get("results", [])
            if not batch:
                break
            listings.extend(batch)
            if len(batch) < limit:
                break
            offset += limit
        return pd.DataFrame(listings)

async def fetch_transactions(client: EtsyClient, listing_ids: List[int]) -> pd.DataFrame:
    logger.info(f"Fetching transactions for {len(listing_ids)} listings")
    async with aiohttp.ClientSession() as session:
        tasks = []
        for lid in listing_ids:
            url = f"{BASE_URL}/listings/{lid}/transactions"
            params = {"api_key": client.api_key, "includes": "Buyer"}
            tasks.append(client.fetch(session, url, params))
        results = await asyncio.gather(*tasks)
    rows = []
    for data in results:
        for t in data.get("results", []):
            rows.append({
                "listing_id": t["listing_id"],
                "transaction_id": t["transaction_id"],
                "date": datetime.fromtimestamp(t["creation_tsz"], tz=TIMEZONE),
                "price": float(t["price"]),
                "currency_code": t["currency_code"],
                "quantity": int(t["quantity"]),
                "shipping_cost": float(t.get("shipping_cost", 0)),
                "buyer_country": t.get("Buyer", {}).get("country_id"),
                "buyer_state": t.get("Buyer", {}).get("state")
            })
    return pd.DataFrame(rows)

# -------------------- Utilitário de câmbio em lote --------------------

def batch_convert_currencies(df: pd.DataFrame, to_cur: str = "EUR") -> pd.DataFrame:
    # Agrupa por moeda e soma valor
    rates = {}
    for cur in df["currency_code"].unique():
        amount = df[df["currency_code"] == cur]["price"].sum() + df[df["currency_code"] == cur]["shipping_cost"].sum()
        resp = requests.get(EXCHANGE_API, params={"from": cur, "to": to_cur, "amount": 1}).json()
        rates[cur] = resp.get("result", 1)
    df["revenue_eur"] = df.apply(lambda x: (x["price"] + x["shipping_cost"]) * rates.get(x["currency_code"], 1), axis=1)
    return df

# -------------------- Análises --------------------

def analyze(df_tx: pd.DataFrame, df_list: pd.DataFrame, year: int, keywords: str, country: str):
    df_tx = batch_convert_currencies(df_tx)
    df_tx["month"] = df_tx["date"].dt.to_period("M")
    df_year = df_tx[df_tx["date"].dt.year == year]

    # 1. Métricas mensais
    monthly = df_year.groupby("month").agg(
        volume=("transaction_id", "count"),
        revenue_total=("revenue_eur", "sum"),
        AOV=("revenue_eur", "mean"),
        price_std=("revenue_eur", "std"),
        avg_shipping=("shipping_cost", "mean")
    ).reset_index()
    monthly["price_cv"] = monthly["price_std"] / monthly["AOV"]

    # 2. Categoria e tags
    df_year["category"] = df_year["listing_id"].map(df_list.set_index("listing_id")["category_path"])
    cat = df_year.groupby("category").agg(
        volume=("transaction_id","count"),
        revenue=("revenue_eur","sum"),
        price_mean=("revenue_eur","mean")
    ).nlargest(10, "volume").reset_index()

    tags = df_list[["listing_id","tags"]].explode("tags")
    df_tags = df_year.merge(tags, on="listing_id")
    tag = df_tags.groupby("tags").agg(
        volume=("transaction_id","count"),
        revenue=("revenue_eur","sum")
    ).nlargest(10, "volume").reset_index()

    # 3. Listing health
    health = df_list.set_index("listing_id").join(
        df_year.groupby("listing_id").size().rename("sales_count")
    )
    health["conversion_rate"] = health["sales_count"] / health["views"].replace(0, pd.NA)
    health = health.nlargest(10, "conversion_rate").reset_index()

    # 4. Trends & feriados
    trends = TrendReq(hl="en-US", tz=360)
    trends.build_payload([keywords], timeframe=f"{year}-01-01 {year}-12-31", geo=country)
    trend_df = trends.interest_over_time().resample("M").mean().rename(columns={keywords: "trend"})

    hols = holidays.CountryHoliday(country, years=[year])
    df_year["is_hol"] = df_year["date"].dt.date.isin(hols)
    hol_sales = df_year[df_year["is_hol"]].shape[0]

    return monthly, cat, tag, health, trend_df, hol_sales

# -------------------- Main --------------------

def main():
    p = argparse.ArgumentParser(description="Análise de Art Prints no Etsy")
    p.add_argument("--api_key", required=True, help="Etsy API Key")
    p.add_argument("--keywords", default="art print")
    p.add_argument("--country", default="PL")
    p.add_argument("--year", type=int, default=2025)
    args = p.parse_args()

    client = EtsyClient(args.api_key)
    loop = asyncio.get_event_loop()
    df_list = loop.run_until_complete(fetch_listings(client, args.keywords, args.country))
    df_tx   = loop.run_until_complete(fetch_transactions(client, df_list["listing_id"].tolist()))

    monthly, cat, tag, health, trend_df, hol_sales = analyze(df_tx, df_list, args.year, args.keywords, args.country)

    print("\n=== Métricas Mensais ===\n", monthly)
    print("\n=== Top Categorias ===\n", cat)
    print("\n=== Top Tags ===\n", tag)
    print("\n=== Listing Health ===\n", health)
    print("\n=== Google Trends ===\n", trend_df)
    print(f"\n=== Vendas em Feriados: {hol_sales} ===")

if __name__ == "__main__":
    main()
