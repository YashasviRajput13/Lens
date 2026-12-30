import calendar
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from db import init_db, save_record
from extractor import extract_clues


PROJECT_DIR = Path(__file__).resolve().parent
REPORT_PATH = PROJECT_DIR / "south-asia-china-threat-actor-report.md"
COUNTRIES = ("Pakistan", "China", "Nepal", "Bangladesh")


def parse_table_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def parse_timestamp(date_text: str) -> str:
    if not date_text:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    month_match = re.search(
        r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)\b",
        date_text,
        re.IGNORECASE,
    )
    year_match = re.search(r"\b(20\d{2})\b", date_text)
    if not month_match or not year_match:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    month_name = month_match.group(1).lower()
    month = next(
        number
        for number, name in enumerate(calendar.month_abbr)
        if number and name.lower().startswith(month_name[:3])
    )
    year = int(year_match.group(1))
    day_match = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\b", date_text)
    day = int(day_match.group(1)) if day_match and int(day_match.group(1)) <= 31 else 1
    try:
        parsed = datetime(year, month, day, tzinfo=timezone.utc)
    except ValueError:
        parsed = datetime(year, month, 1, tzinfo=timezone.utc)
    return parsed.isoformat(timespec="seconds")


def classify_role(actor: str, platform: str, text: str) -> str:
    combined = f"{actor} {platform} {text}".lower()
    if "ransomware" in combined or "ransomware" in actor.lower():
        return "Ransomware"
    if any(term in combined for term in ("hacktivist", "hack-and-leak", "defac")):
        return "Hacktivist"
    if any(term in combined for term in ("initial access broker", "iab", "access broker")):
        return "Broker"
    if "buyer" in combined or "wtb" in combined:
        return "Buyer"
    if any(term in combined for term in ("seller", "sale", "for sale", "leak", "breach")):
        return "Seller"
    return "Unknown"


def source_from_cell(source_cell: str) -> str:
    urls = re.findall(r"https?://[^\s]+", source_cell)
    return "; ".join(url.rstrip(").]") for url in urls) if urls else source_cell


def parse_report() -> list[dict[str, str]]:
    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"Report not found: {REPORT_PATH}")

    records: list[dict[str, str]] = []
    country: str | None = None
    header: list[str] | None = None
    unnamed_counts: dict[str, int] = {}

    for line in REPORT_PATH.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"^# (.+)$", line)
        if heading:
            title = heading.group(1)
            country = next(
                (name for name in COUNTRIES if name.lower() in title.lower()),
                None,
            )
            header = None
            continue

        if country is None or not line.startswith("|"):
            continue
        cells = parse_table_row(line)
        if len(cells) < 3:
            continue
        lowered = [cell.lower() for cell in cells]
        if "actor" in lowered or "group" in lowered:
            header = lowered
            continue
        if all(re.fullmatch(r"[-: ]+", cell) for cell in cells):
            continue

        if not header or len(cells) != len(header):
            continue

        row = dict(zip(header, cells))
        actor = row.get("actor") or row.get("group") or "unnamed"
        date = row.get("date") or ""
        platform = row.get("platform") or (
            "Ransomware leak site" if "group" in row else "Unknown"
        )
        victim = row.get("victim / sector") or row.get("victim") or "Unknown"
        offered = row.get("what was offered") or row.get("detail") or ""
        status = row.get("status") or "Claimed"

        normalized_actor = actor.strip().strip('"')
        if normalized_actor.casefold() in {"unnamed", "unnattributed", "unknown"}:
            unnamed_counts[country] = unnamed_counts.get(country, 0) + 1
            username = f"Unnamed_{country}_{unnamed_counts[country]}"
        else:
            username = normalized_actor

        source = source_from_cell(row.get("source") or "")
        message = (
            f"[Country: {country}] [Status: {status}] "
            f"Victim: {victim}"
            + (f" | Offered: {offered}" if offered else "")
            + (f" | Source: {source}" if source else "")
        )
        records.append(
            {
                "username": username,
                "platform": platform,
                "role": classify_role(username, platform, message),
                "message": message,
                "timestamp": parse_timestamp(date),
            }
        )

    india_entries = [
        ("XForums_India_ICMR", "XForums", "Seller", "[Country: India] [Status: Claimed] Victim: ICMR / Indian Citizens | Offered: 815M database claim | Source: https://xforums.st/threads/india-815-millions-icmr-aadhar-database.719044/"),
        ("Onion_Leak_zzocdns", "Tor (.onion)", "Unknown", "[Country: India] [Status: Claimed] Victim: Unspecified India leak listing | Source: http://exhaiuw2wo45ttbgu53cugvhrehonvplz5d5hxfp5x3vv3lgorqb6vqd.onion/zzocdnsquuipzvsgzs"),
        ("XForums_DRDO", "XForums", "Seller", "[Country: India] [Status: Claimed] Victim: DRDO (drdo.gov.in) | Offered: Results/data claim | Source: https://xforums.st/threads/drdo-gov-in-results-by-x-forums.521044/"),
        ("Breach_Onion_Def", "Tor (.onion)", "Seller", "[Country: India] [Status: Claimed] Victim: Indian Defence (HQ IDS, DCyA, Army HQ, DRDO) | Offered: Sensitive defence data allegedly for sale | Source: http://breach5wmaffq6ikjuc4jdvez7qznkddj7sybmvg3b3nnix4c7yfu3id.onion/threads/indian-defence-data-breach-sensitive-indian-defence-data-allegedly-sourced-from-multiple-organisations-including-hq-ids-defence-cyber-agency-dcya-army-headquarters-and-drdo-for-sale-zvwlxm"),
        ("XForums_Police", "XForums", "Seller", "[Country: India] [Status: Claimed] Victim: Indian Criminal Database (police.gov.in) | Offered: 15.5M rows allegedly leaked | Source: https://xforums.st/threads/indians-criminal-database-leaked-15-5-millions-rows-police-gov-in.720626/"),
    ]
    for username, platform, role, message in india_entries:
        records.append(
            {
                "username": username,
                "platform": platform,
                "role": role,
                "message": message,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
    return records


def reset_database() -> None:
    import sqlite3

    db_path = PROJECT_DIR / "lens.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute("DROP TABLE IF EXISTS records")
        connection.execute("DROP TABLE IF EXISTS decisions")
    init_db()


def main() -> None:
    reset_database()
    records = parse_report()

    counts: dict[str, int] = {country: 0 for country in (*COUNTRIES, "India")}
    for record in records:
        country_match = re.search(r"\[Country:\s*(.*?)\]", record["message"])
        country = country_match.group(1) if country_match else "Other"
        counts[country] = counts.get(country, 0) + 1
        save_record(
            record["username"],
            record["platform"],
            record["role"],
            record["message"],
            extract_clues(record["message"]),
            record["timestamp"],
        )

    print(f"Loaded {len(records)} records")
    for country in ("Pakistan", "China", "Nepal", "Bangladesh", "India"):
        print(f"{country}: {counts.get(country, 0)}")


if __name__ == "__main__":
    main()
