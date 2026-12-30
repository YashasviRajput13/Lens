import json
import re
from itertools import combinations
from typing import Any

from rapidfuzz.fuzz import ratio
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CLUE_KEYS = ("emails", "pgp", "btc", "xmr", "jabber_icq", "ips", "onion")
HIGH_HARM_KEYWORDS = ("ransomware", "zero-day", "0day", "rce", "exploit", "leak", "breach")
ACCESS_KEYWORDS = ("rdp", "vpn", "admin", "access", "credentials", "stealer", "combo")


def aggregate_by_user(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    users: dict[str, dict[str, Any]] = {}
    for record in records:
        username = record["username"]
        user = users.setdefault(
            username,
            {
                "username": username,
                "platforms": [],
                "roles": [],
                "messages": [],
                "extracted": {key: [] for key in CLUE_KEYS},
                "first_seen": record.get("first_seen") or record["timestamp"],
                "last_seen": record.get("last_seen") or record["timestamp"],
            },
        )
        user["platforms"].append(record["platform"])
        user["roles"].append(record["role"])
        user["messages"].append(record["message"])
        user["first_seen"] = min(
            user["first_seen"], record.get("first_seen") or record["timestamp"]
        )
        user["last_seen"] = max(
            user["last_seen"], record.get("last_seen") or record["timestamp"]
        )
        extracted = record.get("extracted")
        if extracted is None:
            extracted = record.get("extracted_json", {})
            if isinstance(extracted, str):
                extracted = json.loads(extracted)
        for key in CLUE_KEYS:
            user["extracted"][key].extend(extracted.get(key, []))

    for user in users.values():
        user["platforms"] = sorted(set(user["platforms"]))
        user["roles"] = sorted(set(user["roles"]))
        user["extracted"] = {
            key: sorted(set(values)) for key, values in user["extracted"].items()
        }
    return users


def compute_stylometry(users: dict[str, dict[str, Any]]) -> dict[tuple[str, str], float]:
    usernames = sorted(users)
    if len(usernames) < 2:
        return {}
    documents = [
        " ".join(str(message) for message in users[name].get("messages", []))
        for name in usernames
    ]
    if not any(document.strip() for document in documents):
        return {}
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError:
        return {}
    similarities = cosine_similarity(matrix)
    return {
        (usernames[left], usernames[right]): float(similarities[left, right])
        for left, right in combinations(range(len(usernames)), 2)
    }


def _pair_similarity(
    similarities: dict[tuple[str, str], float], user_a: str, user_b: str
) -> float:
    return similarities.get((user_a, user_b), similarities.get((user_b, user_a), 0.0))


def find_attribution_matches(
    users: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    similarities = compute_stylometry(users)
    matches: list[dict[str, Any]] = []
    for user_a, user_b in combinations(sorted(users), 2):
        data_a = users[user_a]
        data_b = users[user_b]
        score = 0
        reasons: list[str] = []
        weights = {
            "pgp": ("PGP", 40),
            "btc": ("BTC", 40),
            "xmr": ("XMR", 40),
            "emails": ("email", 35),
            "jabber_icq": ("Jabber/ICQ", 30),
            "ips": ("IP", 30),
            "onion": (".onion", 30),
        }
        for key, (label, points) in weights.items():
            shared = sorted(
                set(data_a.get("extracted", {}).get(key, []))
                & set(data_b.get("extracted", {}).get(key, []))
            )
            if shared:
                score += points
                reasons.append(f"Shared {label} (+{points}): {', '.join(shared)}")

        similarity = _pair_similarity(similarities, user_a, user_b)
        if similarity >= 0.45:
            points = round(similarity * 25)
            score += points
            reasons.append(f"Stylometry similarity {similarity:.2f} (+{points})")

        username_similarity = ratio(user_a, user_b)
        if username_similarity >= 70:
            score += 10
            reasons.append(f"Fuzzy username match {username_similarity:.0f}% (+10)")

        score = min(100, score)
        if score >= 25:
            matches.append(
                {
                    "user_a": user_a,
                    "user_b": user_b,
                    "pair_key": json.dumps(
                        (user_a, user_b), ensure_ascii=False, separators=(",", ":")
                    ),
                    "confidence": score,
                    "reasons": reasons,
                    "stylometry": similarity,
                }
            )
    return sorted(
        matches,
        key=lambda match: (-match["confidence"], match["user_a"], match["user_b"]),
    )


def calculate_risk_score(
    user_data: dict[str, Any],
) -> tuple[int, str, dict[str, int]]:
    text = " ".join(str(message).lower() for message in user_data.get("messages", []))

    def contains_keyword(keywords: tuple[str, ...]) -> bool:
        return any(
            re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", text) is not None
            for keyword in keywords
        )

    high_harm = 30 if contains_keyword(HIGH_HARM_KEYWORDS) else 0
    access = 22 if contains_keyword(ACCESS_KEYWORDS) else 0
    platforms = min(20, len(set(user_data.get("platforms", []))) * 10)
    activity = min(20, len(user_data.get("messages", [])) * 5)
    breakdown = {
        "High-harm keywords": high_harm,
        "Access/credential keywords": access,
        "Cross-platform reach": platforms,
        "Activity volume": activity,
    }
    total = min(100, sum(breakdown.values()))
    if total >= 75:
        tier = "CRITICAL"
    elif total >= 50:
        tier = "HIGH"
    elif total >= 25:
        tier = "MEDIUM"
    else:
        tier = "LOW"
    return total, tier, breakdown
