import ipaddress
import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import pandas as pd
import streamlit as st
from streamlit_agraph import Config, Edge, Node, agraph

from db import init_db, load_all_records, load_decisions, save_decision, save_record
from engines import (
    aggregate_by_user,
    calculate_risk_score,
    compute_stylometry,
    find_attribution_matches,
)
from extractor import extract_clues
from summarizer import generate_dossier


PAGE_TITLE = "Lens - Threat Actor Profiling, Attribution & AI Analyst"
SUBTITLE = "Local-first CTI analysis over SHA-256 hash-chained SQLite records. Candidate links are leads, not proof."
COUNTRY_OPTIONS = ["All", "India", "Pakistan", "China", "Nepal", "Bangladesh", "Other"]
RISK_TIERS = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
CLUE_LABELS = {
    "pgp": "PGP",
    "btc": "Bitcoin",
    "xmr": "Monero",
    "emails": "Email",
    "jabber_icq": "Jabber/ICQ",
    "ips": "IP",
    "onion": ".onion",
}
INTENT_RULES = {
    "Initial Access": ("rdp", "vpn", "remote access", "initial access", "admin access"),
    "Credential Theft": ("credential", "password", "stealer", "combo", "logs", "cookie"),
    "Exploit/Ransomware": ("exploit", "zero-day", "0day", "rce", "ransomware", "breach"),
    "Money Laundering": ("money laundering", "launder", "cashout", "cash out", "mixer", "tumbling"),
    "Reconnaissance": ("recon", "reconnaissance", "scan", "scanning", "probe", "enumerate", "nmap"),
}


def _local_host_only(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    hostname = parsed.hostname.lower()
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _status_badge(label: str, kind: str) -> str:
    return (
        f'<span class="lens-pill lens-pill-{_escape(kind)}">'
        f"{_escape(label)}</span>"
    )


def _call_local_model(system_prompt: str, user_prompt: str, settings: dict[str, str]) -> tuple[str | None, str | None]:
    mode = settings["mode"]
    if mode == "Offline Template Mode":
        return None, None
    model = settings["model"].strip()
    if not model:
        return None, "Enter a model name to use the optional local model."

    if mode == "Local Ollama Mode":
        base_url = settings["url"].strip().rstrip("/")
        if not _local_host_only(base_url):
            return None, "Ollama requests are restricted to localhost for data privacy."
        endpoint = urllib.parse.urljoin(f"{base_url}/", "api/chat")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }
    else:
        endpoint = settings["url"].strip()
        if not _local_host_only(endpoint):
            return None, "API-compatible requests are restricted to localhost."
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }

    headers = {"Content-Type": "application/json"}
    api_key = settings.get("api_key", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return None, f"Local AI endpoint returned HTTP {error.code}. Falling back to offline analysis."
    except urllib.error.URLError as error:
        return None, f"Could not reach the local AI endpoint: {error.reason}. Falling back to offline analysis."
    except (TimeoutError, OSError) as error:
        return None, f"Local AI request failed: {error}. Falling back to offline analysis."
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, "Local AI endpoint returned invalid JSON. Falling back to offline analysis."

    try:
        content = (
            result["message"]["content"]
            if mode == "Local Ollama Mode"
            else result["choices"][0]["message"]["content"]
        )
    except (KeyError, IndexError, TypeError):
        return None, "Local AI response did not contain a recognized text result. Falling back to offline analysis."
    if not isinstance(content, str) or not content.strip():
        return None, "Local AI response was empty. Falling back to offline analysis."
    return content.strip(), None


def _record_citation(record: dict[str, Any]) -> str:
    return f"[{record['username']} | {record['record_hash'][:12]}]"


def _code_fence(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _linked_matches(username: str, matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [match for match in matches if username in (match["user_a"], match["user_b"])]


def _build_executive_brief(
    usernames: list[str],
    users: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
    matches: list[dict[str, Any]],
    decisions: dict[str, dict[str, str]],
) -> str:
    sections: list[str] = []
    for username in usernames:
        user_matches = []
        for match in _linked_matches(username, matches):
            enriched = dict(match)
            decision = decisions.get(match["pair_key"])
            enriched["status"] = decision["status"] if decision else "PENDING"
            user_matches.append(enriched)
        score, tier, breakdown = calculate_risk_score(users[username])
        sections.append(generate_dossier(username, users[username], score, tier, breakdown, user_matches))
        sections.append("## Exact Supporting Posts and Hashes")
        for record in records:
            if record["username"] != username:
                continue
            fence = _code_fence(record["message"])
            sections.extend([
                f"**Source:** {_record_citation(record)}",
                fence,
                record["message"],
                fence,
                "",
            ])
    return "\n\n---\n\n".join(sections)


def _get_match_similarity(left: str, right: str, similarities: dict[tuple[str, str], float]) -> float:
    return similarities.get((left, right), similarities.get((right, left), 0.0))


def _pair_verdict(
    left: str,
    right: str,
    shared: dict[str, list[str]],
    similarity: float,
    match: dict[str, Any] | None,
) -> str:
    hard_link_count = sum(bool(shared.get(key)) for key in ("pgp", "btc", "xmr", "emails", "jabber_icq"))
    infra_link_count = sum(bool(shared.get(key)) for key in ("ips", "onion"))
    if hard_link_count:
        conclusion = f"{left} and {right} share {hard_link_count} hard-identity indicator type(s), which is meaningful evidence of a possible common operator."
    elif infra_link_count:
        conclusion = f"{left} and {right} share {infra_link_count} infrastructure indicator type(s), which supports investigation but does not establish identity."
    elif similarity >= 0.45:
        conclusion = f"No hard identity or infrastructure clues overlap. Their writing-style similarity is {similarity:.2f}, a possible but inconclusive association."
    else:
        conclusion = f"No shared hard clues or infrastructure indicators were found, and the writing-style similarity is {similarity:.2f}. The available data does not support linking these profiles."
    if match:
        conclusion += f" The attribution engine score is {match['confidence']}% with these reasons: {'; '.join(match['reasons'])}."
    return conclusion


def _matching_records(records: list[dict[str, Any]], usernames: set[str], clue_key: str, clue: str) -> list[dict[str, Any]]:
    return [record for record in records if record["username"] in usernames and clue in record.get("extracted", {}).get(clue_key, [])]


def _citations_for(records: list[dict[str, Any]]) -> str:
    citations = list(dict.fromkeys(_record_citation(record) for record in records))
    return "\n\nSources: " + ", ".join(citations) if citations else ""


def _connected_profiles(username: str, matches: list[dict[str, Any]]) -> set[str]:
    connected = {username}
    pending = [username]
    while pending:
        current = pending.pop()
        for match in _linked_matches(current, matches):
            other = match["user_b"] if match["user_a"] == current else match["user_a"]
            if other not in connected:
                connected.add(other)
                pending.append(other)
    return connected


def _shared_indicator_answer(query: str, users: dict[str, dict[str, Any]], records: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]] | None:
    lower_query = query.lower()
    if not any(term in lower_query for term in ("share", "shared", "same")):
        return None
    if "bitcoin" in lower_query or re.search(r"\bbtc\b|\bwallet\b", lower_query):
        selected_keys = ["btc"]
    elif "monero" in lower_query or re.search(r"\bxmr\b", lower_query):
        selected_keys = ["xmr"]
    elif "pgp" in lower_query:
        selected_keys = ["pgp"]
    elif "jabber" in lower_query or re.search(r"\bicq\b", lower_query):
        selected_keys = ["jabber_icq"]
    elif "email" in lower_query:
        selected_keys = ["emails"]
    elif "onion" in lower_query:
        selected_keys = ["onion"]
    elif re.search(r"\bip\b|\binfrastructure\b", lower_query):
        selected_keys = ["ips"]
    else:
        selected_keys = list(CLUE_LABELS)
    findings: list[str] = []
    evidence: list[dict[str, Any]] = []
    for clue_key in selected_keys:
        owners_by_clue: dict[str, set[str]] = {}
        for username, user in users.items():
            for clue in user["extracted"].get(clue_key, []):
                owners_by_clue.setdefault(clue, set()).add(username)
        for clue, owners in sorted(owners_by_clue.items()):
            if len(owners) >= 2:
                findings.append(f"- **{CLUE_LABELS[clue_key]} `{clue}`:** {', '.join(sorted(owners))}")
                evidence.extend(_matching_records(records, owners, clue_key, clue))
    if not findings:
        return "No shared indicator values of the requested type were found.", []
    return "Shared indicators found:\n" + "\n".join(findings), evidence


def answer_from_records(query: str, records: list[dict[str, Any]], users: dict[str, dict[str, Any]], matches: list[dict[str, Any]]) -> str:
    if not records:
        return "The local database has no records yet."
    shared_answer = _shared_indicator_answer(query, users, records)
    if shared_answer is not None:
        answer, evidence = shared_answer
        return answer + _citations_for(evidence)
    lower_query = query.lower()
    country_names = ("India", "Pakistan", "China", "Nepal", "Bangladesh")
    requested_country = next(
        (country for country in country_names if country.casefold() in lower_query),
        None,
    )
    if requested_country:
        country_records = [
            record
            for record in records
            if re.search(
                rf"\[Country:\s*{re.escape(requested_country)}\s*\]",
                record["message"],
                re.IGNORECASE,
            )
        ]
        if country_records:
            actors = sorted({record["username"] for record in country_records})
            evidence = country_records[:8]
            return (
                f"{requested_country} has {len(country_records)} matching records "
                f"across {len(actors)} actors: {', '.join(actors[:12])}."
                + _citations_for(evidence)
            )
        return f"No {requested_country} records match the current filters."
    if "buyer" in lower_query and any(term in lower_query for term in ("highest", "top", "risk", "who")):
        buyers = {name: user for name, user in users.items() if any(role.casefold() == "buyer" for role in user["roles"])}
        if not buyers:
            return "No profiles with the Buyer role are recorded."
        ranked = sorted(((calculate_risk_score(user)[0], name) for name, user in buyers.items()), key=lambda item: (-item[0], item[1]))
        top_score = ranked[0][0]
        top_names = [name for score, name in ranked if score == top_score]
        lines = [f"- **{name}** — {calculate_risk_score(users[name])[0]}/100 ({calculate_risk_score(users[name])[1]})" for name in top_names]
        evidence = [record for record in records if record["username"] in set(top_names)]
        return "Highest-risk recorded buyer(s):\n" + "\n".join(lines) + _citations_for(evidence)
    if "record" in lower_query and any(term in lower_query for term in ("how many", "count", "total")):
        return f"The database contains {len(records)} logged records across {len(users)} profiles." + _citations_for(records[:3])
    mentioned = [name for name in users if name.casefold() in lower_query]
    if mentioned:
        username = max(mentioned, key=len)
        linked_names = _connected_profiles(username, matches)
        profile_lines = []
        for linked_name in sorted(linked_names):
            user = users[linked_name]
            score, tier, _ = calculate_risk_score(user)
            profile_lines.append(f"- **{linked_name}** — {score}/100 ({tier}); roles: {', '.join(user['roles'])}; platforms: {', '.join(user['platforms'])}; timeline: {user['first_seen']} to {user['last_seen']}")
        match_lines = [f"- {match['user_a']} ↔ {match['user_b']} ({match['confidence']}%): {'; '.join(match['reasons'])}" for match in matches if match["user_a"] in linked_names and match["user_b"] in linked_names]
        answer = "Profiles linked to the requested handle:\n" + "\n".join(profile_lines)
        if match_lines:
            answer += "\n\nAttribution evidence:\n" + "\n".join(match_lines)
        evidence = [record for record in records if record["username"] in linked_names]
        return answer + _citations_for(evidence)
    if any(term in lower_query for term in ("highest risk", "highest-risk", "top risk")):
        ranked = sorted(((calculate_risk_score(user)[0], name) for name, user in users.items()), key=lambda item: (-item[0], item[1]))
        top_score = ranked[0][0]
        top_names = [name for score, name in ranked if score == top_score]
        lines = [f"- **{name}** — {calculate_risk_score(users[name])[0]}/100 ({calculate_risk_score(users[name])[1]})" for name in top_names]
        evidence = [record for record in records if record["username"] in set(top_names)]
        return "Highest-risk recorded profile(s):\n" + "\n".join(lines) + _citations_for(evidence)
    known_profiles = ", ".join(sorted(users))
    return ("I couldn't map that question to a supported query over the local records. Try asking for the highest-risk buyer, shared Bitcoin/PGP indicators, or everything linked to a recorded handle. Profiles in the database: " + known_profiles + _citations_for(records[:3]))


st.set_page_config(page_title=PAGE_TITLE, layout="wide")

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --lens-bg: #0B1120;
        --lens-card: #111827;
        --lens-border: #1F2937;
        --lens-text: #E5E7EB;
        --lens-muted: #94A3B8;
        --lens-cyan: #38BDF8;
        --lens-green: #10B981;
        --lens-amber: #F59E0B;
        --lens-orange: #F97316;
        --lens-red: #EF4444;
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--lens-bg);
        color: var(--lens-text);
    }
    [data-testid="stHeader"] { background: rgba(11, 17, 32, .92); }
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.15rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }
    [data-testid="stSidebar"] {
        background: #0D1526;
        border-right: 1px solid var(--lens-border);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
        color: var(--lens-text);
    }
    [data-testid="stCaptionContainer"], .lens-muted { color: var(--lens-muted) !important; }
    code, pre, [data-testid="stCode"] {
        font-family: "Cascadia Code", "SFMono-Regular", Consolas, monospace !important;
        color: #7DD3FC !important;
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: var(--lens-muted);
        border-bottom: 2px solid transparent;
        font-weight: 600;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: var(--lens-cyan);
        border-bottom-color: var(--lens-cyan);
    }
    [data-testid="stButton"] > button, [data-testid="stDownloadButton"] > button {
        border: 1px solid #334155;
        border-radius: 9px;
        background: #172235;
        color: #E2E8F0;
        transition: border-color .15s ease, background .15s ease, transform .15s ease;
    }
    [data-testid="stButton"] > button:hover, [data-testid="stDownloadButton"] > button:hover {
        border-color: var(--lens-cyan);
        background: #1B2B40;
        color: white;
        transform: translateY(-1px);
    }
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] [role="combobox"], [data-testid="stMultiSelect"] [role="combobox"] {
        background: #0F172A;
        border-color: #334155;
        color: var(--lens-text);
        border-radius: 8px;
    }
    [data-testid="stMultiSelect"] [data-baseweb="tag"] {
        background: rgba(56, 189, 248, .12) !important;
        border: 1px solid rgba(56, 189, 248, .35) !important;
        color: #7DD3FC !important;
    }
    [data-testid="stMultiSelect"] [data-baseweb="tag"] span { color: #7DD3FC !important; }
    [data-testid="stMultiSelect"] [data-baseweb="tag"] svg { fill: #7DD3FC !important; }
    [data-testid="stMetric"] {
        background: var(--lens-card);
        border: 1px solid var(--lens-border);
        border-radius: 12px;
        padding: 14px 16px;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--lens-border);
        border-radius: 10px;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--lens-border);
        border-radius: 10px;
        background: rgba(17, 24, 39, .65);
    }
    .lens-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 0 0 18px;
        color: #F8FAFC;
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: .14em;
    }
    .lens-version {
        border: 1px solid #334155;
        border-radius: 6px;
        padding: 3px 6px;
        color: var(--lens-cyan);
        font-size: .65rem;
        letter-spacing: .06em;
    }
    .lens-hero {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 20px;
        padding: 18px 22px;
        margin-bottom: 18px;
        border: 1px solid var(--lens-border);
        border-radius: 14px;
        background: linear-gradient(115deg, #111827 0%, #101B2D 65%, #102236 100%);
        box-shadow: 0 10px 28px rgba(0, 0, 0, .18);
    }
    .lens-hero h1 {
        margin: 0 0 5px;
        color: #F8FAFC;
        font-size: clamp(1.25rem, 2vw, 1.8rem);
        letter-spacing: -.025em;
    }
    .lens-hero p { margin: 0; color: var(--lens-muted); font-size: .9rem; }
    .lens-pill {
        display: inline-flex;
        align-items: center;
        border: 1px solid currentColor;
        border-radius: 999px;
        padding: 3px 9px;
        font-size: .69rem;
        font-weight: 800;
        letter-spacing: .06em;
        white-space: nowrap;
    }
    .lens-pill-cyan { color: var(--lens-cyan); background: rgba(56,189,248,.09); }
    .lens-pill-green { color: var(--lens-green); background: rgba(16,185,129,.09); }
    .lens-pill-amber { color: var(--lens-amber); background: rgba(245,158,11,.09); }
    .lens-pill-orange { color: var(--lens-orange); background: rgba(249,115,22,.09); }
    .lens-pill-red { color: var(--lens-red); background: rgba(239,68,68,.09); }
    .lens-kpis {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin: 0 0 22px;
    }
    .lens-kpi {
        position: relative;
        overflow: hidden;
        min-height: 92px;
        padding: 15px 17px;
        border: 1px solid var(--lens-border);
        border-radius: 11px;
        background: var(--lens-card);
    }
    .lens-kpi:before {
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: var(--kpi-accent);
        content: "";
    }
    .lens-kpi-label { color: var(--lens-muted); font-size: .78rem; font-weight: 650; }
    .lens-kpi-value { margin-top: 5px; color: #F8FAFC; font-size: 1.75rem; font-weight: 800; line-height: 1.1; }
    .lens-kpi-note { margin-top: 4px; color: #64748B; font-size: .69rem; }
    .lens-section-label {
        margin: 13px 0 7px;
        color: #64748B;
        font-size: .67rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .lens-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 8px 18px;
        margin: 0 0 10px;
        padding: 10px 13px;
        border: 1px solid var(--lens-border);
        border-radius: 9px;
        background: var(--lens-card);
        color: #CBD5E1;
        font-size: .78rem;
    }
    .lens-world-map {
        display: grid;
        grid-template-columns: minmax(0, 1fr) 310px;
        min-height: 430px;
        overflow: hidden;
        border: 1px solid var(--lens-border);
        border-radius: 14px;
        background: #0B1120;
    }
    .lens-map-canvas {
        min-width: 0;
        padding: 12px;
        background:
            radial-gradient(ellipse at 63% 45%, rgba(30, 41, 59, .38), transparent 58%),
            #0B1120;
    }
    .lens-map-canvas svg { display: block; width: 100%; height: auto; }
    .lens-map-panel {
        padding: 20px 18px;
        border-left: 1px solid var(--lens-border);
        background: linear-gradient(160deg, #171923, #111827 70%);
    }
    .lens-map-heading { margin: 0 0 5px; color: #F1F5F9; font-size: 1.05rem; font-weight: 750; }
    .lens-map-caption { margin: 0 0 18px; color: #94A3B8; font-size: .78rem; }
    .lens-map-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 22px; }
    .lens-map-stat strong { display: block; color: #F8FAFC; font-size: 1.15rem; }
    .lens-map-stat span { color: #94A3B8; font-size: .62rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
    .lens-map-list-head, .lens-map-row {
        display: grid;
        grid-template-columns: 24px minmax(0, 1fr) auto;
        align-items: center;
        gap: 8px;
    }
    .lens-map-list-head {
        padding: 9px 2px;
        border-bottom: 1px solid #334155;
        color: #94A3B8;
        font-size: .65rem;
        font-weight: 700;
        letter-spacing: .07em;
        text-transform: uppercase;
    }
    .lens-map-row { min-height: 39px; border-bottom: 1px solid rgba(51, 65, 85, .55); color: #CBD5E1; font-size: .78rem; }
    .lens-map-rank { color: #94A3B8; }
    .lens-map-country { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .lens-map-count { color: #F1F5F9; font-weight: 750; font-variant-numeric: tabular-nums; }
    .lens-map-bar { height: 4px; margin-top: 3px; border-radius: 99px; background: #263345; }
    .lens-map-bar span { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, #F97316, #EF4444); }
    .lens-map-note { margin: 14px 0 0; color: #94A3B8; font-size: .68rem; line-height: 1.45; }
    .lens-chat-starters { margin: 5px 0 12px; }
    @media (max-width: 1200px) {
        .lens-world-map { grid-template-columns: 1fr; }
        .lens-map-panel { border-top: 1px solid var(--lens-border); border-left: 0; }
    }
    @media (max-width: 850px) {
        .lens-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .lens-hero { align-items: flex-start; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        '<div class="lens-brand">LENS <span class="lens-version">v1.0</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="lens-section-label">Data Filters</div>', unsafe_allow_html=True)
    selected_countries = st.multiselect("Country", COUNTRY_OPTIONS, default=["All"])
    selected_risk_tiers = st.multiselect("Risk Tier", RISK_TIERS, default=RISK_TIERS)
    st.divider()
    st.markdown('<div class="lens-section-label">AI Engine</div>', unsafe_allow_html=True)
    mode = st.radio(
        "Backend",
        ["Offline Template Mode", "Local Ollama Mode", "Gemini / OpenAI-Compatible API Mode"],
        index=0,
    )
    backend_settings = {"mode": mode, "url": "", "model": "", "api_key": ""}
    if mode == "Local Ollama Mode":
        backend_settings["url"] = st.text_input("Ollama URL", value="http://localhost:11434")
        backend_settings["model"] = st.text_input("Ollama model", value="qwen2.5:3b")
        st.caption("Model requests are restricted to localhost.")
    elif mode == "Gemini / OpenAI-Compatible API Mode":
        backend_settings["url"] = st.text_input("API Base URL", value="http://localhost:1234/v1/chat/completions")
        backend_settings["model"] = st.text_input("Model Name", value="local-model")
        backend_settings["api_key"] = st.text_input("API Key", type="password")
        st.caption("For privacy, requests are restricted to loopback endpoints.")
    else:
        st.caption("Deterministic analysis; no model or API key required.")

init_db()
all_records = load_all_records()
if "All" in selected_countries or not selected_countries:
    country_records = all_records
else:
    country_records = []
    for record in all_records:
        match = re.search(r"\[Country:\s*(.*?)\]", record["message"])
        country = match.group(1).strip() if match else "Other"
        if country in selected_countries:
            country_records.append(record)

country_users = aggregate_by_user(country_records)
allowed_names = set()
scores_by_user: dict[str, tuple[int, str, dict[str, int]]] = {}
for name, user in country_users.items():
    score_info = calculate_risk_score(user)
    scores_by_user[name] = score_info
    if score_info[1] in selected_risk_tiers:
        allowed_names.add(name)
records = [record for record in country_records if record["username"] in allowed_names]
users = aggregate_by_user(records)
matches = find_attribution_matches(users)
decisions = load_decisions()
for match in matches:
    decision = decisions.get(match["pair_key"])
    match["status"] = decision["status"] if decision else "PENDING"

st.markdown(
    f"""
    <div class="lens-hero">
      <div>
        <h1>{_escape(PAGE_TITLE)}</h1>
        <p>{_escape(SUBTITLE)}</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
high_critical_count = sum(scores_by_user[name][1] in {"HIGH", "CRITICAL"} for name in users)
pending_match_count = sum(match["status"] == "PENDING" for match in matches)
kpi_values = [
    ("Total Records", len(records), "Filtered observations", "#38BDF8"),
    ("Unique Actors", len(users), "Distinct profiles", "#10B981"),
    ("High / Critical Actors", high_critical_count, "Priority profiles", "#F97316"),
    ("Pending Persona Matches", pending_match_count, "Awaiting analyst review", "#F59E0B"),
]
kpi_html = '<div class="lens-kpis">' + "".join(
    f'<div class="lens-kpi" style="--kpi-accent:{accent}">'
    f'<div class="lens-kpi-label">{_escape(label)}</div>'
    f'<div class="lens-kpi-value">{value}</div>'
    f'<div class="lens-kpi-note">{_escape(note)}</div></div>'
    for label, value, note, accent in kpi_values
) + "</div>"
st.markdown(kpi_html, unsafe_allow_html=True)
st.sidebar.divider()
st.sidebar.caption(f"Loaded {len(all_records):,} records · Showing {len(records):,} after filters")

tabs = st.tabs([
    "Intake Form",
    "Ranked Leaderboard",
    "Detective Corkboard (Graph)",
    "Human Approval (Matches)",
    "AI Briefs",
    "Persona Comparison",
    "Threat Triage",
    "Ask Lens (Analyst Chat)",
])

with tabs[0]:
    st.subheader("Submit an observation")
    with st.container(border=True):
        st.caption("Add sourced incident metadata. Indicators are extracted locally before the record is appended to the hash chain.")
        with st.form("intake_form", clear_on_submit=True):
            username = st.text_input("Username/Alias", placeholder="e.g. actor handle or Unnamed_Pakistan_1")
            platform = st.text_input("Platform/Forum", placeholder="e.g. Telegram, underground forum, leak site")
            role = st.selectbox("Role", ["Seller", "Buyer", "Broker", "Ransomware", "Hacktivist", "Unknown"])
            message = st.text_area(
                "Raw Post/Message",
                height=180,
                placeholder="Paste the observation text and include its source/context. Do not visit suspicious links.",
            )
            submitted = st.form_submit_button("Save observation")
    if submitted:
        if not username.strip() or not platform.strip() or not message.strip():
            st.error("Username, platform, and message are required.")
        else:
            clues = extract_clues(message)
            saved = save_record(username, platform, role, message, clues)
            st.toast("Observation saved to the local hash chain.", icon="✅")
            st.success(f"Saved · SHA-256 {saved['record_hash'][:12]}…")
            st.code(saved["record_hash"], language="text")
            st.json(clues)
            st.rerun()

with tabs[1]:
    st.subheader("Ranked Leaderboard")
    if not users:
        st.info("No observations match the current filters.")
    else:
        leaderboard_rows = []
        scores: dict[str, tuple[int, str, dict[str, int]]] = {}
        for name, user in users.items():
            score, tier, breakdown = calculate_risk_score(user)
            scores[name] = (score, tier, breakdown)
            leaderboard_rows.append({
                "Username": name,
                "Risk Score": score,
                "Tier": tier,
                "Platforms": ", ".join(user["platforms"]),
                "Posts": len(user["messages"]),
                "First Seen": user["first_seen"],
                "Last Seen": user["last_seen"],
            })
        leaderboard = pd.DataFrame(leaderboard_rows).sort_values(["Risk Score", "Username"], ascending=[False, True])
        st.dataframe(
            leaderboard,
            width="stretch",
            hide_index=True,
            column_config={
                "Risk Score": st.column_config.ProgressColumn(
                    "Risk Score",
                    help="Deterministic priority score from recorded activity.",
                    format="%d",
                    min_value=0,
                    max_value=100,
                )
            },
        )
        selected = st.selectbox("View actor dossier", sorted(users))
        score, tier, breakdown = scores[selected]
        linked_matches = [match for match in matches if selected in (match["user_a"], match["user_b"])]
        with st.container(border=True):
            tier_color = {
                "CRITICAL": "red",
                "HIGH": "orange",
                "MEDIUM": "amber",
                "LOW": "green",
            }.get(tier, "cyan")
            st.markdown(
                f"### {_escape(selected)} &nbsp; {_status_badge(tier, tier_color)}",
                unsafe_allow_html=True,
            )
            st.markdown(generate_dossier(selected, users[selected], score, tier, breakdown, linked_matches))

with tabs[2]:
    st.subheader("Detective Corkboard")
    if not users:
        st.info("Add observations or broaden filters to populate the graph.")
    else:
        country_counts: dict[str, int] = {}
        for record in records:
            country_match = re.search(r"\[Country:\s*(.*?)\]", record["message"])
            country = country_match.group(1).strip() if country_match else "Other"
            country_counts[country] = country_counts.get(country, 0) + 1

        country_coordinates = {
            "Pakistan": (30.3753, 69.3451),
            "India": (20.5937, 78.9629),
            "China": (35.8617, 104.1954),
            "Nepal": (28.3949, 84.1240),
            "Bangladesh": (23.6850, 90.3563),
        }
        max_country_count = max(country_counts.values(), default=1)
        map_markers = []
        for country, count in country_counts.items():
            coordinates = country_coordinates.get(country)
            if coordinates is None:
                continue
            latitude, longitude = coordinates
            x = (longitude + 180) / 360 * 1000
            y = (90 - latitude) / 180 * 500
            radius = 8 + 15 * count / max_country_count
            map_markers.append(
                f'<g><title>{_escape(country)}: {count:,} records</title>'
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius + 7:.1f}" fill="#F97316" opacity=".12"/>'
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="#F97316" stroke="#FED7AA" stroke-width="2"/>'
                f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" fill="#111827" font-size="10" font-weight="800">{count}</text></g>'
            )

        ranked_countries = sorted(country_counts.items(), key=lambda item: (-item[1], item[0]))
        total_country_records = sum(country_counts.values())
        country_total = len(country_counts)
        top_two_share = (
            f"{100 * sum(count for _, count in ranked_countries[:2]) / total_country_records:.1f}%"
            if total_country_records else "0%"
        )
        max_bar_count = max(country_counts.values(), default=1)
        country_rows = "".join(
            '<div class="lens-map-row">'
            f'<span class="lens-map-rank">{index}</span>'
            '<div class="lens-map-country">'
            f'<span>{_escape(country)}</span>'
            f'<div class="lens-map-bar"><span style="width:{100 * count / max_bar_count:.1f}%"></span></div>'
            '</div>'
            f'<span class="lens-map-count">{count:,}</span>'
            '</div>'
            for index, (country, count) in enumerate(ranked_countries[:8], start=1)
        )
        map_html = f"""
        <div class="lens-world-map">
          <div class="lens-map-canvas">
            <svg viewBox="0 0 1000 500" role="img" aria-label="World map showing record counts by tagged country">
              <defs>
                <pattern id="lens-map-grid" width="50" height="50" patternUnits="userSpaceOnUse">
                  <path d="M 50 0 L 0 0 0 50" fill="none" stroke="#334155" stroke-width="1" opacity=".22"/>
                </pattern>
              </defs>
              <rect width="1000" height="500" fill="url(#lens-map-grid)"/>
              <g fill="#263241" stroke="#475569" stroke-width="2" stroke-linejoin="round" opacity=".9">
                <path d="M80 105 L130 65 200 47 263 70 305 105 287 143 257 160 238 195 199 202 174 180 145 185 119 159 88 151Z"/>
                <path d="M250 215 L282 225 305 250 300 285 319 315 306 350 293 389 273 362 266 327 247 295 238 258Z"/>
                <path d="M440 100 L463 82 495 88 512 108 496 126 470 126 450 117Z"/>
                <path d="M455 135 L495 125 529 148 541 190 527 226 510 262 489 294 472 264 465 226 448 188Z"/>
                <path d="M500 94 L546 62 609 55 666 68 707 58 775 77 823 108 862 133 837 158 798 153 776 176 736 166 704 185 673 165 636 173 604 152 571 157 542 134Z"/>
                <path d="M782 272 L826 263 867 283 878 315 852 340 810 335 785 311Z"/>
                <path d="M884 352 L904 346 919 357 908 370 889 367Z"/>
                <path d="M365 108 L381 97 393 104 387 119 373 122Z"/>
                <path d="M415 125 L426 118 434 125 427 135Z"/>
              </g>
              <g fill="none" stroke="#64748B" stroke-width="1" opacity=".22">
                <path d="M0 125H1000 M0 250H1000 M0 375H1000"/>
                <path d="M250 0V500 M500 0V500 M750 0V500"/>
              </g>
              {''.join(map_markers)}
            </svg>
            <div class="lens-map-note">● Bubble size reflects record count · Pins show the report’s country tag, not an actor’s inferred location.</div>
          </div>
          <aside class="lens-map-panel">
            <h3 class="lens-map-heading">Top countries</h3>
            <p class="lens-map-caption">Records per country, highest first</p>
            <div class="lens-map-stats">
              <div class="lens-map-stat"><strong>{total_country_records:,}</strong><span>Records</span></div>
              <div class="lens-map-stat"><strong>{country_total}</strong><span>Countries</span></div>
              <div class="lens-map-stat"><strong>{top_two_share}</strong><span>Top 2 share</span></div>
            </div>
            <div class="lens-map-list-head"><span>#</span><span>Location</span><span>Records</span></div>
            {country_rows or '<p class="lens-map-note">No country-tagged records match the current filters.</p>'}
          </aside>
        </div>
        """
        st.markdown(map_html, unsafe_allow_html=True)
        st.markdown("#### Actor–Indicator Relationship Graph")
        st.markdown(
            '<div class="lens-legend"><span>🔵 Actor handle</span>'
            '<span>🟠 PGP / wallet / email indicators</span>'
            '<span>🟢 IP / infrastructure / .onion</span></div>',
            unsafe_allow_html=True,
        )
        nodes = [Node(id=name, label=name, color="#38BDF8", size=28) for name in users]
        edges: list[Edge] = []
        clue_owners: dict[str, list[str]] = {}
        for username, user in users.items():
            for clue_type, clues in user["extracted"].items():
                for clue in clues:
                    clue_id = f"{clue_type}:{clue}"
                    clue_owners.setdefault(clue_id, []).append(username)
        for clue_id, owners in clue_owners.items():
            clue_type, label = clue_id.split(":", 1)
            node_color = "#10B981" if clue_type in {"ips", "onion"} else "#F97316"
            nodes.append(Node(id=clue_id, label=label, color=node_color, size=20))
            for username in sorted(set(owners)):
                edges.append(Edge(source=username, target=clue_id, label=clue_id.split(":", 1)[0]))
        with st.container(border=True):
            agraph(nodes=nodes, edges=edges, config=Config(width=1000, height=640, physics=True, groups={}))

with tabs[3]:
    st.subheader("Human Approval")
    if not matches:
        st.info("No candidate matches meet the 25% confidence threshold.")
    for index, match in enumerate(matches):
        pair_key = match["pair_key"]
        status = match["status"]
        with st.container(border=True):
            status_color = {"PENDING": "amber", "APPROVED": "green", "REJECTED": "red"}.get(status, "cyan")
            confidence_badge = _status_badge(f"{match['confidence']}% MATCH", "cyan")
            current_status_badge = _status_badge(status, status_color)
            st.markdown(
                f"**{_escape(match['user_a'])} ↔ {_escape(match['user_b'])}** "
                f"&nbsp; {confidence_badge} &nbsp; {current_status_badge}",
                unsafe_allow_html=True,
            )
            st.markdown("**Evidence for review**")
            for reason in match["reasons"]:
                st.markdown(f"- {_escape(reason)}")
            approve_col, reject_col = st.columns(2)
            with approve_col:
                if st.button("Approve Match", key=f"approve_{index}_{pair_key}", use_container_width=True):
                    save_decision(pair_key, match["user_a"], match["user_b"], "APPROVED")
                    st.rerun()
            with reject_col:
                if st.button("Reject Match", key=f"reject_{index}_{pair_key}", use_container_width=True):
                    save_decision(pair_key, match["user_a"], match["user_b"], "REJECTED")
                    st.rerun()

with tabs[4]:
    st.subheader("Executive Summarizer")
    actor_options = ["All High/Critical Actors", *sorted(users)]
    selected_actor = st.selectbox("Choose an actor or group", actor_options)
    if st.button("Generate AI Briefing", key="generate_briefing"):
        if selected_actor == "All High/Critical Actors":
            selected_actors = [name for name, (_, tier, _) in ((name, calculate_risk_score(user)) for name, user in users.items()) if tier in {"HIGH", "CRITICAL"}]
        else:
            selected_actors = [selected_actor]
        if selected_actors:
            briefing = _build_executive_brief(selected_actors, users, records, matches, decisions)
            system_prompt = "Write a concise analyst synopsis using only the supplied Lens records. Do not invent actors, facts, indicators, attribution, or citations. State uncertainty."
            synopsis, error = _call_local_model(system_prompt, briefing, backend_settings)
            st.session_state["lens_unified_briefing"] = briefing
            st.session_state["lens_unified_synopsis"] = synopsis
            st.session_state["lens_unified_error"] = error
        else:
            st.session_state["lens_unified_briefing"] = ""
    briefing = st.session_state.get("lens_unified_briefing")
    if briefing:
        with st.container(border=True):
            synopsis = st.session_state.get("lens_unified_synopsis")
            error = st.session_state.get("lens_unified_error")
            if synopsis:
                st.markdown("### Local model synopsis")
                st.markdown(synopsis)
            elif error:
                st.warning(f"{error} Showing the deterministic offline briefing.")
            st.markdown(briefing)
            st.download_button("Download Briefing (.md)", data=briefing, file_name="lens_ai_briefing.md", mime="text/markdown")
    elif not users:
        st.info("No records are available for the current filters.")

with tabs[5]:
    st.subheader("Persona Comparison")
    if len(users) < 2:
        st.info("At least two recorded profiles are needed for comparison.")
    else:
        profile_names = sorted(users)
        match_options = ["Manual selection"] + [f"{match['user_a']} ↔ {match['user_b']} ({match['confidence']}%)" for match in matches]
        selected_match_label = st.selectbox("Choose a candidate match or compare any two profiles", match_options)
        if selected_match_label != "Manual selection":
            selected_match = matches[match_options.index(selected_match_label) - 1]
            left_name, right_name = selected_match["user_a"], selected_match["user_b"]
        else:
            left_column, right_column = st.columns(2)
            left_name = left_column.selectbox("Profile A", profile_names, key="unified_profile_a")
            right_options = [name for name in profile_names if name != left_name]
            right_name = right_column.selectbox("Profile B", right_options, key="unified_profile_b")
        if st.button("Analyze Similarity", key="analyze_similarity"):
            left_user, right_user = users[left_name], users[right_name]
            shared = {key: sorted(set(left_user["extracted"].get(key, [])) & set(right_user["extracted"].get(key, []))) for key in CLUE_LABELS}
            similarity = _get_match_similarity(left_name, right_name, compute_stylometry(users))
            pair_match = next((match for match in matches if {match["user_a"], match["user_b"]} == {left_name, right_name}), None)
            verdict = _pair_verdict(left_name, right_name, shared, similarity, pair_match)
            ai_verdict, error = _call_local_model(
                "Give a cautious attribution verdict using only the comparison facts.",
                json.dumps({"profile_a": left_name, "profile_b": right_name, "shared_indicators": shared, "stylometry_similarity": similarity, "candidate_match": pair_match, "offline_verdict": verdict}, ensure_ascii=False),
                backend_settings,
            )
            st.session_state["lens_unified_comparison"] = {"left": left_name, "right": right_name, "shared": shared, "similarity": similarity, "match": pair_match, "verdict": verdict, "ai_verdict": ai_verdict, "error": error}
        comparison = st.session_state.get("lens_unified_comparison")
        if comparison:
            with st.container(border=True):
                left_name, right_name = comparison["left"], comparison["right"]
                left_column, right_column = st.columns(2)
                for column, name in ((left_column, left_name), (right_column, right_name)):
                    user = users[name]
                    score, tier, _ = calculate_risk_score(user)
                    column.markdown(f"### {name}")
                    column.write(f"**Role(s):** {', '.join(user['roles'])}")
                    column.write(f"**Platforms:** {', '.join(user['platforms'])}")
                    column.write(f"**Risk:** {score}/100 — {tier}")
                st.markdown("#### Shared hard clues and infrastructure")
                clue_columns = st.columns(3)
                for index, key in enumerate(CLUE_LABELS):
                    values = comparison["shared"].get(key, [])
                    clue_columns[index % 3].write(f"**{CLUE_LABELS[key]}:** {', '.join(values) if values else 'None'}")
                st.metric("Stylometry Similarity", f"{comparison['similarity']:.2f}")
                if comparison["match"]:
                    st.write(f"**Attribution engine score:** {comparison['match']['confidence']}%")
                    for reason in comparison["match"]["reasons"]:
                        st.write(f"- {reason}")
                if comparison["ai_verdict"]:
                    st.markdown("#### Local model verdict")
                    st.markdown(comparison["ai_verdict"])
                elif comparison["error"]:
                    st.warning(f"{comparison['error']} Showing the deterministic offline verdict.")
                st.markdown("#### Offline verdict")
                st.write(comparison["verdict"])

with tabs[6]:
    st.subheader("Threat Extraction & MITRE-Style Tagging")
    raw_message = st.text_area("Paste a raw message or post", height=180, key="unified_triage_message")
    if st.button("Run AI Triage", key="run_triage"):
        if not raw_message.strip():
            st.error("Enter a message before running triage.")
        else:
            clues = extract_clues(raw_message)
            text = raw_message.casefold()
            intents = [intent for intent, keywords in INTENT_RULES.items() if any(re.search(rf"(?<!\w){re.escape(keyword)}s?(?!\w)", text) for keyword in keywords)]
            score, tier, breakdown = calculate_risk_score({"messages": [raw_message], "platforms": []})
            next_action = "Preserve the source and context, then route the indicators and message through the organization's approved incident-response or threat-intelligence review process." if tier in {"HIGH", "CRITICAL"} or any(intent in intents for intent in ("Initial Access", "Credential Theft", "Exploit/Ransomware")) else "Record the source and context, then correlate extracted indicators against approved internal telemetry."
            model_note, error = _call_local_model(
                "Provide a short supplemental triage note based only on the supplied message and deterministic tags.",
                json.dumps({"message": raw_message, "deterministic_intents": intents, "risk": {"score": score, "tier": tier, "breakdown": breakdown}, "extracted_indicators": clues}, ensure_ascii=False),
                backend_settings,
            )
            st.session_state["lens_unified_triage"] = {"clues": clues, "intents": intents, "score": score, "tier": tier, "breakdown": breakdown, "next_action": next_action, "model_note": model_note, "error": error}
    triage = st.session_state.get("lens_unified_triage")
    if triage:
        with st.container(border=True):
            st.markdown("#### Intent tags")
            if triage["intents"]:
                intent_badges = " ".join(
                    _status_badge(intent, "orange" if "Exploit" in intent else "cyan")
                    for intent in triage["intents"]
                )
                st.markdown(intent_badges, unsafe_allow_html=True)
            else:
                st.caption("No listed intent pattern detected.")
            tier_color = {
                "CRITICAL": "red",
                "HIGH": "orange",
                "MEDIUM": "amber",
                "LOW": "green",
            }.get(triage["tier"], "cyan")
            st.markdown(
                _status_badge(
                    f"{triage['tier']} · {triage['score']}/100", tier_color
                ),
                unsafe_allow_html=True,
            )
            st.markdown("#### Risk breakdown")
            for category, points in triage["breakdown"].items():
                st.write(f"- **{category}:** +{points}")
            st.markdown("#### Extracted indicators")
            st.json(triage["clues"])
            st.markdown("#### Recommended next action")
            st.write(triage["next_action"])
            if triage["model_note"]:
                st.markdown("#### Local model note")
                st.write(triage["model_note"])
            elif triage["error"]:
                st.warning(f"{triage['error']} Deterministic triage results are shown above.")

with tabs[7]:
    st.subheader("Ask Lens")
    st.caption("Answers are retrieved from the current filtered local database. Citations use [username | first 12 hash characters].")
    st.session_state.setdefault("lens_chat_history", [])
    st.markdown("**Quick queries**", help="Run a grounded query against the currently filtered records.")
    starter_columns = st.columns(3)
    starter_queries = (
        ("Highest-risk buyer", "Who is the highest risk buyer?"),
        ("Shared BTC wallets", "Which BTC wallets are shared?"),
        ("Pakistan leaks", "Show Pakistan leaks"),
    )
    suggested_question = None
    for column, (label, query_text) in zip(starter_columns, starter_queries):
        if column.button(label, key=f"ask_starter_{label}", use_container_width=True):
            suggested_question = query_text
    for item in st.session_state["lens_chat_history"]:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
    question = suggested_question or st.chat_input("Ask about risk, shared indicators, countries, or linked profiles")
    if question:
        st.session_state["lens_chat_history"].append({"role": "user", "content": question})
        answer = answer_from_records(question, records, users, matches)
        st.session_state["lens_chat_history"].append({"role": "assistant", "content": answer})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            st.markdown(answer)
