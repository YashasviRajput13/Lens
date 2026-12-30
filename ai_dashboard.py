import ipaddress
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import streamlit as st

from db import load_all_records, load_decisions
from engines import (
    aggregate_by_user,
    calculate_risk_score,
    compute_stylometry,
    find_attribution_matches,
)
from extractor import extract_clues
from summarizer import generate_dossier


PAGE_TITLE = "Lens AI — AI Analyst & Summarization Hub"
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
    "Credential Theft": (
        "credential",
        "password",
        "stealer",
        "combo",
        "logs",
        "cookie",
    ),
    "Exploit/Ransomware": (
        "exploit",
        "zero-day",
        "0day",
        "rce",
        "ransomware",
        "breach",
    ),
    "Money Laundering": (
        "money laundering",
        "launder",
        "cashout",
        "cash out",
        "mixer",
        "tumbling",
    ),
    "Reconnaissance": (
        "recon",
        "reconnaissance",
        "scan",
        "scanning",
        "probe",
        "enumerate",
        "nmap",
    ),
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


def _call_local_model(
    system_prompt: str, user_prompt: str, settings: dict[str, str]
) -> tuple[str | None, str | None]:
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
            return (
                None,
                "API-compatible requests are restricted to localhost. Hosted Gemini "
                "and other remote endpoints are not contacted by this dashboard.",
            )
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
        return None, f"Local AI endpoint returned HTTP {error.code}."
    except urllib.error.URLError as error:
        return None, f"Could not reach the local AI endpoint: {error.reason}."
    except (TimeoutError, OSError) as error:
        return None, f"Local AI request failed: {error}."
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, f"Local AI endpoint returned invalid JSON: {error}."

    try:
        if mode == "Local Ollama Mode":
            content = result["message"]["content"]
        else:
            content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None, "Local AI response did not contain a recognized text result."
    if not isinstance(content, str) or not content.strip():
        return None, "Local AI response was empty."
    return content.strip(), None


def _record_citation(record: dict[str, Any]) -> str:
    return f"[{record['username']} | {record['record_hash'][:12]}]"


def _code_fence(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _linked_matches(
    username: str, matches: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    return [
        match
        for match in matches
        if username in (match["user_a"], match["user_b"])
    ]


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
        sections.append(
            generate_dossier(
                username,
                users[username],
                score,
                tier,
                breakdown,
                user_matches,
            )
        )
        actor_records = [record for record in records if record["username"] == username]
        sections.append("## Exact Supporting Posts and Hashes")
        for record in actor_records:
            fence = _code_fence(record["message"])
            sections.extend(
                [
                    f"**Source:** {_record_citation(record)}",
                    fence,
                    record["message"],
                    fence,
                    "",
                ]
            )
    return "\n\n---\n\n".join(sections)


def _get_match_similarity(
    left: str,
    right: str,
    similarities: dict[tuple[str, str], float],
) -> float:
    return similarities.get((left, right), similarities.get((right, left), 0.0))


def _pair_verdict(
    left: str,
    right: str,
    shared: dict[str, list[str]],
    similarity: float,
    match: dict[str, Any] | None,
) -> str:
    hard_link_count = sum(
        bool(shared.get(key))
        for key in ("pgp", "btc", "xmr", "emails", "jabber_icq")
    )
    infra_link_count = sum(bool(shared.get(key)) for key in ("ips", "onion"))
    if hard_link_count:
        conclusion = (
            f"{left} and {right} share {hard_link_count} hard-identity indicator "
            f"type(s), which is meaningful evidence of a possible common operator."
        )
    elif infra_link_count:
        conclusion = (
            f"{left} and {right} share {infra_link_count} infrastructure indicator "
            "type(s), which supports investigation but does not establish identity."
        )
    elif similarity >= 0.45:
        conclusion = (
            f"No hard identity or infrastructure clues overlap. Their writing-style "
            f"similarity is {similarity:.2f}, a possible but inconclusive association."
        )
    else:
        conclusion = (
            "No shared hard clues or infrastructure indicators were found, and the "
            f"writing-style similarity is {similarity:.2f}. The available data does "
            "not support linking these profiles."
        )
    if match:
        conclusion += (
            f" The attribution engine score is {match['confidence']}% with these "
            f"reasons: {'; '.join(match['reasons'])}."
        )
    return conclusion


def _matching_records(
    records: list[dict[str, Any]], usernames: set[str], clue_key: str, clue: str
) -> list[dict[str, Any]]:
    return [
        record
        for record in records
        if record["username"] in usernames
        and clue in record.get("extracted", {}).get(clue_key, [])
    ]


def _citations_for(records: list[dict[str, Any]]) -> str:
    citations = list(dict.fromkeys(_record_citation(record) for record in records))
    if not citations:
        return ""
    return "\n\nSources: " + ", ".join(citations)


def _connected_profiles(
    username: str, matches: list[dict[str, Any]]
) -> set[str]:
    connected = {username}
    pending = [username]
    while pending:
        current = pending.pop()
        for match in _linked_matches(current, matches):
            other = (
                match["user_b"]
                if match["user_a"] == current
                else match["user_a"]
            )
            if other not in connected:
                connected.add(other)
                pending.append(other)
    return connected


def _shared_indicator_answer(
    query: str, users: dict[str, dict[str, Any]], records: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]]] | None:
    lower_query = query.lower()
    if not any(term in lower_query for term in ("share", "shared", "same")):
        return None

    selected_keys: list[str]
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
            if len(owners) < 2:
                continue
            findings.append(
                f"- **{CLUE_LABELS[clue_key]} `{clue}`:** "
                f"{', '.join(sorted(owners))}"
            )
            evidence.extend(_matching_records(records, owners, clue_key, clue))
    if not findings:
        return "No shared indicator values of the requested type were found.", []
    return "Shared indicators found:\n" + "\n".join(findings), evidence


def answer_from_records(
    query: str,
    records: list[dict[str, Any]],
    users: dict[str, dict[str, Any]],
    matches: list[dict[str, Any]],
) -> str:
    if not records:
        return "The local database has no records yet."

    shared_answer = _shared_indicator_answer(query, users, records)
    if shared_answer is not None:
        answer, evidence = shared_answer
        return answer + _citations_for(evidence)

    lower_query = query.lower()
    if "buyer" in lower_query and any(
        term in lower_query for term in ("highest", "top", "risk", "who")
    ):
        buyers = {
            username: user
            for username, user in users.items()
            if any(role.casefold() == "buyer" for role in user["roles"])
        }
        if not buyers:
            return "No profiles with the Buyer role are recorded."
        ranked = sorted(
            (
                (calculate_risk_score(user)[0], username, user)
                for username, user in buyers.items()
            ),
            key=lambda item: (-item[0], item[1]),
        )
        top_score = ranked[0][0]
        top_buyers = [item for item in ranked if item[0] == top_score]
        lines = [
            f"- **{username}** — {score}/100 "
            f"({calculate_risk_score(user)[1]})"
            for score, username, user in top_buyers
        ]
        evidence = [
            record
            for record in records
            if record["username"] in {item[1] for item in top_buyers}
        ]
        return "Highest-risk recorded buyer(s):\n" + "\n".join(lines) + _citations_for(evidence)

    if "record" in lower_query and any(
        term in lower_query for term in ("how many", "count", "total")
    ):
        return (
            f"The database contains {len(records)} logged records across "
            f"{len(users)} profiles."
            + _citations_for(records[:3])
        )

    mentioned = [
        username
        for username in users
        if username.casefold() in lower_query
    ]
    if mentioned:
        username = max(mentioned, key=len)
        linked_names = _connected_profiles(username, matches)
        profile_lines: list[str] = []
        for linked_name in sorted(linked_names):
            user = users[linked_name]
            score, tier, _ = calculate_risk_score(user)
            profile_lines.append(
                f"- **{linked_name}** — {score}/100 ({tier}); "
                f"roles: {', '.join(user['roles'])}; "
                f"platforms: {', '.join(user['platforms'])}; "
                f"timeline: {user['first_seen']} to {user['last_seen']}"
            )
        match_lines = [
            f"- {match['user_a']} ↔ {match['user_b']} "
            f"({match['confidence']}%): {'; '.join(match['reasons'])}"
            for match in matches
            if match["user_a"] in linked_names and match["user_b"] in linked_names
        ]
        answer = "Profiles linked to the requested handle:\n" + "\n".join(profile_lines)
        if match_lines:
            answer += "\n\nAttribution evidence:\n" + "\n".join(match_lines)
        evidence = [record for record in records if record["username"] in linked_names]
        return answer + _citations_for(evidence)

    if any(term in lower_query for term in ("highest risk", "highest-risk", "top risk")):
        ranked = sorted(
            (
                (calculate_risk_score(user)[0], username, user)
                for username, user in users.items()
            ),
            key=lambda item: (-item[0], item[1]),
        )
        top_score = ranked[0][0]
        top_profiles = [item for item in ranked if item[0] == top_score]
        lines = [
            f"- **{username}** — {score}/100 "
            f"({calculate_risk_score(user)[1]})"
            for score, username, user in top_profiles
        ]
        evidence = [
            record
            for record in records
            if record["username"] in {item[1] for item in top_profiles}
        ]
        return "Highest-risk recorded profile(s):\n" + "\n".join(lines) + _citations_for(evidence)

    known_profiles = ", ".join(sorted(users))
    return (
        "I couldn't map that question to a supported query over the local records. "
        "Try asking for the highest-risk buyer, shared Bitcoin/PGP indicators, or "
        f"everything linked to a recorded handle. Profiles in the database: {known_profiles}."
        + _citations_for(records[:3])
    )


st.set_page_config(page_title=PAGE_TITLE, layout="wide")
st.title(PAGE_TITLE)
st.caption("Local-first analysis over Lens SQLite records. Candidate links are leads, not proof.")

with st.sidebar:
    st.header("AI Engine")
    mode = st.radio(
        "Choose a backend",
        [
            "Offline Template Mode",
            "Local Ollama Mode",
            "Gemini / OpenAI-Compatible API Mode",
        ],
        index=0,
    )
    backend_settings = {"mode": mode, "url": "", "model": "", "api_key": ""}
    if mode == "Local Ollama Mode":
        backend_settings["url"] = st.text_input(
            "Ollama URL", value="http://localhost:11434"
        )
        backend_settings["model"] = st.text_input(
            "Ollama model", value="qwen2.5:3b"
        )
        st.caption("Model requests are restricted to localhost.")
    elif mode == "Gemini / OpenAI-Compatible API Mode":
        backend_settings["url"] = st.text_input(
            "Local OpenAI-compatible endpoint",
            value="http://localhost:1234/v1/chat/completions",
        )
        backend_settings["model"] = st.text_input(
            "Model name", value="local-model"
        )
        backend_settings["api_key"] = st.text_input(
            "API key (optional for local servers)", type="password"
        )
        st.caption(
            "For privacy, this mode only contacts loopback endpoints. Hosted Gemini "
            "and remote APIs are not contacted."
        )
    else:
        st.caption("Deterministic analysis; no model or API key required.")

COUNTRY_OPTIONS = ["All", "India", "Pakistan", "China", "Nepal", "Bangladesh", "Other"]
selected_countries = st.sidebar.multiselect(
    "Country",
    COUNTRY_OPTIONS,
    default=["All"],
)
all_records = load_all_records()
if "All" in selected_countries or not selected_countries:
    records = all_records
else:
    records = []
    for record in all_records:
        match = re.search(r"\[Country:\s*(.*?)\]", record["message"])
        country = match.group(1).strip() if match else "Other"
        if country in selected_countries:
            records.append(record)

decisions = load_decisions()
users = aggregate_by_user(records)
matches = find_attribution_matches(users)
for match in matches:
    decision = decisions.get(match["pair_key"])
    match["status"] = decision["status"] if decision else "PENDING"

scores = {
    username: calculate_risk_score(user)
    for username, user in users.items()
}
high_critical_count = sum(
    tier in {"HIGH", "CRITICAL"} for _, tier, _ in scores.values()
)
pending_count = sum(match["status"] == "PENDING" for match in matches)

kpi_columns = st.columns(4)
kpi_columns[0].metric("Total Logged Records", len(records))
kpi_columns[1].metric("Unique Profiles", len(users))
kpi_columns[2].metric("High/Critical Actors", high_critical_count)
kpi_columns[3].metric("Pending Persona Merges", pending_count)

tabs = st.tabs(
    [
        "Executive Summarizer",
        "Persona Comparison & Rebrand Analyst",
        "Threat Extraction & MITRE-Style Tagging",
        "Ask Lens",
    ]
)

with tabs[0]:
    st.subheader("Executive Summarizer")
    actor_options = ["All High/Critical Actors", *sorted(users)]
    selected_actor = st.selectbox("Choose an actor or group", actor_options)
    if st.button("Generate AI Briefing", key="generate_briefing"):
        if selected_actor == "All High/Critical Actors":
            selected_actors = [
                username
                for username, (_, tier, _) in scores.items()
                if tier in {"HIGH", "CRITICAL"}
            ]
        else:
            selected_actors = [selected_actor]

        if selected_actors:
            briefing = _build_executive_brief(
                selected_actors, users, records, matches, decisions
            )
            system_prompt = (
                "Write a concise analyst synopsis using only the supplied Lens "
                "records. Do not invent actors, facts, indicators, attribution, or "
                "citations. State uncertainty. The supplied deterministic briefing "
                "contains the authoritative facts."
            )
            synopsis, error = _call_local_model(
                system_prompt, briefing, backend_settings
            )
            st.session_state["lens_ai_briefing"] = briefing
            st.session_state["lens_ai_synopsis"] = synopsis
            st.session_state["lens_ai_briefing_error"] = error
        else:
            st.session_state["lens_ai_briefing"] = ""
            st.session_state["lens_ai_synopsis"] = None
            st.session_state["lens_ai_briefing_error"] = None

    briefing = st.session_state.get("lens_ai_briefing")
    if briefing:
        synopsis = st.session_state.get("lens_ai_synopsis")
        error = st.session_state.get("lens_ai_briefing_error")
        if synopsis:
            st.markdown("### Local model synopsis")
            st.markdown(synopsis)
            st.caption("Verify model-generated narrative against the sourced briefing below.")
        elif error:
            st.warning(f"{error} Showing the deterministic offline briefing.")
        st.markdown(briefing)
        st.download_button(
            "Download Briefing (.md)",
            data=briefing,
            file_name="lens_ai_briefing.md",
            mime="text/markdown",
            key="download_briefing",
        )
    elif selected_actor == "All High/Critical Actors" and users:
        st.info("Generate a briefing to see high/critical actor details.")
    elif not users:
        st.info("No records are available in lens.db yet.")

with tabs[1]:
    st.subheader("Persona Comparison & Rebrand Analyst")
    if len(users) < 2:
        st.info("At least two recorded profiles are needed for comparison.")
    else:
        profile_names = sorted(users)
        match_options = ["Manual selection"] + [
            f"{match['user_a']} ↔ {match['user_b']} ({match['confidence']}%)"
            for match in matches
        ]
        selected_match_label = st.selectbox(
            "Choose a candidate match or compare any two profiles",
            match_options,
        )
        selected_match = None
        if selected_match_label != "Manual selection":
            selected_match = matches[match_options.index(selected_match_label) - 1]
            left_name, right_name = selected_match["user_a"], selected_match["user_b"]
            st.write(f"Selected candidate: **{left_name}** ↔ **{right_name}**")
        else:
            left_column, right_column = st.columns(2)
            left_name = left_column.selectbox(
                "Profile A", profile_names, key="compare_profile_a"
            )
            right_options = [name for name in profile_names if name != left_name]
            right_name = right_column.selectbox(
                "Profile B", right_options, key="compare_profile_b"
            )

        if st.button("Analyze Similarity", key="analyze_similarity"):
            left_user, right_user = users[left_name], users[right_name]
            shared = {
                key: sorted(
                    set(left_user["extracted"].get(key, []))
                    & set(right_user["extracted"].get(key, []))
                )
                for key in CLUE_LABELS
            }
            similarities = compute_stylometry(users)
            similarity = _get_match_similarity(left_name, right_name, similarities)
            pair_match = next(
                (
                    match
                    for match in matches
                    if {match["user_a"], match["user_b"]}
                    == {left_name, right_name}
                ),
                None,
            )
            verdict = _pair_verdict(
                left_name, right_name, shared, similarity, pair_match
            )
            system_prompt = (
                "Give a cautious attribution verdict using only the comparison facts. "
                "Do not identify a real person or claim certainty. Explain that "
                "indicator overlap is not proof of common control."
            )
            ai_verdict, error = _call_local_model(
                system_prompt,
                json.dumps(
                    {
                        "profile_a": left_name,
                        "profile_b": right_name,
                        "shared_indicators": shared,
                        "stylometry_similarity": similarity,
                        "candidate_match": pair_match,
                        "offline_verdict": verdict,
                    },
                    ensure_ascii=False,
                ),
                backend_settings,
            )
            st.session_state["lens_ai_comparison"] = {
                "left": left_name,
                "right": right_name,
                "shared": shared,
                "similarity": similarity,
                "match": pair_match,
                "verdict": verdict,
                "ai_verdict": ai_verdict,
                "error": error,
            }

        comparison = st.session_state.get("lens_ai_comparison")
        if comparison:
            left_name, right_name = comparison["left"], comparison["right"]
            left_column, right_column = st.columns(2)
            for column, username in (
                (left_column, left_name),
                (right_column, right_name),
            ):
                user = users[username]
                score, tier, _ = calculate_risk_score(user)
                column.markdown(f"### {username}")
                column.write(f"**Role(s):** {', '.join(user['roles'])}")
                column.write(f"**Platforms:** {', '.join(user['platforms'])}")
                column.write(f"**Risk:** {score}/100 — {tier}")
            st.markdown("#### Shared hard clues and infrastructure")
            clue_columns = st.columns(3)
            for index, key in enumerate(CLUE_LABELS):
                values = comparison["shared"].get(key, [])
                clue_columns[index % 3].write(
                    f"**{CLUE_LABELS[key]}:** {', '.join(values) if values else 'None'}"
                )
            st.metric("Stylometry Similarity", f"{comparison['similarity']:.2f}")
            if comparison["match"]:
                st.write(
                    f"**Attribution engine score:** "
                    f"{comparison['match']['confidence']}%"
                )
                for reason in comparison["match"]["reasons"]:
                    st.write(f"- {reason}")
            if comparison["ai_verdict"]:
                st.markdown("#### Local model verdict")
                st.markdown(comparison["ai_verdict"])
                st.caption("Treat model commentary as supplementary, not attribution proof.")
            elif comparison["error"]:
                st.warning(
                    f"{comparison['error']} Showing the deterministic offline verdict."
                )
            st.markdown("#### Offline verdict")
            st.write(comparison["verdict"])

with tabs[2]:
    st.subheader("Threat Extraction & MITRE-Style Tagging")
    raw_message = st.text_area(
        "Paste a raw message or post",
        height=180,
        key="triage_message",
    )
    if st.button("Run AI Triage", key="run_triage"):
        if not raw_message.strip():
            st.error("Enter a message before running triage.")
        else:
            clues = extract_clues(raw_message)
            text = raw_message.casefold()
            intents = [
                intent
                for intent, keywords in INTENT_RULES.items()
                if any(
                    re.search(rf"(?<!\w){re.escape(keyword)}s?(?!\w)", text)
                    for keyword in keywords
                )
            ]
            score, tier, breakdown = calculate_risk_score(
                {"messages": [raw_message], "platforms": []}
            )
            if tier in {"HIGH", "CRITICAL"} or any(
                intent in intents
                for intent in (
                    "Initial Access",
                    "Credential Theft",
                    "Exploit/Ransomware",
                )
            ):
                next_action = (
                    "Preserve the source and context, then route the indicators and "
                    "message through the organization's approved incident-response "
                    "or threat-intelligence review process."
                )
            else:
                next_action = (
                    "Record the source and context, then correlate extracted "
                    "indicators against approved internal telemetry."
                )
            system_prompt = (
                "Provide a short supplemental triage note based only on the supplied "
                "message and deterministic tags. Do not provide attack instructions, "
                "invent indicators, or recommend interacting with suspicious systems."
            )
            model_note, error = _call_local_model(
                system_prompt,
                json.dumps(
                    {
                        "message": raw_message,
                        "deterministic_intents": intents,
                        "risk": {"score": score, "tier": tier, "breakdown": breakdown},
                        "extracted_indicators": clues,
                    },
                    ensure_ascii=False,
                ),
                backend_settings,
            )
            st.session_state["lens_ai_triage"] = {
                "clues": clues,
                "intents": intents,
                "score": score,
                "tier": tier,
                "breakdown": breakdown,
                "next_action": next_action,
                "model_note": model_note,
                "error": error,
            }

    triage = st.session_state.get("lens_ai_triage")
    if triage:
        st.markdown("#### Intent tags")
        st.write(", ".join(triage["intents"]) if triage["intents"] else "No listed intent pattern detected.")
        st.metric("Risk Level", f"{triage['tier']} — {triage['score']}/100")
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
            st.warning(
                f"{triage['error']} Deterministic triage results are shown above."
            )

with tabs[3]:
    st.subheader("Ask Lens")
    st.caption(
        "Answers are retrieved from the current local database. Citations use "
        "[username | first 12 hash characters]."
    )
    st.session_state.setdefault("lens_chat_history", [])
    for item in st.session_state["lens_chat_history"]:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    question = st.chat_input("Ask about risk, shared indicators, or linked profiles")
    if question:
        st.session_state["lens_chat_history"].append(
            {"role": "user", "content": question}
        )
        answer = answer_from_records(question, records, users, matches)
        st.session_state["lens_chat_history"].append(
            {"role": "assistant", "content": answer}
        )
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            st.markdown(answer)
