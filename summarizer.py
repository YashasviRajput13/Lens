from typing import Any


def generate_dossier(
    username: str,
    user_data: dict[str, Any],
    risk_score: int,
    tier: str,
    breakdown: dict[str, int],
    linked_matches: list[dict[str, Any]],
) -> str:
    roles = user_data.get("roles", [])
    platforms = user_data.get("platforms", [])
    extracted = user_data.get("extracted", {})
    lines = [
        f"# Actor Dossier: {username}",
        "",
        f"- **Priority tier:** {tier}",
        f"- **Criminal Risk Score:** {risk_score}/100",
        f"- **Roles:** {', '.join(roles) if roles else 'Unknown'}",
        f"- **Timeline:** {user_data.get('first_seen', 'Unknown')} to {user_data.get('last_seen', 'Unknown')}",
        f"- **Platforms:** {', '.join(platforms) if platforms else 'None recorded'}",
        "",
        "## Extracted Indicators",
        "",
    ]
    indicator_labels = {
        "emails": "Emails",
        "pgp": "PGP fingerprints",
        "btc": "Bitcoin",
        "xmr": "Monero",
        "jabber_icq": "Jabber / ICQ",
        "ips": "IP addresses",
        "onion": ".onion domains",
    }
    for key, label in indicator_labels.items():
        values = extracted.get(key, [])
        lines.append(f"- **{label}:** {', '.join(values) if values else 'None'}")

    lines.extend(["", "## Risk Breakdown", ""])
    for category, points in breakdown.items():
        lines.append(f"- **{category}:** +{points}")

    lines.extend(["", "## Linked Persona Matches", ""])
    if not linked_matches:
        lines.append("No candidate persona matches.")
    else:
        for match in linked_matches:
            other = (
                match["user_b"]
                if match["user_a"] == username
                else match["user_a"]
            )
            lines.append(
                f"- **{other}** — {match['confidence']}% confidence "
                f"({match.get('status', 'PENDING')})"
            )
            lines.extend(f"  - {reason}" for reason in match.get("reasons", []))
    return "\n".join(lines)
