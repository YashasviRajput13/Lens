import ipaddress
import re


PATTERNS = {
    "emails": re.compile(
        r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w.-])",
        re.IGNORECASE,
    ),
    "pgp": re.compile(r"(?<![A-Fa-f0-9])(?:0x)?[A-Fa-f0-9]{16,40}(?![A-Fa-f0-9])"),
    "btc": re.compile(
        r"(?<![A-Za-z0-9])(?:bc1[a-z0-9]{25,87}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
    "xmr": re.compile(r"(?<![A-Za-z0-9])(?:4|8)[A-Za-z0-9]{94,105}(?![A-Za-z0-9])"),
    "jabber_icq": re.compile(
        r"(?<![\w.+-])(?:[\w.+-]{1,64}@[A-Z0-9.-]+\.[A-Z]{2,}|[0-9]{5,12})(?![\w.-])",
        re.IGNORECASE,
    ),
    "ips": re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])"),
    "onion": re.compile(
        r"(?<![A-Z0-9-])(?:[A-Z2-7]{16}|[A-Z2-7]{56})\.onion(?![A-Z0-9-])",
        re.IGNORECASE,
    ),
}


def _normalized_matches(pattern: re.Pattern[str], text: str) -> list[str]:
    return sorted({match.lower() for match in pattern.findall(text)})


def _valid_ips(text: str) -> list[str]:
    valid: set[str] = set()
    for candidate in PATTERNS["ips"].findall(text):
        try:
            valid.add(str(ipaddress.IPv4Address(candidate)))
        except ipaddress.AddressValueError:
            continue
    return sorted(valid)


def extract_clues(text: str) -> dict[str, list[str]]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return {
        "emails": _normalized_matches(PATTERNS["emails"], text),
        "pgp": _normalized_matches(PATTERNS["pgp"], text),
        "btc": _normalized_matches(PATTERNS["btc"], text),
        "xmr": _normalized_matches(PATTERNS["xmr"], text),
        "jabber_icq": _normalized_matches(PATTERNS["jabber_icq"], text),
        "ips": _valid_ips(text),
        "onion": _normalized_matches(PATTERNS["onion"], text),
    }
