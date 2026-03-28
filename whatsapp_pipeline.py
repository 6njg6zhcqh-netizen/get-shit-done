#!/usr/bin/env python3
"""
WhatsApp Chat Pipeline
Parses, classifies, categorises and analyses WhatsApp group chat exports.
Outputs: CSVs, markdown report, and PNG charts.
"""

import re
import os
import sys
import glob
import csv
from datetime import datetime
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
INPUT_DIR = "."
OUTPUT_DIR = "."
CHART_DIR = os.path.join(OUTPUT_DIR, "summary_charts")

# Two known WhatsApp export formats
# Format 1: DD/MM/YY, HH:MM - Sender: message
# Format 2: [DD/MM/YYYY, H:MM:SS am/pm] Sender: message
TS_PATTERN_1 = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?)\s-\s"
)
TS_PATTERN_2 = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{1,2}:\d{2}:\d{2}\s?[APap][Mm])\]\s"
)

SYSTEM_MSG_PATTERNS = [
    r"Messages and calls are end-to-end encrypted",
    r"created group",
    r"added\s",
    r"removed\s",
    r"joined using this group",
    r"left$",
    r"changed the subject",
    r"changed the group",
    r"changed this group",
    r"You were added",
    r"security code changed",
    r"turned on disappearing messages",
    r"turned off disappearing messages",
    r"pinned a message",
]
SYSTEM_MSG_RE = re.compile("|".join(SYSTEM_MSG_PATTERNS), re.IGNORECASE)

MEDIA_PATTERNS = [
    r"<Media omitted>",
    r"<attached:\s*.+?>",
    r"image omitted",
    r"video omitted",
    r"audio omitted",
    r"document omitted",
    r"sticker omitted",
    r"GIF omitted",
    r"Contact card omitted",
]
MEDIA_RE = re.compile("|".join(MEDIA_PATTERNS), re.IGNORECASE)

CALL_PATTERNS = [
    r"voice call",
    r"video call",
    r"Missed voice call",
    r"Missed video call",
]
CALL_RE = re.compile("|".join(CALL_PATTERNS), re.IGNORECASE)

DELETED_RE = re.compile(
    r"This message was deleted|You deleted this message|message was deleted",
    re.IGNORECASE,
)
LOCATION_RE = re.compile(r"location:\s*https://|Location shared", re.IGNORECASE)
EDITED_TAG_RE = re.compile(r"\s*<This message was edited>\s*$")

# ─────────────────────────────────────────────────────────────
# STAGE 1 — PARSE
# ─────────────────────────────────────────────────────────────

def _parse_timestamp(date_str, time_str):
    """Try multiple datetime formats and return a datetime object."""
    combined = f"{date_str}, {time_str}"
    # Normalise whitespace around am/pm
    combined = re.sub(r"\s+([APap][Mm])", r" \1", combined)
    fmts = [
        "%d/%m/%Y, %I:%M:%S %p",
        "%d/%m/%Y, %I:%M:%S%p",
        "%d/%m/%Y, %H:%M:%S",
        "%d/%m/%Y, %H:%M",
        "%d/%m/%y, %H:%M",
        "%d/%m/%y, %I:%M %p",
        "%d/%m/%y, %I:%M%p",
        "%m/%d/%Y, %I:%M:%S %p",
        "%m/%d/%y, %H:%M",
    ]
    for fmt in fmts:
        try:
            return datetime.strptime(combined, fmt)
        except ValueError:
            continue
    return None


def _is_system_message(text):
    return bool(SYSTEM_MSG_RE.search(text))


def _is_media(text):
    stripped = text.strip().strip("\u200e\u200f\u202a\u202c")
    return bool(MEDIA_RE.search(stripped))


def _is_call(text):
    stripped = text.strip().strip("\u200e\u200f\u202a\u202c")
    return bool(CALL_RE.search(stripped))


def _is_deleted(text):
    stripped = text.strip().strip("\u200e\u200f\u202a\u202c")
    return bool(DELETED_RE.search(stripped))


def _clean_message(text):
    """Strip editing tags and invisible chars from message text."""
    text = EDITED_TAG_RE.sub("", text)
    text = text.strip().strip("\u200e\u200f\u202a\u202c").strip()
    return text


def parse_chat_file(filepath):
    """Parse a single WhatsApp .txt export file into message dicts."""
    messages = []
    current = None
    media_counts = Counter()
    source = os.path.basename(filepath)

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            # Try both timestamp formats
            m1 = TS_PATTERN_1.match(line)
            m2 = TS_PATTERN_2.match(line)

            if m1:
                date_str, time_str = m1.group(1), m1.group(2)
                rest = line[m1.end():]
            elif m2:
                date_str, time_str = m2.group(1), m2.group(2)
                rest = line[m2.end():]
            else:
                # Continuation line
                if current is not None:
                    current["message_text"] += "\n" + line
                continue

            ts = _parse_timestamp(date_str, time_str)

            # Flush previous message
            if current is not None:
                current["message_text"] = _clean_message(current["message_text"])
                messages.append(current)

            # Split sender : message
            colon_idx = rest.find(": ")
            if colon_idx == -1:
                # System message (no sender)
                current = None
                # Check if we need to track media from system-level
                if _is_system_message(rest):
                    continue
                # Still a system-ish line, skip
                continue

            sender = rest[:colon_idx].strip()
            msg_text = rest[colon_idx + 2:]

            # Skip system messages that have a "sender"
            if _is_system_message(msg_text):
                current = None
                continue

            # Track media
            if _is_media(msg_text):
                media_counts[sender] += 1

            current = {
                "timestamp": ts,
                "sender": sender,
                "message_text": msg_text,
                "source_file": source,
            }

    # Flush last message
    if current is not None:
        current["message_text"] = _clean_message(current["message_text"])
        messages.append(current)

    return messages, media_counts


def _looks_like_whatsapp(filepath):
    """Quick check if a file looks like a WhatsApp export."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                return bool(TS_PATTERN_1.match(line) or TS_PATTERN_2.match(line))
    except Exception:
        return False
    return False


def stage_parse(input_dir):
    """Stage 1: Parse all .txt files in input_dir."""
    txt_files = sorted(glob.glob(os.path.join(input_dir, "*.txt")))
    txt_files = [f for f in txt_files if _looks_like_whatsapp(f)]
    if not txt_files:
        print("ERROR: No .txt files found in", input_dir)
        sys.exit(1)

    all_messages = []
    total_media = Counter()
    for fp in txt_files:
        msgs, mc = parse_chat_file(fp)
        all_messages.extend(msgs)
        total_media.update(mc)
        print(f"  Parsed {len(msgs)} messages from {os.path.basename(fp)}")

    df = pd.DataFrame(all_messages)
    if df.empty:
        print("ERROR: No messages parsed.")
        sys.exit(1)

    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    out_path = os.path.join(OUTPUT_DIR, "parsed_messages.csv")
    df.to_csv(out_path, index=False)
    print(f"  → {out_path} ({len(df)} rows)")
    print(f"  Media counts by sender: {dict(total_media)}")
    return df


# ─────────────────────────────────────────────────────────────
# STAGE 2 — CLASSIFY
# ─────────────────────────────────────────────────────────────

QUESTION_STARTERS = re.compile(
    r"^\s*(who|what|where|when|why|how|which|is\s+there|are\s+there|do\s+we|does|did|can\s+I|can\s+we|has\s+anyone|"
    r"has\s+anybody|anyone\s+know|anybody\s+know|any\s+idea|not\s+sure)\b",
    re.IGNORECASE,
)
QUESTION_PHRASES = re.compile(
    r"(what\s+do\s+I|how\s+do\s+I|is\s+there\s+a|does\s+anyone|can\s+someone\s+tell|"
    r"what\'s\s+the\s+(best|process|procedure)|where\s+do\s+I\s+find|do\s+you\s+know|"
    r"any\s+thoughts|any\s+suggestions|what\s+should)",
    re.IGNORECASE,
)

REQUEST_PATTERNS = re.compile(
    r"(can\s+you|could\s+you|please\b|need\s+you\s+to|order\s+(me|a|some)|send\s+me|"
    r"book\s+(a|the|me)|arrange|let\s+me\s+know|give\s+me|pick\s+up|drop\s+off|"
    r"can\s+someone|could\s+someone|need\s+someone\s+to)",
    re.IGNORECASE,
)

ACK_PATTERNS = re.compile(
    r"^(ok|okay|cheers|thanks|thank\s+you|will\s+do|done|sorted|nice\s+one|"
    r"no\s+worries|no\s+problem|np|ta|sound|sounds\s+good|got\s+it|noted|"
    r"perfect|great|lovely|legend|cool|sweet|fab|brilliant|class|"
    r"👍|🤝|💪|🙏|✅|👌)\s*[.!]*\s*$",
    re.IGNORECASE,
)


def classify_message(row):
    text = str(row["message_text"]).strip()

    # Media-only
    if _is_media(text) or text == "" or _is_call(text) or _is_deleted(text) or LOCATION_RE.search(text):
        return "MEDIA_ONLY"

    # Acknowledgement (check before question — "ok" with ? would be weird but short)
    if ACK_PATTERNS.match(text) and len(text) < 60:
        return "ACKNOWLEDGEMENT"

    # Question
    if "?" in text:
        return "QUESTION"
    if QUESTION_STARTERS.match(text):
        return "QUESTION"
    if QUESTION_PHRASES.search(text):
        return "QUESTION"

    # Request
    if REQUEST_PATTERNS.search(text):
        return "REQUEST"

    return "STATEMENT"


def stage_classify(df):
    """Stage 2: Classify each message."""
    df = df.copy()
    df["classification"] = df.apply(classify_message, axis=1)

    out_path = os.path.join(OUTPUT_DIR, "classified_messages.csv")
    df.to_csv(out_path, index=False)

    counts = df["classification"].value_counts()
    print(f"  Classification counts:\n{counts.to_string()}")
    print(f"  → {out_path}")
    return df


# ─────────────────────────────────────────────────────────────
# STAGE 3 — CATEGORISE
# ─────────────────────────────────────────────────────────────

CATEGORY_KEYWORDS = {
    "TECHNICAL": [
        "fix", "fault", "leak", "pressure", "boiler", "radiator", "pipe",
        "install", "wire", "thermostat", "pump", "flue", "cylinder", "diverter",
        "pcb", "ignition", "burner", "condensate", "expansion vessel",
        "motorised valve", "zone valve", "programmer", "overheat", "lockout",
        "bleed", "airlock", "limescale", "heat exchanger", "gas safe",
        "building reg", "trvs", "trv", "megaflow", "unvented", "vented",
        "combi", "system boiler", "back boiler", "worcester", "vaillant",
        "baxi", "ideal", "glow-worm", "fernox", "magna", "powerflush",
        "microfilter", "sludge",
    ],
    "PARTS": [
        "order", "part", "valve", "fitting", "stock", "supplier", "specs",
        "compression", "elbow", "coupling", "tee", "reducer", "olive",
        "toolstation", "screwfix", "city plumbing", "plumbase", "plumbcenter",
        "wolseley", "gate valve", "isolator", "flexible", "flexi",
    ],
    "SCHEDULING": [
        "diary", "available", "job", "tomorrow", "monday", "tuesday",
        "wednesday", "thursday", "friday", "saturday", "sunday", "slot",
        "schedule", "morning", "afternoon", "when can", "free", "next week",
        "rota", "day off", "annual leave",
    ],
    "PRICING": [
        "charge", "quote", "price", "margin", "cost", "invoice", "payment",
        "estimate", "rate", "hourly", "day rate", "markup",
    ],
    "CUSTOMER": [
        "customer", "tenant", "landlord", "complaint", "happy", "angry",
        "called back", "chasing", "feedback", "review",
    ],
    "PROCESS": [
        "procedure", "how do we", "where do I find", "what's the process",
        "sop", "step by step", "policy", "method statement", "checklist",
        "shared drive", "portal", "warranty claim",
    ],
    "ADMIN": [
        "timesheet", "paperwork", "van", "uniform", "hr", "holiday",
        "expenses", "mileage", "training", "certification", "renewal",
    ],
    "APPROVAL": [
        "approve", "sign off", "go ahead", "ok to", "permission",
        "authorise", "authorize",
    ],
}

CATEGORY_PRIORITY = [
    "PROCESS", "TECHNICAL", "PARTS", "SCHEDULING", "PRICING",
    "CUSTOMER", "ADMIN", "APPROVAL",
]

AUTOMATABLE_CATEGORIES = {"PROCESS", "PARTS", "ADMIN", "PRICING"}

FAQ_PATTERNS = re.compile(
    r"(where\s+(is|do\s+I\s+find)|what\'s\s+the\s+(process|procedure)|how\s+do\s+(I|we)\s+(log|submit|claim|order|book)|"
    r"what\s+size|what\s+spec|who\s+do\s+I\s+(call|contact)|is\s+there\s+a\s+(form|template|guide))",
    re.IGNORECASE,
)

SUGGESTED_SOLUTIONS = {
    "PROCESS": "Create an SOP document/flowchart and share via company knowledge base",
    "PARTS": "Set up a standard parts ordering system with pre-approved suppliers and stock list",
    "ADMIN": "Automate via digital forms (timesheets, expenses, holiday requests)",
    "PRICING": "Build a pricing calculator/lookup tool with standard rates",
    "TECHNICAL": "Create a technical troubleshooting guide / decision tree",
    "SCHEDULING": "Implement a shared digital diary / scheduling tool",
    "CUSTOMER": "Create customer communication templates and escalation procedures",
    "APPROVAL": "Set up a digital approval workflow with clear thresholds",
    "OTHER": "Review and assign to appropriate team/process",
}


def categorise_message(row):
    text = str(row["message_text"]).lower()
    category = "OTHER"

    for cat in CATEGORY_PRIORITY:
        keywords = CATEGORY_KEYWORDS[cat]
        for kw in keywords:
            if kw in text:
                category = cat
                break
        if category != "OTHER":
            break

    is_automatable = "YES" if (category in AUTOMATABLE_CATEGORIES or FAQ_PATTERNS.search(text)) else "NO"
    suggested = SUGGESTED_SOLUTIONS.get(category, SUGGESTED_SOLUTIONS["OTHER"])

    return pd.Series({
        "category": category,
        "is_automatable": is_automatable,
        "suggested_solution": suggested,
    })


def stage_categorise(df):
    """Stage 3: Categorise questions and requests."""
    qr = df[df["classification"].isin(["QUESTION", "REQUEST"])].copy()

    if qr.empty:
        print("  No questions or requests to categorise.")
        return qr

    cats = qr.apply(categorise_message, axis=1)
    qr = pd.concat([qr, cats], axis=1)

    out_path = os.path.join(OUTPUT_DIR, "categorised_questions.csv")
    qr.to_csv(out_path, index=False)

    counts = qr["category"].value_counts()
    print(f"  Category counts:\n{counts.to_string()}")
    print(f"  Automatable: {(qr['is_automatable'] == 'YES').sum()}/{len(qr)}")
    print(f"  → {out_path}")
    return qr


# ─────────────────────────────────────────────────────────────
# STAGE 4 — ANALYSIS & REPORT
# ─────────────────────────────────────────────────────────────

def _group_similar_questions(questions, threshold=0.6):
    """Group similar question texts using SequenceMatcher. Returns list of (representative, count, examples)."""
    groups = []
    used = set()

    texts = list(questions)
    for i, t1 in enumerate(texts):
        if i in used:
            continue
        cluster = [t1]
        used.add(i)
        for j in range(i + 1, len(texts)):
            if j in used:
                continue
            ratio = SequenceMatcher(None, t1.lower(), texts[j].lower()).ratio()
            if ratio > threshold:
                cluster.append(texts[j])
                used.add(j)
        groups.append((t1, len(cluster), cluster[:5]))

    groups.sort(key=lambda x: x[1], reverse=True)
    return groups


def stage_analyse(df_all, df_cat):
    """Stage 4: Generate markdown analysis report."""
    lines = []
    lines.append("# WhatsApp Chat Analysis Report")
    lines.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    # Summary
    lines.append("## Summary Statistics\n")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Total messages | {len(df_all)} |")
    lines.append(f"| Unique senders | {df_all['sender'].nunique()} |")

    if df_all["timestamp"].notna().any():
        ts = pd.to_datetime(df_all["timestamp"])
        lines.append(f"| Date range | {ts.min().strftime('%d/%m/%Y')} – {ts.max().strftime('%d/%m/%Y')} |")
        lines.append(f"| Span (days) | {(ts.max() - ts.min()).days} |")

    class_counts = df_all["classification"].value_counts()
    for cls, cnt in class_counts.items():
        lines.append(f"| {cls} | {cnt} ({cnt*100//len(df_all)}%) |")

    lines.append(f"\n### Messages per Sender\n")
    sender_counts = df_all["sender"].value_counts().head(15)
    lines.append("| Sender | Messages |")
    lines.append("|--------|----------|")
    for sender, cnt in sender_counts.items():
        lines.append(f"| {sender} | {cnt} |")

    # Category breakdown
    if not df_cat.empty:
        lines.append("\n## Category Breakdown (Questions & Requests)\n")
        cat_counts = df_cat["category"].value_counts()
        lines.append("| Category | Count | % |")
        lines.append("|----------|-------|---|")
        for cat, cnt in cat_counts.items():
            lines.append(f"| {cat} | {cnt} | {cnt*100//len(df_cat)}% |")

    # Top recurring questions
    questions_df = df_all[df_all["classification"] == "QUESTION"]
    if not questions_df.empty:
        lines.append("\n## Top Recurring Questions\n")
        groups = _group_similar_questions(questions_df["message_text"].tolist())
        for rank, (rep, count, examples) in enumerate(groups[:20], 1):
            rep_short = rep[:120] + "..." if len(rep) > 120 else rep
            lines.append(f"**{rank}. ({count}x)** {rep_short}")
            if count > 1 and len(examples) > 1:
                for ex in examples[1:3]:
                    ex_short = ex[:100] + "..." if len(ex) > 100 else ex
                    lines.append(f"   - _{ex_short}_")
            lines.append("")

    # Automatable questions
    if not df_cat.empty:
        auto_df = df_cat[df_cat["is_automatable"] == "YES"]
        lines.append(f"\n## Automatable Questions & Requests\n")
        lines.append(f"**{len(auto_df)} of {len(df_cat)}** questions/requests flagged as automatable.\n")
        if not auto_df.empty:
            auto_by_cat = auto_df["category"].value_counts()
            lines.append("| Category | Automatable Count | Suggested Solution |")
            lines.append("|----------|-------------------|-------------------|")
            for cat, cnt in auto_by_cat.items():
                sol = SUGGESTED_SOLUTIONS.get(cat, "")
                lines.append(f"| {cat} | {cnt} | {sol} |")

    # Time patterns
    if df_all["timestamp"].notna().any():
        ts = pd.to_datetime(df_all["timestamp"])
        lines.append("\n## Time Patterns\n")
        hour_counts = ts.dt.hour.value_counts().sort_index()
        peak_hour = hour_counts.idxmax()
        lines.append(f"- **Peak hour:** {peak_hour}:00 ({hour_counts[peak_hour]} messages)")
        day_counts = ts.dt.day_name().value_counts()
        peak_day = day_counts.idxmax()
        lines.append(f"- **Busiest day:** {peak_day} ({day_counts[peak_day]} messages)")
        lines.append(f"- **Quietest day:** {day_counts.idxmin()} ({day_counts.min()} messages)")

    # Training gaps
    if not df_cat.empty:
        tech_q = df_cat[df_cat["category"] == "TECHNICAL"]
        if not tech_q.empty:
            lines.append("\n## Training Gaps\n")
            lines.append("Senders asking the most technical questions:\n")
            tech_senders = tech_q["sender"].value_counts().head(10)
            lines.append("| Sender | Technical Qs |")
            lines.append("|--------|-------------|")
            for s, c in tech_senders.items():
                lines.append(f"| {s} | {c} |")

        # Repeat askers
        repeat = df_cat["sender"].value_counts()
        repeat = repeat[repeat > 3]
        if not repeat.empty:
            lines.append("\n### Frequent Question Askers\n")
            lines.append("| Sender | Total Qs/Requests |")
            lines.append("|--------|------------------|")
            for s, c in repeat.head(10).items():
                lines.append(f"| {s} | {c} |")

    # Recommendations
    lines.append("\n## Actionable Recommendations\n")
    recs = []
    if not df_cat.empty:
        top_cat = df_cat["category"].value_counts()
        if "PROCESS" in top_cat.index and top_cat.get("PROCESS", 0) > 2:
            recs.append("1. **Create SOPs**: High volume of process questions — document common procedures in a shared knowledge base.")
        if "TECHNICAL" in top_cat.index and top_cat.get("TECHNICAL", 0) > 2:
            recs.append(f"2. **Technical Training**: {top_cat.get('TECHNICAL', 0)} technical questions suggest a need for structured training sessions on common faults and fixes.")
        if "PARTS" in top_cat.index and top_cat.get("PARTS", 0) > 2:
            recs.append("3. **Parts Ordering System**: Streamline parts ordering with a standard request form and approved supplier list.")
        if "SCHEDULING" in top_cat.index and top_cat.get("SCHEDULING", 0) > 2:
            recs.append("4. **Shared Scheduling Tool**: Reduce scheduling questions with a shared digital diary visible to all engineers.")
        if "PRICING" in top_cat.index and top_cat.get("PRICING", 0) > 2:
            recs.append("5. **Pricing Guide**: Create a quick-reference pricing guide for common jobs to reduce pricing queries.")
        auto_count = (df_cat["is_automatable"] == "YES").sum()
        if auto_count > 0:
            recs.append(f"6. **Automation Opportunity**: {auto_count} questions/requests could be handled by automated systems (chatbot, forms, lookup tools).")

    if not recs:
        recs.append("1. Review the categorised questions CSV for patterns specific to your team.")
    lines.extend(recs)

    report = "\n".join(lines)
    out_path = os.path.join(OUTPUT_DIR, "analysis_report.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  → {out_path}")
    return report


# ─────────────────────────────────────────────────────────────
# STAGE 5 — CHARTS
# ─────────────────────────────────────────────────────────────

def stage_charts(df_all, df_cat):
    """Stage 5: Generate PNG charts."""
    os.makedirs(CHART_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")
    palette = sns.color_palette("husl", 10)

    # 1. Classification breakdown
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df_all["classification"].value_counts()
    counts.plot(kind="bar", ax=ax, color=palette[:len(counts)])
    ax.set_title("Message Classification Breakdown")
    ax.set_ylabel("Count")
    ax.set_xlabel("")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "classification_breakdown.png"), dpi=150)
    plt.close(fig)
    print("  → classification_breakdown.png")

    # 2. Category breakdown (questions & requests)
    if not df_cat.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        cat_counts = df_cat["category"].value_counts()
        cat_counts.plot(kind="bar", ax=ax, color=palette[:len(cat_counts)])
        ax.set_title("Question & Request Categories")
        ax.set_ylabel("Count")
        ax.set_xlabel("")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        fig.savefig(os.path.join(CHART_DIR, "category_breakdown.png"), dpi=150)
        plt.close(fig)
        print("  → category_breakdown.png")

    # 3. Questions by hour
    ts = pd.to_datetime(df_all["timestamp"], errors="coerce")
    if ts.notna().any():
        fig, ax = plt.subplots(figsize=(10, 5))
        hour_data = ts.dt.hour
        hour_data.value_counts().sort_index().plot(kind="bar", ax=ax, color="#4C72B0")
        ax.set_title("Messages by Hour of Day")
        ax.set_ylabel("Count")
        ax.set_xlabel("Hour")
        plt.tight_layout()
        fig.savefig(os.path.join(CHART_DIR, "questions_by_hour.png"), dpi=150)
        plt.close(fig)
        print("  → questions_by_hour.png")

        # 4. Questions by day of week
        fig, ax = plt.subplots(figsize=(8, 5))
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        day_counts = ts.dt.day_name().value_counts()
        day_counts = day_counts.reindex(day_order, fill_value=0)
        day_counts.plot(kind="bar", ax=ax, color="#55A868")
        ax.set_title("Messages by Day of Week")
        ax.set_ylabel("Count")
        ax.set_xlabel("")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        fig.savefig(os.path.join(CHART_DIR, "questions_by_day.png"), dpi=150)
        plt.close(fig)
        print("  → questions_by_day.png")

    # 5. Top senders
    fig, ax = plt.subplots(figsize=(8, 5))
    top_senders = df_all["sender"].value_counts().head(10)
    top_senders.plot(kind="barh", ax=ax, color="#C44E52")
    ax.set_title("Top 10 Senders")
    ax.set_xlabel("Messages")
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "top_senders.png"), dpi=150)
    plt.close(fig)
    print("  → top_senders.png")

    # 6. Automatable pie
    if not df_cat.empty:
        fig, ax = plt.subplots(figsize=(6, 6))
        auto_counts = df_cat["is_automatable"].value_counts()
        labels = [f"Automatable ({auto_counts.get('YES', 0)})",
                  f"Not automatable ({auto_counts.get('NO', 0)})"]
        sizes = [auto_counts.get("YES", 0), auto_counts.get("NO", 0)]
        colors = ["#55A868", "#C44E52"]
        ax.pie(sizes, labels=labels, colors=colors, autopct="%1.0f%%", startangle=90)
        ax.set_title("Automatable Questions & Requests")
        plt.tight_layout()
        fig.savefig(os.path.join(CHART_DIR, "automatable_pie.png"), dpi=150)
        plt.close(fig)
        print("  → automatable_pie.png")

    print(f"  All charts saved to {CHART_DIR}/")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("WhatsApp Chat Pipeline")
    print("=" * 60)

    print("\n[Stage 1] PARSE")
    df = stage_parse(INPUT_DIR)

    # Show first 20 parsed rows for sanity check
    print("\n--- First 20 parsed messages ---")
    preview = df.head(20)[["timestamp", "sender", "message_text"]].copy()
    preview["message_text"] = preview["message_text"].str[:80]
    print(preview.to_string(index=False))
    print("---\n")

    print("[Stage 2] CLASSIFY")
    df = stage_classify(df)

    print("\n[Stage 3] CATEGORISE")
    df_cat = stage_categorise(df)

    print("\n[Stage 4] ANALYSIS & REPORT")
    stage_analyse(df, df_cat)

    print("\n[Stage 5] CHARTS")
    stage_charts(df, df_cat)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"Outputs: parsed_messages.csv, classified_messages.csv,")
    print(f"         categorised_questions.csv, analysis_report.md,")
    print(f"         {CHART_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
