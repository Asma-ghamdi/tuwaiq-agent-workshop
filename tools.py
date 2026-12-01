"""
tools.py - Session 1: the tool registry.

A tool is a normal Python function that the agent may ask us to run. The LLM cannot run
code; it can only write a request such as

    {"tool": "calculator", "args": {"expression": "50 * 3"}}

The registry (TOOLS) lists every tool with a description and its arguments, so we can
  1. tell the LLM which tools exist   -> describe_tools()
  2. check each request before running it -> validate_call()
  3. run it                           -> run_tool()

Tools here: search_docs (Session 3 as a tool), calculator and get_deadline. The shared
conversation loop lives in agent.py and calls the registry helpers defined here.
"""
import ast
import csv
import operator
import re
from datetime import date, datetime, timedelta
from pathlib import Path
import answer
import config
import rag


# ---------------------------------------------------------------- tool 1: document search
def search_docs(query):
    """Search the documents (the index from Session 3) and return the best chunks, labelled."""
    hits = rag.search(rag.get_store(), query)
    good = [hit for hit in hits if hit["score"] >= config.MIN_SCORE]
    if not good:
        good = hits[:3]  # nothing above the threshold: still show the closest emails, the prompt decides
    if not good:
        return "No matching documents."
    return answer.format_sources(good)

# ---------------------------------------------------------------- tool 2: calculator
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def calculator(expression):
    """Work out an arithmetic expression such as '12 * (3 + 4)'.
    We never use eval(): it would let the LLM run any Python code it likes."""

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError(f"'{ast.unparse(node)}' is not allowed; use numbers and + - * / ** ( )")

    result = evaluate(ast.parse(expression, mode="eval").body)
    return round(result, 6) if isinstance(result, float) else result


# ---------------------------------------------------------------- tool 3: deadline lookup
def load_deadlines():
    """Read data/deadlines.csv (config.DEADLINES_FILE): {name: row}, each row with 'date' and 'note'."""
    with open(config.DEADLINES_FILE, encoding="utf-8") as f:
        return {row["name"]: row for row in csv.DictReader(f)}


def find_deadline(name, deadlines):
    """The deadline called `name`, ignoring upper/lower case ("final exams begin" finds
    "Final exams begin"), or None if there is none."""
    for known in deadlines:
        if known.lower() == name.strip().lower():
            return known
    return None


def parse_date(text):
    """Read a date written as YYYY-MM-DD, e.g. 2026-11-26."""
    return datetime.strptime(text, "%Y-%m-%d").date()


def get_deadline(name):
    """Find a deadline by name and say how many days are left."""
    deadlines = load_deadlines()
    found = find_deadline(name, deadlines)
    if found is None:
        return f"No deadline called '{name}'."
    row = deadlines[found]
    try:
        day = parse_date(row["date"])
    except ValueError:
        return f"The date of '{found}' in deadlines.csv is not a valid YYYY-MM-DD date."
    days_left = (day - date.today()).days
    note = f" {row['note']}." if row.get("note") else ""
    return f"{row['name']}: {day:%A %d %B %Y} ({days_left} days from today).{note}"

# ---------------------------------------------------------------- tool 4: upcoming deadlines
WEEKDAYS = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
DATE_IN_TEXT = re.compile(rf"\b(?:{WEEKDAYS}) (\d{{1,2}}) ({'|'.join(MONTHS)})\b")


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def read_emails():
    """Every email in the corpus folder: a list of (file name, text)."""
    emails = []
    for path in sorted(Path(config.CORPUS_DIR).glob("*")):
        text = rag.read_file(path)
        if text:
            emails.append((path.name, text))
    return emails


def email_field(text, field):
    """The value of a header line like 'Course: ICS 202 - ...' (or '' if missing)."""
    match = re.search(rf"^{field}:\s*(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def upcoming_deadlines(days=7):
    """Every date mentioned in the emails from today up to `days` days ahead, sorted."""
    days = max(1, min(int(days), 60))
    today = date.today()
    last_day = today + timedelta(days=days)
    found = {}
    for source, text in read_emails():
        sent = email_field(text, "Date")[:10]  # e.g. 2026-11-24
        sent_date = parse_date(sent) if sent else today
        course = email_field(text, "Course").split(" - ")[0] or "?"
        for line in text.splitlines():
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                for day_text, month_text in DATE_IN_TEXT.findall(sentence):
                    month = MONTHS.index(month_text) + 1
                    year = sent_date.year + (1 if month < sent_date.month - 6 else 0)
                    when = date(year, month, int(day_text))
                    if today <= when <= last_day:
                        found[(when, source, sentence)] = (
                            f"{when:%a %d %b} ({plural((when - today).days, 'day')} from today) | {course} | "
                            f"{sentence.strip()} | email sent {sent} [{source}#0]")
    if not found:
        return f"No dates in the emails between today ({today:%a %d %b %Y}) and {last_day:%a %d %b %Y}."
    lines = [found[key] for key in sorted(found)]
    return (f"Today is {today:%A %d %B %Y}. Dates in the next {days} days:\n" + "\n".join(lines) +
            "\nIf two lines are about the same event, the email sent LATER is the correct one.")


# ---------------------------------------------------------------- tool 5: days until
def days_until(date_text):
    """How many days from today until a date written as YYYY-MM-DD."""
    try:
        when = parse_date(date_text.strip())
    except ValueError:
        return f"'{date_text}' is not a date like 2026-12-13. Use YYYY-MM-DD."
    days = (when - date.today()).days
    if days > 0:
        return f"{when:%A %d %B %Y} is {plural(days, 'day')} from today ({date.today():%A %d %B %Y})."
    if days == 0:
        return f"{when:%A %d %B %Y} is today."
    return f"{when:%A %d %B %Y} was {plural(-days, 'day')} ago."


# ---------------------------------------------------------------- the registry
TOOLS = {
    "search_docs": {
        "function": search_docs,
        "description": "Search the course emails. Returns the most relevant emails, each labelled with its source.",
        "args": {"query": str},
    },
    "upcoming_deadlines": {
        "function": upcoming_deadlines,
        "description": "List every quiz, exam, deadline and event in the emails from today up to `days` days ahead, "
                       "sorted by date. Use it for 'this week', 'upcoming', 'what is due' or 'what do I have'.",
        "args": {"days": int},
    },
    "days_until": {
        "function": days_until,
        "description": "Count the days from today until a date written as YYYY-MM-DD, e.g. '2026-12-13'.",
        "args": {"date_text": str},
    },
}


def describe_registry(registry):
    """Describe any registry with the standard tool metadata shape."""
    lines = []
    for name, tool in registry.items():
        args = ", ".join(f"{arg}: {kind.__name__}" for arg, kind in tool["args"].items())
        lines.append(f"- {name}({args}): {tool['description']}")
    return "\n".join(lines)


def describe_tools():
    """Describe the Q&A agent's tools for its system prompt."""
    return describe_registry(TOOLS)


def validate_call(call):
    """Check a tool call from the LLM before we run it.
    Returns None when it is fine, or an error message the LLM can read and fix."""
    name = call.get("tool")
    if name not in TOOLS:
        return f"unknown tool '{name}'. Available tools: {', '.join(TOOLS)}"
    args = call.get("args", {})
    if not isinstance(args, dict):
        return "args must be a JSON object, e.g. {\"query\": \"...\"}"
    expected = TOOLS[name]["args"]
    missing = [arg for arg in expected if arg not in args]
    extra = [arg for arg in args if arg not in expected]
    if missing or extra:
        return f"{name} takes exactly these args: {', '.join(expected)}"
    for arg, kind in expected.items():
        value = args[arg]
        if kind is int and isinstance(value, str) and value.strip().isdigit():
            continue  # "7" is fine for a number
        if not isinstance(value, kind) or isinstance(value, bool):
            return f"'{arg}' must be a {kind.__name__}"
    return None


def run_tool(call):
    """Run one (already validated) tool call. Errors inside the tool come back as text,
    so the agent can read them instead of crashing."""
    tool = TOOLS[call["tool"]]
    try:
        return str(tool["function"](**call["args"]))
    except Exception as e:
        return f"Error from {call['tool']}: {e}"
