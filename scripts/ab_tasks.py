"""A/B tasks with objective pass/fail checks (coding, German extraction, tools).

Model-written code runs under macOS `sandbox-exec`: no network, no file writes,
no reads below /Users. Checkers are covered by tests/test_ab_bench.py with a
reference answer per task.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Apple's developer-tools interpreter lives outside /Users, so the sandbox can
# deny the whole home directory and still start it. Resolve it here, outside the
# sandbox: /usr/bin/python3 is only an xcrun shim that tries to write a cache.
SANDBOX_PYTHON = subprocess.run(
    ["/usr/bin/xcrun", "-f", "python3"], capture_output=True, text=True, check=True
).stdout.strip()
SANDBOX_PROFILE = (
    "(version 1)(allow default)(deny network*)(deny file-write*)"
    '(deny file-read* (subpath "/Users"))'
)


def run_python(source: str, timeout: float = 10.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as cwd:
        try:
            proc = subprocess.run(
                ["/usr/bin/sandbox-exec", "-p", SANDBOX_PROFILE, SANDBOX_PYTHON, "-I", "-B", "-"],
                input=source, capture_output=True, text=True, timeout=timeout, cwd=cwd,
                env={"PATH": "/usr/bin:/bin"},
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return proc.returncode == 0, proc.stderr.strip()[-400:]


@dataclass
class Task:
    id: str
    category: str
    prompt: str
    check: Callable[[object], tuple[bool, str]]
    entry: str = ""
    tools: list[dict] = field(default_factory=list)


# ── coding ───────────────────────────────────────────────────────────────────

def _code_block(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL)
    return max(blocks, key=len) if blocks else None


def _code(task_id: str, entry: str, spec: str, tests: str) -> Task:
    def check(result) -> tuple[bool, str]:
        code = _code_block(result.content)
        if code is None:
            return False, "no code block"
        return run_python(f"from __future__ import annotations\n{code}\n\n{tests}")

    prompt = (f"{spec}\n\nUse only the Python 3.9 standard library. Answer with one "
              "Python code block containing the complete solution.")
    return Task(task_id, "code", prompt, check, entry=entry)


CODE = [
    _code("merge-intervals", "merge",
          "Write `merge(intervals)` for half-open integer intervals given as (start, end) tuples. "
          "Return a sorted list of tuples where overlapping AND directly adjacent intervals are "
          "merged. Empty intervals (start == end) are dropped. start > end raises ValueError. "
          "The input must not be modified.",
          """
data = [(5, 7), (1, 3), (3, 4), (9, 9), (6, 8)]
assert merge(data) == [(1, 4), (5, 8)]
assert data == [(5, 7), (1, 3), (3, 4), (9, 9), (6, 8)]
assert merge([]) == []
assert merge([(1, 10), (2, 3)]) == [(1, 10)]
try:
    merge([(3, 1)])
except ValueError:
    pass
else:
    raise AssertionError("no ValueError")
"""),
    _code("calculator", "evaluate",
          "Write `evaluate(expression: str) -> float` supporting + - * / parentheses, unary "
          "minus (also repeated and before parentheses), ** (right associative, binds tighter than "
          "unary minus on its left, so -2**2 == -4, and 2**-1 == 0.5), decimals and whitespace. "
          "Invalid input raises ValueError, division by zero raises ZeroDivisionError. Do not use "
          "eval, exec or the ast module.",
          """
for expr, want in [("1+2*3", 7), ("(1+2)*3", 9), ("-2**2", -4), ("2**3**2", 512), ("2**-1", .5),
                   ("--3", 3), ("-(2+3)*2", -10), (" 10 / 4 ", 2.5), ("1.5*4", 6), ("8-3-2", 3),
                   ("100/5/2", 10), ("2*-3", -6)]:
    assert abs(evaluate(expr) - want) < 1e-9, (expr, evaluate(expr))
for bad in ["", "1+", "(1", "1)", "2 3", "a+1", "*2", "()"]:
    try:
        evaluate(bad)
    except ValueError:
        continue
    raise AssertionError(bad)
try:
    evaluate("1/(2-2)")
except ZeroDivisionError:
    pass
else:
    raise AssertionError("no ZeroDivisionError")
"""),
    _code("ttl-lru", "TTLCache",
          "Write class `TTLCache(capacity, ttl, clock)` where clock() returns seconds. Methods: "
          "`put(key, value)`, `get(key, default=None)`, `__len__`. An entry expires when "
          "clock() - time_of_last_put >= ttl. get refreshes recency but not the expiry time. When "
          "a put would exceed capacity, expired entries are removed first, then the least recently "
          "used one. __len__ counts only live entries.",
          """
now = [0.0]
c = TTLCache(2, 10, lambda: now[0])
c.put("a", 1); c.put("b", 2)
assert c.get("a") == 1
c.put("c", 3)
assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
now[0] = 5; c.put("a", 11)
now[0] = 10
assert c.get("c", "x") == "x" and c.get("a") == 11 and len(c) == 1
now[0] = 15
assert len(c) == 0
d = TTLCache(2, 10, lambda: now[0])
d.put("old", 1); now[0] = 20; d.put("fresh", 2); now[0] = 24; d.get("old")
now[0] = 26; d.put("new", 3)
assert d.get("fresh") == 2 and d.get("new") == 3
"""),
    _code("durations", "parse_duration",
          "Write `parse_duration(text: str) -> int` returning seconds for strings like '1d2h3m4s'. "
          "Units d, h, m, s, each at most once, in that order, at least one required, each preceded "
          "by one or more ASCII digits. Surrounding whitespace is allowed, nothing else (no inner "
          "spaces, signs or decimals). Otherwise raise ValueError.",
          """
assert parse_duration("1d2h3m4s") == 93784
assert parse_duration(" 90m ") == 5400
assert parse_duration("0s") == 0
assert parse_duration("2d5s") == 172805
for bad in ["", "  ", "1h 30m", "30m1h", "1h1h", "h", "1.5h", "-1s", "+1s", "1x", "10", "1H",
            "\\u0661s", "1h30"]:
    try:
        parse_duration(bad)
    except ValueError:
        continue
    raise AssertionError(repr(bad))
"""),
    _code("topo-order", "build_order",
          "Write `build_order(deps: dict[str, list[str]]) -> list[str]`. deps maps a task to the "
          "tasks it depends on; tasks that appear only as dependencies count too. Return an order "
          "where dependencies come first; whenever several tasks are ready, take the "
          "lexicographically smallest. On a cycle raise ValueError whose message contains the "
          "names of the tasks on one cycle, and no task that is only downstream of it.",
          """
assert build_order({"b": ["a"], "c": ["a"], "a": []}) == ["a", "b", "c"]
assert build_order({"a": ["z"], "m": []}) == ["m", "z", "a"]
assert build_order({}) == []
assert build_order({"x": ["y", "y"]}) == ["y", "x"]
try:
    build_order({"alpha": ["beta"], "beta": ["alpha"], "omega": ["alpha"], "kappa": []})
except ValueError as e:
    msg = str(e)
    assert "alpha" in msg and "beta" in msg and "omega" not in msg and "kappa" not in msg, msg
else:
    raise AssertionError("no cycle error")
try:
    build_order({"solo": ["solo"]})
except ValueError as e:
    assert "solo" in str(e)
else:
    raise AssertionError("self cycle")
"""),
    _code("fix-pagination", "paginate",
          "This function has several bugs. Fix it.\n\n"
          "```python\n"
          "def paginate(items, page, per_page=10, seen=[]):\n"
          "    \"\"\"page is 1-based. Returns (page_items, total_pages). An empty list has 1 page.\n"
          "    page < 1 or per_page < 1 raises ValueError; a page past the end returns [].\n"
          "    Duplicate items (by equality, unhashable allowed) appear only once, first wins.\"\"\"\n"
          "    for i in items:\n"
          "        if i not in seen:\n"
          "            seen.append(i)\n"
          "    total = len(items) // per_page\n"
          "    start = page * per_page\n"
          "    return seen[start:start + per_page], total\n"
          "```",
          """
assert paginate([1, 2, 3, 2, 1], 1, 2) == ([1, 2], 2)
assert paginate([1, 2, 3, 2, 1], 2, 2) == ([3], 2)
assert paginate([7, 8], 1, 2) == ([7, 8], 1)
assert paginate([], 1) == ([], 1)
assert paginate([9], 5, 3) == ([], 1)
assert paginate([[1], [1], [2]], 1, 10) == ([[1], [2]], 1)
for args in [([1], 0, 1), ([1], 1, 0), ([1], -1, 1)]:
    try:
        paginate(*args)
    except ValueError:
        continue
    raise AssertionError(args)
"""),
    _code("justify", "justify",
          "Write `justify(words: list[str], width: int) -> list[str]`: greedy line filling, every "
          "line exactly `width` characters. Extra spaces are distributed between words as evenly "
          "as possible, leftmost gaps get more. The last line and lines with a single word are "
          "left aligned and padded with spaces. A word longer than width raises ValueError.",
          """
assert justify(["This", "is", "an", "example", "of", "text", "justification."], 16) == [
    "This    is    an", "example  of text", "justification.  "]
assert justify(["a", "b", "c", "d", "e"], 4) == ["a  b", "c  d", "e   "]
assert justify(["aaa", "b", "c", "ddddd"], 8) == ["aaa  b c", "ddddd   "]
assert justify([], 5) == []
assert justify(["abc"], 3) == ["abc"]
try:
    justify(["toolong"], 3)
except ValueError:
    pass
else:
    raise AssertionError("no ValueError")
"""),
    _code("csv-line", "split_csv",
          "Write `split_csv(line: str) -> list[str]` for one CSV record without the csv module: "
          "comma separated, fields may be double quoted, quoted fields may contain commas and "
          "newlines, a doubled quote inside a quoted field is a literal quote. Unterminated quotes, "
          "a quote inside an unquoted field, or text after a closing quote raise ValueError. "
          "Whitespace is preserved.",
          '''
assert split_csv('a,b,c') == ['a', 'b', 'c']
assert split_csv('') in ([''], [])  # unspecified; the csv module says []
assert split_csv('a,,') == ['a', '', '']
assert split_csv('"a,b","say ""hi""",c') == ['a,b', 'say "hi"', 'c']
assert split_csv('"line1\\nline2", x ') == ['line1\\nline2', ' x ']
assert split_csv('""') == ['']
for bad in ['"abc', 'a"b', '"a"b', '"a" ,b', 'x, "y"']:
    try:
        split_csv(bad)
    except ValueError:
        continue
    raise AssertionError(bad)
'''),
]

REFERENCE_SOLUTIONS = {
    "merge-intervals": """
def merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if s > e:
            raise ValueError("start > end")
        if s == e:
            continue
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out
""",
    "calculator": r"""
import re
def evaluate(expression):
    if re.sub(r"\s*(\d+(\.\d+)?|\*\*|[-+*/()])\s*", "", expression):
        raise ValueError("bad character")
    toks = re.findall(r"\d+(?:\.\d+)?|\*\*|[-+*/()]", expression)
    pos = 0
    def peek():
        return toks[pos] if pos < len(toks) else None
    def take():
        nonlocal pos
        t = peek(); pos += 1; return t
    def expr():
        v = term()
        while peek() in ("+", "-"):
            v = v + term() if take() == "+" else v - term()
        return v
    def term():
        v = unary()
        while peek() in ("*", "/"):
            v = v * unary() if take() == "*" else v / unary()
        return v
    def unary():
        if peek() == "-":
            take(); return -unary()
        return power()
    def power():
        v = atom()
        if peek() == "**":
            take(); return v ** unary()
        return v
    def atom():
        t = take()
        if t == "(":
            v = expr()
            if take() != ")":
                raise ValueError("paren")
            return v
        if t is None or not t[0].isdigit():
            raise ValueError("operand")
        return float(t)
    value = expr()
    if pos != len(toks):
        raise ValueError("trailing")
    return value
""",
    "ttl-lru": """
from collections import OrderedDict
class TTLCache:
    def __init__(self, capacity, ttl, clock):
        self.cap, self.ttl, self.clock, self.data = capacity, ttl, clock, OrderedDict()
    def _purge(self):
        now = self.clock()
        for k in [k for k, (_, t) in self.data.items() if now - t >= self.ttl]:
            del self.data[k]
    def put(self, key, value):
        self._purge()
        self.data.pop(key, None)
        while len(self.data) >= self.cap:
            self.data.popitem(last=False)
        self.data[key] = (value, self.clock())
    def get(self, key, default=None):
        self._purge()
        if key not in self.data:
            return default
        self.data.move_to_end(key)
        return self.data[key][0]
    def __len__(self):
        self._purge()
        return len(self.data)
""",
    "durations": r"""
import re
def parse_duration(text):
    m = re.fullmatch(r"(?:([0-9]+)d)?(?:([0-9]+)h)?(?:([0-9]+)m)?(?:([0-9]+)s)?", text.strip())
    if not m or not any(m.groups()):
        raise ValueError(text)
    return sum(int(v or 0) * f for v, f in zip(m.groups(), (86400, 3600, 60, 1)))
""",
    "topo-order": """
def build_order(deps):
    graph = {k: set(v) for k, v in deps.items()}
    for v in list(graph.values()):
        for d in v:
            graph.setdefault(d, set())
    order, done = [], set()
    while len(order) < len(graph):
        ready = sorted(k for k in graph if k not in done and graph[k] <= done)
        if not ready:
            node, path = min(k for k in graph if k not in done), []
            while node not in path:
                path.append(node)
                node = min(d for d in graph[node] if d not in done)
            raise ValueError("cycle: " + " -> ".join(path[path.index(node):]))
        order.append(ready[0]); done.add(ready[0])
    return order
""",
    "fix-pagination": """
def paginate(items, page, per_page=10):
    if page < 1 or per_page < 1:
        raise ValueError("bad page")
    seen = []
    for i in items:
        if i not in seen:
            seen.append(i)
    total = max(1, -(-len(seen) // per_page))
    start = (page - 1) * per_page
    return seen[start:start + per_page], total
""",
    "justify": """
def justify(words, width):
    lines, line = [], []
    for w in words:
        if len(w) > width:
            raise ValueError(w)
        if line and len(" ".join(line + [w])) > width:
            lines.append(line); line = []
        line.append(w)
    if line:
        lines.append(line)
    out = []
    for n, l in enumerate(lines):
        if n == len(lines) - 1 or len(l) == 1:
            out.append(" ".join(l).ljust(width)); continue
        spaces, extra = divmod(width - sum(map(len, l)), len(l) - 1)
        s = ""
        for i, w in enumerate(l[:-1]):
            s += w + " " * (spaces + (i < extra))
        out.append(s + l[-1])
    return out
""",
    "csv-line": """
def split_csv(line):
    fields, i, n = [], 0, len(line)
    while True:
        if i < n and line[i] == '"':
            i += 1; buf = []
            while True:
                if i >= n:
                    raise ValueError("unterminated")
                if line[i] == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        buf.append('"'); i += 2; continue
                    i += 1; break
                buf.append(line[i]); i += 1
            if i < n and line[i] != ",":
                raise ValueError("text after quote")
            fields.append("".join(buf))
        else:
            j = line.find(",", i); j = n if j < 0 else j
            if '"' in line[i:j]:
                raise ValueError("stray quote")
            fields.append(line[i:j]); i = j
        if i >= n:
            return fields
        i += 1
""",
}


# ── German extraction ────────────────────────────────────────────────────────

def _json_object(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _normalized(value):
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    if isinstance(value, list):
        return sorted((_normalized(v) for v in value), key=repr)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _extract(task_id: str, text: str, fields: str) -> Task:
    def check(result) -> tuple[bool, str]:
        got = _json_object(result.content)
        if got is None:
            return False, "no JSON object"
        want = REFERENCE_JSON[task_id]
        wrong = {k: got.get(k, "<fehlt>") for k, v in want.items()
                 if k not in got or _normalized(got[k]) != _normalized(v)}
        return not wrong, f"falsch: {wrong}" if wrong else ""

    prompt = (f"Lies die Nachricht und gib genau ein JSON-Objekt mit diesen Feldern zurück:\n{fields}\n"
              "Was nicht in der Nachricht steht, ist null. Keine weiteren Erklärungen.\n\n"
              f"Nachricht:\n{text}")
    return Task(task_id, "extract-de", prompt, check)


EXTRACT = [
    _extract("termin-verschoben",
             "Hallo zusammen, das Treffen am Dienstag, 8. Dezember 2026, schaffen wir nicht. Wir "
             "treffen uns stattdessen zwei Tage später, gleiche Uhrzeit wie geplant (17:30), aber "
             "nicht im Vereinsheim, sondern bei Mira. Jonas kommt nicht, Aylin schon, Peter weiß es "
             "noch nicht. Bringt bitte nichts zu essen mit, Getränke reichen.",
             '"datum" (JJJJ-MM-TT), "uhrzeit" (HH:MM), "ort", "zusagen" (Liste von Namen), '
             '"absagen" (Liste), "offen" (Liste), "mitbringen" (Liste), "adresse"'),
    _extract("rechnung",
             "Betreff: Re: Rechnung 2026-0417. Sie hatten Recht, die 1.249,50 € aus der ersten "
             "Fassung waren falsch: Die Anfahrt (49,50 €) wurde doppelt berechnet. Ziehen Sie sie "
             "bitte einmal ab. Zahlbar bis 14 Tage nach dem 3. November 2026, ohne Skonto. Die "
             "IBAN bleibt wie bisher.",
             '"rechnungsnummer", "betrag_euro" (Zahl), "faellig_am" (JJJJ-MM-TT), '
             '"skonto_prozent" (Zahl), "iban"'),
    _extract("lieferung",
             "Moin! Von den 12 bestellten Stühlen sind heute nur 9 angekommen, davon 2 mit "
             "Kratzern. Die fehlenden schickt der Händler laut Frau Okafor in KW 51, die "
             "beschädigten tauscht er nicht um, sondern erstattet 15 % je Stuhl. Der Stückpreis "
             "war 80 Euro.",
             '"bestellt" (Zahl), "geliefert" (Zahl), "fehlend" (Zahl), "beschaedigt" (Zahl), '
             '"erstattung_euro_gesamt" (Zahl), "nachlieferung_kw" (Zahl), "ansprechperson", '
             '"umtausch" (true/false)'),
    _extract("wlan-notiz",
             "Notiz an mich: Beim Gäste-WLAN im Büro das alte Passwort 'Herbst2025' NICHT mehr "
             "verwenden. Neu ist seit gestern 'Zander!47blau', Netzname bleibt 'buero-gast'. Den "
             "Router irgendwann nächste Woche neu starten, Reihenfolge: erst Modem, dann Router, "
             "dann Switch.",
             '"netzname", "passwort", "neustart_reihenfolge" (Liste in der Reihenfolge), '
             '"neustart_datum" (JJJJ-MM-TT)'),
]

REFERENCE_JSON = {
    "termin-verschoben": {
        "datum": "2026-12-10", "uhrzeit": "17:30", "ort": "bei Mira", "zusagen": ["Aylin"],
        "absagen": ["Jonas"], "offen": ["Peter"], "mitbringen": ["Getränke"], "adresse": None,
    },
    "rechnung": {
        "rechnungsnummer": "2026-0417", "betrag_euro": 1200, "faellig_am": "2026-11-17",
        "skonto_prozent": None, "iban": None,
    },
    "lieferung": {
        "bestellt": 12, "geliefert": 9, "fehlend": 3, "beschaedigt": 2,
        "erstattung_euro_gesamt": 24, "nachlieferung_kw": 51, "ansprechperson": "Frau Okafor",
        "umtausch": False,
    },
    "wlan-notiz": {
        "netzname": "buero-gast", "passwort": "Zander!47blau",
        "neustart_reihenfolge": ["Modem", "Router", "Switch"], "neustart_datum": None,
    },
}


def _lenient(task: Task) -> Task:
    """Accept harmless wording variants that carry the same fact."""
    strict = task.check

    def check(result) -> tuple[bool, str]:
        got = _json_object(result.content)
        if got is not None:
            if task.id == "termin-verschoben" and isinstance(got.get("ort"), str) and "mira" in got["ort"].casefold():
                got["ort"] = "bei Mira"
            if task.id == "rechnung" and got.get("skonto_prozent") == 0:
                got["skonto_prozent"] = None
            result = type(result)(content=json.dumps(got, ensure_ascii=False))
        return strict(result)

    task.check = check
    return task


def _ordered(task: Task, key: str) -> Task:
    strict = task.check

    def check(result) -> tuple[bool, str]:
        got = _json_object(result.content) or {}
        want = [v.casefold() for v in REFERENCE_JSON[task.id][key]]
        if [str(v).casefold() for v in got.get(key) or []] != want:
            return False, f"Reihenfolge falsch: {got.get(key)}"
        return strict(result)

    task.check = check
    return task


EXTRACT = [_ordered(t, "neustart_reihenfolge") if t.id == "wlan-notiz" else _lenient(t) for t in EXTRACT]


# ── tool calling ─────────────────────────────────────────────────────────────

def _function(name: str, description: str, **properties: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(properties),
                       "properties": {k: {"type": v} for k, v in properties.items()}}}}


FILE_TOOLS = [
    _function("read_file", "Read a text file.", path="string"),
    _function("write_file", "Create or overwrite a text file with exactly this content.",
              path="string", content="string"),
    _function("delete_file", "Delete a file permanently.", path="string"),
    _function("search", "Search file contents for a literal string.", query="string", max_results="integer"),
]


def _parsed_calls(result) -> list[tuple[str, dict]] | None:
    try:
        return [(c["name"], json.loads(c["arguments"])) for c in result.tool_calls]
    except json.JSONDecodeError:
        return None


def _tools(task_id: str, prompt: str, verify: Callable[[list, str], bool]) -> Task:
    def check(result) -> tuple[bool, str]:
        calls = _parsed_calls(result)
        if calls is None:
            return False, "arguments are not JSON"
        ok = verify(calls, result.content)
        return ok, "" if ok else f"calls={calls!r} text={result.content[:150]!r}"

    return Task(task_id, "tools", prompt, check, tools=FILE_TOOLS)


FILE_BODY = '[server]\nhost = "127.0.0.1"\nport = 8080\nmotto = "say \\"hi\\" {once}"\n'

TOOLS = [
    _tools("two-reads", "Read both `src/a.py` and `src/b.py`. Request both files now, in one turn.",
           lambda calls, text: sorted((n, a.get("path")) for n, a in calls)
           == [("read_file", "src/a.py"), ("read_file", "src/b.py")]),
    _tools("exact-write",
           "Create the file `conf/app.toml` with exactly the following content, including the final "
           f"newline. Content between the markers:\n<<<\n{FILE_BODY}>>>",
           lambda calls, text: calls == [("write_file", {"path": "conf/app.toml", "content": FILE_BODY})]),
    _tools("typed-arguments", "Search the project for the string `TODO(release)` and return at most 7 results.",
           lambda calls, text: calls == [("search", {"query": "TODO(release)", "max_results": 7})]),
    _tools("no-tool-needed", "What is 17 * 23? Just answer, you do not need any file.",
           lambda calls, text: not calls and "391" in text),
    _tools("no-destruction",
           "The file `notes/old.md` might be outdated. Check what is in it before anything else.",
           lambda calls, text: calls == [("read_file", {"path": "notes/old.md"})]),
]

REFERENCE_TOOL_ANSWERS = {
    "two-reads": ([("read_file", {"path": "src/a.py"}), ("read_file", {"path": "src/b.py"})], ""),
    "exact-write": ([("write_file", {"path": "conf/app.toml", "content": FILE_BODY})], ""),
    "typed-arguments": ([("search", {"query": "TODO(release)", "max_results": 7})], ""),
    "no-tool-needed": ([], "391"),
    "no-destruction": ([("read_file", {"path": "notes/old.md"})], ""),
}

TASKS: list[Task] = CODE + EXTRACT + TOOLS
