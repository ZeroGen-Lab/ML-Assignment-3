"""Environment core for assignment 3: hide a task's facts in the essays, then serve
search / read / answer actions under a budget.

Used by the online server and the offline environment. Python 3.8+, standard library only.

    corpus = Corpus(Path("corpus"))
    ep = Episode(corpus, task, seed, budget)       # task: question, answer, answer_kind, needles, distractors
    ep.reset_view()                                # what the agent sees at the start
    ep.step({"action": "search", "query": "..."})
"""
import math
import random
import re
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(“])")   # sentence starts after . ! ?
PASSAGE_CHARS = 600            # passages for search are runs of whole sentences up to about this long
SNIPPET_CHARS = 160            # search shows only a window around the best match, never a whole passage
TOP_K = 5
MIN_HOST_CHARS = 3000          # facts go only into essays at least this long
K1, B = 1.2, 0.75

DEFAULT_BUDGET = {"max_steps": 12, "max_read_chars": 12000, "read_chars_per_call": 2000,
                  "max_query_chars": 200, "max_answer_chars": 100,
                  "min_steps_for_unknown": 4}   # UNKNOWN counts only after this many searches/reads


def tokens(text):
    return TOKEN_RE.findall(text.lower())


def passages(text):
    """[(start, end)] spans of whole sentences, each about PASSAGE_CHARS long."""
    starts = [0] + [m.end() for m in BOUNDARY_RE.finditer(text)]
    spans, cur = [], 0
    for s in starts[1:] + [len(text)]:
        if s - cur >= PASSAGE_CHARS:
            spans.append((cur, s))
            cur = s
    if cur < len(text):
        spans.append((cur, len(text)))
    return spans


class FileIndex:
    """Passages of one file with term frequencies, plus the file's document frequencies."""

    def __init__(self, text):
        self.text = text
        self.spans = passages(text)
        self.tf = [Counter(tokens(text[a:b])) for a, b in self.spans]
        self.lens = [sum(c.values()) for c in self.tf]
        self.df = Counter()
        for c in self.tf:
            self.df.update(c.keys())


class Corpus:
    def __init__(self, folder):
        self.files = {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.txt"))}
        self.index = {name: FileIndex(text) for name, text in self.files.items()}
        self.df = Counter()
        for fi in self.index.values():
            self.df.update(fi.df)
        self.n_passages = sum(len(fi.spans) for fi in self.index.values())
        self.total_len = sum(sum(fi.lens) for fi in self.index.values())
        self.hosts = [n for n, t in self.files.items() if len(t) >= MIN_HOST_CHARS]


def insert_facts(corpus, facts, seed):
    """{file: new_text} with each fact placed at a random sentence start of a different essay.

    Returns (changed_files, placements) where placements lists (fact_index, file, offset).
    """
    rng = random.Random(seed)
    hosts = rng.sample(corpus.hosts, len(facts))
    changed, placements = {}, []
    for i, (fact, host) in enumerate(zip(facts, hosts)):
        text = corpus.files[host]
        starts = [m.end() for m in BOUNDARY_RE.finditer(text)]
        pos = rng.choice(starts)
        changed[host] = text[:pos] + fact + " " + text[pos:]
        placements.append((i, host, pos))
    return changed, placements


def normalize(text, kind):
    """Canonical form of an answer for comparison; None if it cannot be one of this kind."""
    s = str(text).strip().strip("\"'`").strip()
    s = s.rstrip(".").strip()
    if kind == "int":
        s = s.replace(",", "").replace("_", "").replace(" ", "")
        return str(int(s)) if re.fullmatch(r"[+-]?\d+", s) else None
    if kind == "date":
        return s if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s) else None
    return s.casefold() if s and "\n" not in s else None


class Episode:
    """One question over one hidden haystack. Not thread-safe: callers hold a lock."""

    def __init__(self, corpus, task, seed, budget=None):
        self.corpus, self.task = corpus, task
        self.budget = dict(DEFAULT_BUDGET, **(budget or {}))
        facts = task["needles"] + task["distractors"]
        changed, self.placements = insert_facts(corpus, facts, seed)
        self.files = dict(corpus.files)
        self.files.update(changed)
        self.index = dict(corpus.index)
        self.df_delta = Counter()          # document frequencies = corpus.df + this (saves a copy)
        n_pass, total_len = corpus.n_passages, corpus.total_len
        for name, text in changed.items():
            old, new = corpus.index[name], FileIndex(text)
            self.df_delta.subtract(old.df)
            self.df_delta.update(new.df)
            n_pass += len(new.spans) - len(old.spans)
            total_len += sum(new.lens) - sum(old.lens)
            self.index[name] = new
        self.n_passages, self.avgdl = n_pass, total_len / n_pass
        self.steps = self.read_chars = 0
        self.done = False
        self.answer = self.correct = None
        self.log = []

    # ---- views ----------------------------------------------------------
    def state(self):
        b = self.budget
        return {"steps_left": b["max_steps"] - self.steps,
                "read_chars_left": b["max_read_chars"] - self.read_chars, "done": self.done}

    def reset_view(self):
        return {"question": self.task["question"],
                "files": [{"name": n} for n in sorted(self.files)],   # no lengths: they would reveal where facts were inserted
                "budget": dict(self.budget), "state": self.state()}

    # ---- actions --------------------------------------------------------
    def step(self, action):
        if self.done:
            raise ValueError("episode already finished")
        kind = action.get("action")
        if kind == "answer":
            return self._answer(action.get("text", ""))
        if self.steps >= self.budget["max_steps"]:
            raise ValueError("no steps left: send an answer")
        if kind == "search":
            obs = self._search(action.get("query", ""))
        elif kind == "read":
            obs = self._read(action.get("file"), action.get("offset", 0), action.get("length", 1000))
        else:
            raise ValueError("action must be search, read or answer")
        self.steps += 1
        self.log.append({"action": kind, "args": {k: v for k, v in action.items() if k != "action"},
                         "n_results": len(obs.get("results", [])) if kind == "search" else None})
        return {"observation": obs, "reward": 0, "state": self.state()}

    def _search(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if len(query) > self.budget["max_query_chars"]:
            raise ValueError(f"query longer than {self.budget['max_query_chars']} characters")
        df = {t: self.corpus.df[t] + self.df_delta[t] for t in dict.fromkeys(tokens(query))}
        idf = {t: math.log(1 + (self.n_passages - n + 0.5) / (n + 0.5)) for t, n in df.items() if n > 0}
        scored = []
        for name, fi in self.index.items():
            for i, tf in enumerate(fi.tf):
                s = 0.0
                for t, w in idf.items():
                    f = tf.get(t)
                    if f:
                        s += w * f * (K1 + 1) / (f + K1 * (1 - B + B * fi.lens[i] / self.avgdl))
                if s > 0:
                    scored.append((s, name, i))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        results = []
        for s, name, i in scored[:TOP_K]:
            a, b = self.index[name].spans[i]
            start = self._snippet_start(self.files[name], a, b, idf)
            results.append({"file": name, "offset": start, "score": round(s, 3),
                            "snippet": self.files[name][start:start + SNIPPET_CHARS]})
        return {"results": results}

    @staticmethod
    def _snippet_start(text, a, b, idf):
        """Start of a SNIPPET_CHARS window inside [a, b) holding the most query weight."""
        low = text[a:b].lower()
        hits = []
        for t, w in idf.items():
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", low):
                hits.append((a + m.start(), w))
        if not hits:
            return a
        best, best_w = a, -1.0
        for pos, _ in hits:
            start = max(a, min(pos - SNIPPET_CHARS // 4, b - SNIPPET_CHARS))
            w = sum(x for p, x in hits if start <= p < start + SNIPPET_CHARS)
            if w > best_w:
                best, best_w = start, w
        return max(best, 0)

    def _read(self, name, offset, length):
        if name not in self.files:
            raise ValueError("unknown file")
        if not isinstance(offset, int) or not isinstance(length, int) or offset < 0 or length <= 0:
            raise ValueError("offset and length must be integers, offset >= 0, length > 0")
        length = min(length, self.budget["read_chars_per_call"],
                     self.budget["max_read_chars"] - self.read_chars)
        if length <= 0:
            raise ValueError("no read budget left")
        text = self.files[name][offset:offset + length]
        self.read_chars += len(text)
        return {"file": name, "offset": offset, "text": text}   # no file length (see reset_view)

    def _answer(self, text):
        if not isinstance(text, str) or len(text) > self.budget["max_answer_chars"]:
            raise ValueError(f"answer must be a string of at most {self.budget['max_answer_chars']} characters")
        kind = self.task["answer_kind"]
        got = normalize(text, kind)
        self.done, self.answer = True, text
        if self.task["answer"] == "UNKNOWN":      # the documents do not determine the answer
            self.correct = (normalize(text, "word") == "unknown"
                            and self.steps >= self.budget.get("min_steps_for_unknown", 0))
        else:
            self.correct = got is not None and got == normalize(self.task["answer"], kind)
        self.log.append({"action": "answer", "args": {"text": text}, "correct": self.correct})
        return {"observation": {}, "reward": 1 if self.correct else 0, "correct": self.correct,
                "state": self.state()}
