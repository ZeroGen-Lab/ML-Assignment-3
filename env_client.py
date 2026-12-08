"""Client for the assignment 3 environment (online server or the offline LocalEnv).

Python 3.8+, standard library only. You may use it as is or write your own.

    from env_client import EnvClient
    env = EnvClient()                 # reads A3_BASE_URL and A3_TOKEN from .env or the environment
    ep = env.practice()               # one practice episode
    print(ep.question)
    hits = ep.search("some words")    # [{"file", "offset", "score", "snippet"}, ...]
    page = ep.read(hits[0]["file"], hits[0]["offset"], 800)   # {"text", ...}
    result = ep.answer("42")          # practice: {"reward", "correct", "expected", ...}; formal: no score

Every search or read uses one step; answer ends the episode. See README for the budget.
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "https://coideas.me/ml-assignment-3"


def load_dotenv(path=".env"):
    """Put KEY=VALUE lines of a .env file into os.environ (existing variables win)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class EnvError(Exception):
    """The server refused a request. .status is the HTTP status, .code a short error name."""

    def __init__(self, status, code, message):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class Episode:
    """One question. Attributes: episode_id, question, files, budget, state, done, result."""

    def __init__(self, backend, view):
        self._backend = backend
        self.episode_id = view["episode_id"]
        self.question = view["question"]
        self.files = view["files"]            # [{"name"}]
        self.budget = view["budget"]
        self.state = view["state"]            # {"steps_left", "read_chars_left", "done"}
        self.index = view.get("index")        # position inside a formal run
        self.done = False
        self.result = None

    @property
    def steps_used(self):
        """search + read steps used so far in this episode (they count towards the efficiency score)."""
        return self.budget["max_steps"] - self.state["steps_left"]

    def _step(self, **action):
        out = self._backend.step(self.episode_id, action)
        self.state = out["state"]
        return out

    def search(self, query):
        """Top results for the query: [{"file", "offset", "score", "snippet"}]."""
        return self._step(action="search", query=query)["observation"]["results"]

    def read(self, file, offset=0, length=1000):
        """Text of `file` from character `offset`, at most `length` characters."""
        return self._step(action="read", file=file, offset=int(offset), length=int(length))["observation"]

    def answer(self, text):
        """Submit the final answer. Practice returns reward/correct/expected; formal runs return no score."""
        out = self._step(action="answer", text=str(text))
        self.done, self.result = True, out
        return out


class EnvClient:
    def __init__(self, base_url=None, token=None, timeout=30):
        load_dotenv()
        self.base_url = (base_url or os.environ.get("A3_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.token = token or os.environ.get("A3_TOKEN")
        self.timeout = timeout

    def _call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", "Bearer " + self.token)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read().decode())
            except ValueError:
                err = {"error": "HTTP_ERROR", "message": str(e)}
            raise EnvError(e.code, err.get("error"), err.get("message")) from None

    # ---- account ----
    def register(self, student_id, nickname, name):
        """Register once; returns {"token", "public_id"}. Save the token in .env as A3_TOKEN."""
        out = self._call("POST", "/api/register", {"student_id": student_id, "nickname": nickname, "name": name})
        self.token = out["token"]
        return out

    def me(self):
        return self._call("GET", "/api/me")

    def leaderboard(self):
        return self._call("GET", "/api/leaderboard")

    # ---- episodes ----
    def step(self, episode_id, action):
        return self._call("POST", "/api/step", dict(action, episode_id=episode_id))

    def practice(self):
        """A new practice episode (random question; the right answer is shown after you answer)."""
        return Episode(self, self._call("POST", "/api/practice/reset", {}))

    def start_formal(self):
        """Start a formal run (uses one of your formal runs). Returns the run info with run_id."""
        return self._call("POST", "/api/formal/start", {})

    def resume(self, episode_id):
        """An episode you opened before (e.g. before your program crashed) and have not answered."""
        return Episode(self, self._call("POST", "/api/episode", {"episode_id": episode_id}))

    def next_formal(self, run_id):
        """Next episode of a formal run, or None when all have been handed out."""
        out = self._call("POST", "/api/formal/next", {"run_id": run_id})
        return Episode(self, out["episode"]) if out["episode"] else None
