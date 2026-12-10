"""Your agent. This is the file you write.

run.py calls solve(ep) once for every question:

    ep.question                      the question text
    ep.search(query)                 top 5 hits: [{"file", "offset", "score", "snippet"}]     1 step
    ep.read(file, offset, length)    {"text": ...}, at most 2000 characters                   1 step
    ep.answer(text)                  submit the answer; the episode ends                      no step
    ep.steps_used, ep.state          steps used so far; steps_left, read_chars_left

solve(ep) must call ep.answer(...) exactly once. You may add helper functions and other files.

Model: the agent may only use one of the two allowed models (README section 6). Write its name
here, in the code, not in .env, so that it can be checked.
"""

MODEL = "ecnu-plus"


def solve(ep):
    # TODO: replace this with your agent: decide what to search, what to read, when to answer.
    ep.answer("UNKNOWN")
