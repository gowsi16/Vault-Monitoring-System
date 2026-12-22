"""Run-local display numbers for verified profiles. Unknown tracks stay unnumbered."""
from functools import lru_cache
from threading import RLock


class SessionLabels:
    def __init__(self, db):
        self.db = db
        self.lock = RLock()
        self.run = None
        self.numbers = {}

    def begin(self, run):
        with self.lock:
            self.run = run
            self.numbers = {}

    @lru_cache(maxsize=32)
    def historical(self, run):
        return self.db.get_setting(f"person_numbers_{run}", {})

    def label(self, run, pid, fallback="Unknown"):
        if not run or not pid:
            return fallback
        key = str(pid)
        with self.lock:
            if run == self.run:
                if key not in self.numbers:
                    numbers = {**self.numbers, key: len(self.numbers)+1}
                    self.db.set_setting(f"person_numbers_{run}", numbers)
                    self.numbers = numbers
                number = self.numbers[key]
            else:
                number = self.historical(run).get(key)
        return f"Person {number}" if number else fallback
