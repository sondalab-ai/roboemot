"""Questions, running steps and key input for a terminal, in the style of sondalab-ui's Term spec.

Needs only the Python standard library, because it runs before anything is installed.
Progress and questions go to stderr, results to stdout.
"""

from __future__ import annotations

import getpass
import os
import sys
import threading
import time
from contextlib import contextmanager

from sondalab_palette import BOX, GLYPHS, LAYOUT, SPINNER, term

TermError = term.TermError


def clock(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s" if seconds < 10 else f"{seconds:.0f}s"
    return f"{int(seconds // 60)}m {int(seconds % 60):02}s"


class Step:
    """What a running step shows. The caller sets `label` and `detail` to the finished wording."""

    def __init__(self, running: str):
        self.running, self.hint = running, ""
        self.glyph, self.label, self.detail = "done", running.rstrip("…"), ""
        self.started = time.monotonic()

    @property
    def seconds(self) -> str:
        return clock(time.monotonic() - self.started)

    def done(self, label: str, detail: str = "", glyph: str = "done"):
        self.label, self.detail, self.glyph = label, detail, glyph


class UI:
    def __init__(self, color: bool | None = None, ascii: bool = False, debug: bool = False):
        self.debug = debug
        for stream in (sys.stdout, sys.stderr):
            if stream.isatty() and hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="replace")
        # A console that cannot take escape sequences gets plain text.
        tty_out, tty_err = sys.stdout.isatty(), sys.stderr.isatty()
        plain = (tty_err and not term.enable_vt(sys.stderr)) or (tty_out and not term.enable_vt(sys.stdout))
        self.ascii = plain or term.ascii_mode(encoding=sys.stderr.encoding, override=True if ascii else None)
        self.ascii_out = self.ascii or term.ascii_mode(encoding=sys.stdout.encoding)
        self.mode = "none" if plain else term.color_mode(isatty=tty_err, flag=color)
        self.mode_out = "none" if plain else term.color_mode(isatty=tty_out, flag=color)
        if os.name == "nt":
            # Some tools start programs with ctrl-c switched off. Switch it on, for the service too.
            import ctypes
            ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
        self.motion = not plain and not debug and term.motion_enabled()
        self.can_ask = sys.stdin.isatty() and tty_err
        self.menus = (self.can_ask and not plain and not term.accessible() and os.environ.get("TERM") != "dumb")

    # --- output -------------------------------------------------------------

    def paint(self, text: str, role: str) -> str:
        return term.paint(text, role, self.mode)

    def err(self, text: str = "", end: str = "\n"):
        sys.stderr.write(text + end)
        sys.stderr.flush()

    def out(self, text: str = ""):
        sys.stdout.write(text + "\n")
        sys.stdout.flush()

    def header(self, name: str, version: str, description: str, compact: bool = False):
        text = term.header(name, version, description, compact=compact, ascii=self.ascii_out, mode=self.mode_out)
        if text:
            self.out(text if not compact else text.rstrip("\n") + "\n")

    def line(self, glyph: str, label: str, detail: str = ""):
        self.err(term.step_line(glyph, label, detail, self.ascii, mode=self.mode))

    def note(self, text: str):
        """Prose under a step or question."""
        col = LAYOUT["indent"] + 2
        for line in term.wrap(text, indent=col).split("\n"):
            self.err(" " * col + self.paint(line[col:], "dim"))

    def problem(self, error: TermError):
        self.err(error.block(ascii=self.ascii, mode=self.mode))

    # --- results, on stdout -------------------------------------------------

    def heading(self, text: str):
        self.out(term.heading(text, mode=self.mode_out))

    def fact(self, key: str, value: str):
        self.out(term.kv_line(key, value))

    def result(self, glyph: str, label: str, detail: str = ""):
        self.out(term.step_line(glyph, label, detail, self.ascii_out, mode=self.mode_out))

    # --- running steps ------------------------------------------------------

    @contextmanager
    def step(self, running: str):
        """Show `running` while the block works, then one lasting line. On an error the line is cleared."""
        step, stop = Step(running), threading.Event()

        def animate():
            if stop.wait(SPINNER["delayMs"] / 1000):
                return
            if not self.motion:
                self.line("active", running, step.hint)
                return
            tick = 0
            while not stop.is_set():
                # Very short steps need no clock; long ones show that time is passing.
                passed = time.monotonic() - step.started
                detail = " ".join(filter(None, (step.hint, clock(int(passed)) if passed >= 3 else "")))
                room = max(self._columns() - LAYOUT["indent"] - 2 - LAYOUT["labelWidth"] - 1, 0)
                frame = term.spinner_frame(tick, self.ascii)
                self.err("\r\033[K" + term.step_line(frame, running, detail[:room], self.ascii, mode=self.mode), end="")
                tick += 1
                stop.wait(SPINNER["intervalMs"] / 1000)

        thread = threading.Thread(target=animate, daemon=True)
        thread.start()
        finished = False
        try:
            yield step
            finished = True
        finally:
            stop.set()
            thread.join()
            if self.motion:
                self.err("\r\033[K", end="")
            if finished:
                self.line(step.glyph, step.label, step.detail)

    # --- questions ----------------------------------------------------------

    def _question(self, question: str) -> str:
        uni, plain, role = GLYPHS["question"]
        return f"{self.paint(plain if self.ascii else uni, role)} {question} "

    def confirm(self, question: str, default: bool = False) -> bool:
        return term.confirm(question, default=default, mode=self.mode)

    def ask(self, question: str, default: str = "", check=lambda text: text, hidden: bool = False):
        """Ask for one line. `check` returns the value or raises ValueError with what is wrong."""
        prompt = self._question(question) + (self.paint(f"[{default}]", "dim") + " " if default else "")
        problem = ""
        for _ in range(3):
            try:
                if hidden:
                    answer = getpass.getpass(prompt)
                else:
                    self.err(prompt, end="")
                    answer = sys.stdin.readline()
                    if not answer:
                        raise EOFError
            except EOFError:
                self.err()
                raise term.NoValidAnswer(question, "input ended before an answer") from None
            try:
                return check(answer.strip() or default)
            except ValueError as exc:
                problem = str(exc)
                self.err("  " + self.paint(GLYPHS["warn"][0], "warn") + " " + problem)
        raise term.NoValidAnswer(question, problem)

    def choose(self, question: str, options: list[tuple[str, str]], default: int = 0) -> int:
        """Pick one of (label, detail). Arrow keys in a normal terminal, a typed number elsewhere."""
        if not self.menus:
            return term.choose(question, [f"{label}  {detail}".rstrip() for label, detail in options], mode=self.mode)
        at, count = default, len(options)
        seam = BOX["seam"][self.ascii]
        self.err(self._question(question))
        hints = term.key_hints([(term.arrows(ascii=self.ascii), "move"), ("enter", "choose"), ("ctrl-c", "quit")],
                               ascii=self.ascii, mode=self.mode)
        drawn = False
        try:
            with keys() as read:
                while True:
                    room = max(self._columns() - 1, 10)
                    rows = []
                    for i, (label, detail) in enumerate(options):
                        text = (label[: LAYOUT["labelWidth"] - 1].ljust(LAYOUT["labelWidth"]) + detail)[: room - 4]
                        rows.append(f"  {self.paint(seam, 'prompt')} {text}".rstrip() if i == at
                                    else "    " + self.paint(text.rstrip(), "dim"))
                    if drawn:
                        self.err(f"\033[{count}A", end="")
                    self.err("".join(f"\r\033[K{row}\n" for row in rows) + "\r\033[K    " + hints, end="")
                    drawn = True
                    key = read()
                    if key == "enter":
                        break
                    if key in ("up", "down"):
                        at = (at + (1 if key == "down" else -1)) % count
                    elif key.isdigit() and 1 <= int(key) <= count:
                        at = int(key) - 1
        finally:
            # Leave only the question, with the answer beside it.
            if drawn:
                self.err(f"\r\033[{count}A\033[J", end="")
        self.err("\033[A\r\033[K" + self._question(question) + self.paint(options[at][0], "accent"))
        return at

    def wait_for_enter(self):
        """Keep the window open. Does nothing without a terminal."""
        if not self.can_ask:
            return
        try:
            # Keys pressed earlier do not count.
            if os.name == "nt":
                import msvcrt
                while msvcrt.kbhit():
                    msvcrt.getwch()
            else:
                import termios
                termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
            self.err("    " + term.key_hints([("enter", "close")], ascii=self.ascii, mode=self.mode))
            sys.stdin.readline()
        except (OSError, KeyboardInterrupt):
            pass

    def _columns(self) -> int:
        try:
            return os.get_terminal_size(sys.stderr.fileno()).columns or LAYOUT["maxWidth"]
        except (OSError, ValueError):
            return LAYOUT["maxWidth"]


@contextmanager
def keys():
    """Yield a function that waits for one key: "up", "down", "enter" or the character."""
    if os.name == "nt":
        import msvcrt

        def read() -> str:
            char = msvcrt.getwch()
            if char == "\x03":
                raise KeyboardInterrupt
            if char in "\x00\xe0":
                return {"H": "up", "P": "down"}.get(msvcrt.getwch(), "")
            return {"\r": "enter", "\n": "enter", "k": "up", "j": "down"}.get(char, char)

        yield read
        return

    import termios
    import tty
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)

    def read() -> str:
        data = os.read(fd, 16)
        if not data:
            raise EOFError
        return {b"\x1b[A": "up", b"\x1bOA": "up", b"k": "up", b"\x1b[B": "down", b"\x1bOB": "down", b"j": "down",
                b"\r": "enter", b"\n": "enter"}.get(data, data.decode(errors="replace"))

    try:
        tty.setcbreak(fd)  # ctrl-c still interrupts
        yield read
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
