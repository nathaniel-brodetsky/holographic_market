"""Terminal UI (rich). Pure rendering + a non-blocking key reader."""
from __future__ import annotations

import math
import os
import select
import sys

from rich import box
from rich.console import Group
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.markup import escape
from rich.text import Text

from ..session import SIZE_MULT, Session, hms

KEYS_HELP = "[space] pause  [n] next event  [←/→] speed  [f] fees  [l] latency  [q] quit"


def _bar(dev: float, width: int = 12) -> Text:
    n = min(width, int(abs(dev) / 1.5))
    style = "red" if dev < 0 else "green"
    return Text("█" * n, style=style if abs(dev) >= 3 else "dim")


def _fmt_bp(x: float, digits: int = 1) -> str:
    return "  ·  " if x is None or math.isnan(x) else f"{x:+.{digits}f}"


def header(s: Session, state: dict) -> Panel:
    t = s.engine.t_last
    clock = hms(t) if t else "--:--:--.---"
    if s.mode == "shadow":
        spd = "⏸ DISPLAY PAUSED" if state["paused"] else "[bold green]● LIVE[/]"
    else:
        spd = "⏸ PAUSED" if state["paused"] else ("⏩ MAX" if state["speed"] == math.inf
                                                  else f"▶ {state['speed']:g}×")
    if state.get("slowmo"):
        spd += " (slow-mo)"
    warm = ""
    if s.engine.t0 and t and t < s.engine.t0 + s.engine.warmup_us:
        left = (s.engine.t0 + s.engine.warmup_us - t) / 1e6
        warm = f"   [black on yellow] WARM-UP {left / 60:.0f} min [/]"
    if getattr(s.engine, "stale", False):
        names = [s.engine.short[v] for i, v in enumerate(s.engine.venues) if s.engine.stale_v[i]]
        warm += f"   [white on red] STALE FEED {'/'.join(names)} · its pairs paused [/]"
    txt = Text.from_markup(
        f"[bold]HMA V3 CONSOLE[/]   [bold cyan]{s.mode.upper()}[/]  {escape(s.source)}   "
        f"[bold white]{clock} UTC[/]   [bold]{spd}[/]{warm}\n"
        f"fees [bold]{s.fee_names[s.fee_i].upper()}[/]   latency [bold]{int(s.latencies[s.lat_i])} ms[/]   "
        f"θ {s.theta:g} bp   clip {s.clip:g} BTC   "
        f"[black on white] SHADOW · SIMULATED FILLS · NO ORDERS SENT [/]")
    return Panel(txt, box=box.HEAVY, padding=(0, 1))


def venues(s: Session, state: dict) -> Panel:
    e = s.engine
    tb = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False, show_edge=False)
    for c, j in (("VENUE", "left"), ("BID", "right"), ("ASK", "right"), ("SIZE (BTC)", "right"),
                 ("SPREAD", "right"), ("vs OTHERS", "right"), ("", "left"), ("AGE", "right"), ("MSG/s", "right")):
        tb.add_column(c, justify=j, no_wrap=True)
    if all(e.have):
        dev = e.consensus_dev()
        for i, v in enumerate(e.venues):
            mid = (e.bid[i] + e.ask[i]) / 2
            mult = SIZE_MULT.get(v, 1.0)
            spread = (e.ask[i] - e.bid[i]) / mid * 1e4
            age = state["age_ms"][i]
            rate = state["rate"][i]
            dstyle = "bold red" if dev[i] <= -3 else "bold green" if dev[i] >= 3 else ""
            tb.add_row(e.short[v], f"{e.bid[i]:,.1f}", f"{e.ask[i]:,.1f}",
                       f"{e.bq[i] * mult:.2f} / {e.aq[i] * mult:.2f}", f"{spread:.2f} bp",
                       Text(f"{dev[i]:+.1f} bp", style=dstyle), _bar(dev[i]),
                       "-" if age is None else f"{age:.0f} ms", f"{rate:,.0f}")
    else:
        tb.add_row("waiting for all venues…", *[""] * 8)
    return Panel(tb, title="[bold]VENUES[/] · top of book", border_style="blue")


def matrix(s: Session) -> Panel:
    e = s.engine
    tb = Table(box=box.SIMPLE, expand=True, pad_edge=False)
    tb.add_column("buy ↓  sell →", no_wrap=True)
    for v in e.venues:
        tb.add_column(e.short[v], justify="right")
    if all(e.have):
        edges = e.edges()
        prof = next(p for p in s.profiles if p.name == s.primary)
        for a, va in enumerate(e.venues):
            row = [e.short[va]]
            for b, vb in enumerate(e.venues):
                if a == b:
                    row.append(Text("·", style="dim"))
                    continue
                x = edges[(a, b)]
                dev = x - e.mu[(a, b)] if not math.isnan(e.mu[(a, b)]) else 0.0
                fees_in = prof.fees[va] + prof.fees[vb]
                style = ("bold black on yellow" if dev >= s.theta else
                         "bold green" if x > fees_in else "green" if x > 0 else "dim")
                mark = " ◆" if dev >= s.theta else ""
                row.append(Text(f"{x:+.1f}{mark}", style=style))
            tb.add_row(*row)
    note = Text("edge = ln(bid sell / ask buy), bps · ◆ above θ vs its norm · green: clears entry fees",
                style="dim")
    return Panel(Group(tb, note), title="[bold]EDGE MATRIX[/]", border_style="blue")


def latency_panel(s: Session) -> Panel:
    tb = Table(box=box.SIMPLE, expand=True, pad_edge=False)
    tb.add_column("latency", no_wrap=True)
    tb.add_column("last outcome")
    tb.add_column("NET bp Σ", justify="right")
    tb.add_column("$", justify="right")
    inc = s.incident
    fee = s.fee_names[s.fee_i]
    title = "[bold]SAME EVENT · DIFFERENT LATENCY[/]"
    if inc:
        title += f" · #{inc['id']} {inc['pair']} @ {hms(inc['t'])}"
        for L in s.latencies:
            name = f"{fee}@{int(L)}ms"
            r = inc["by_profile"].get(name)
            if not r:
                tb.add_row(f"{int(L)} ms", Text("no signal / busy", style="dim"), "", "")
                continue
            net, st, n = r["net"], r["status"], r["attempts"]
            settled = st not in ("detected", "open")
            style = ("yellow" if not settled else "green" if net > 0 else "red" if net < 0 else "dim")
            label = st + (f"  ({n} tries)" if n > 1 else "")
            usd = f"{net * s.clip * s.engine_px() / 1e4:+,.0f}"
            tb.add_row(f"{int(L)} ms", Text(label, style=style), f"{net:+.1f}", usd)
    else:
        tb.add_row("—", Text("no event yet", style="dim"), "", "")
    return Panel(tb, title=title, border_style="magenta")


def event_log(s: Session, height: int) -> Panel:
    lines = list(s.log)[-max(height, 1):]
    txt = Text()
    for t, kind, msg, style in lines:
        txt.append(f"{hms(t)}  ", style="dim")
        txt.append(msg + "\n", style=style)
    if not lines:
        txt.append("waiting for the first dislocation…", style="dim")
    return Panel(txt, title=f"[bold]EVENT LOG[/] · {s.primary}", border_style="yellow")


def footer(s: Session) -> Panel:
    fee = s.fee_names[s.fee_i]
    L = int(s.latencies[s.lat_i])
    st = s.stats[f"{fee}@{L}ms"]
    parts = [f"[bold]SESSION[/]  incidents {s.incidents}",
             f"signals {st.signals}", f"filled {st.filled}", f"one-leg {st.one_leg}", f"missed {st.missed}",
             f"net {st.net_bps:+.1f} bp"]
    for fn in s.fee_names:
        u = s.stats[f"{fn}@{L}ms"].usd
        parts.append(f"{fn.upper()} [{'green' if u >= 0 else 'red'}]${u:+,.0f}[/]")
    if s.bridge is not None:
        acc = s.bridge.counts.get("ACCEPT_SHADOW", 0) + s.bridge.counts.get("SENT_LIVE", 0)
        rej = sum(v for k, v in s.bridge.counts.items() if k.startswith("REJECT"))
        age = s.bridge.rep.heartbeat_age_ms()
        link = "[red]no SPARK[/]" if age is None else ("[green]SPARK up[/]" if age < 1000 else "[red]SPARK stale[/]")
        parts.append(f"[blue]bridge[/] {link} sent {s.bridge.published} · acc {acc} · rej {rej}")
    return Panel(Text.from_markup("  │  ".join(parts) + f"\n[dim]{escape(KEYS_HELP)}[/]"), box=box.HEAVY)


def render(s: Session, state: dict, term_height: int) -> Layout:
    lay = Layout()
    log_h = max(term_height - 4 - 7 - 8 - 4, 6)
    lay.split_column(
        Layout(header(s, state), size=4),
        Layout(venues(s, state), size=7),
        Layout(name="mid", size=8),
        Layout(event_log(s, log_h - 2), ratio=1),
        Layout(footer(s), size=4),
    )
    lay["mid"].split_row(Layout(matrix(s)), Layout(latency_panel(s)))
    return lay


class KeyReader:
    """Non-blocking single-key reader (POSIX terminals). No-op when stdin is not a TTY."""

    def __init__(self):
        self.enabled = sys.stdin.isatty() and os.name == "posix"
        self.old = None

    def __enter__(self):
        if self.enabled:
            import termios
            import tty
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *a):
        if self.enabled and self.old is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def poll(self) -> str | None:
        if not self.enabled:
            return None
        r, _, _ = select.select([sys.stdin], [], [], 0)
        if not r:
            return None
        ch = os.read(self.fd, 3).decode(errors="ignore")
        return {"\x1b[C": "right", "\x1b[D": "left", " ": "space"}.get(ch, ch[:1])
