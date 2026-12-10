"""Choose a draft source and width per step from measured step cost and acceptance.

``SpecBudget`` widens or narrows one width from acceptance streaks. ``SpecController``
instead picks, for each step, the option with the most expected tokens per millisecond:

* an option is ``(source, width)``; ``(None, 0)`` is a plain decode step;
* expected tokens of an option are ``1 + sum_i prod_{j<=i} p[source][j]``, where
  ``p[source][j]`` is the acceptance estimate of draft position ``j``;
* the cost of an option is the measured wall time of its steps, averaged per option;
* a speculative option must beat plain decoding by ``min_gain`` to be chosen.

Acceptance and cost are both learned online. A source starts from its prior acceptance;
an option without a measurement borrows the cost of the nearest measured width of the same
source. Each option offered is first run ``warmup + 1`` times so it has a measured cost;
the first ``warmup`` samples are dropped because they usually include a one-time capture or
compile. Every ``probe_every`` steps the
controller runs the option whose estimate is oldest, so a source keeps reporting
acceptance while plain decoding wins and a stale cost can recover.

The caller names its sources (``"mtp"``, ``"lookup"`` ...). The controller holds no
device state. This module must not import a device library or a plugin.
"""
from dataclasses import dataclass

PLAIN = (None, 0)


@dataclass
class _Cost:
    ms: float = 0.0
    seen: int = 0
    used: int = 0  # step counter of the last measurement


class SpecController:
    """Pick ``(source, width)`` per step; report each step with ``observe``.

    ``sources`` maps a source name to its prior acceptance, a float for every position or a
    sequence per position. ``max_width`` is an int or a per-source mapping. ``cost_hint``
    optionally gives ``(source, width) -> ms`` before any measurement exists.
    """

    def __init__(self, sources, max_width, *, min_gain=0.03, ema=0.1, probe_every=16,
                 warmup=1, cost_hint=None):
        if not sources:
            raise ValueError("the speculation controller needs at least one draft source")
        if not 0 < ema <= 1:
            raise ValueError("ema must be in (0, 1]")
        self.ema, self.min_gain = ema, min_gain
        self.probe_every, self.warmup = probe_every, warmup
        self.cost_hint = cost_hint
        self.max_width = {name: int(max_width[name] if isinstance(max_width, dict) else max_width)
                          for name in sources}
        self.accept = {}
        for name, prior in sources.items():
            width = self.max_width[name]
            if width < 1:
                raise ValueError(f"draft source {name!r} needs a positive maximum width")
            values = [float(prior)] * width if isinstance(prior, (int, float)) else [float(p) for p in prior]
            if len(values) < width:
                values += values[-1:] * (width - len(values))
            if not all(0 <= p <= 1 for p in values):
                raise ValueError("acceptance priors must be probabilities")
            self.accept[name] = values[:width]
        self.costs = {}
        self.steps = 0
        self.counts = {}

    # -- estimates ---------------------------------------------------------------------
    def expected_tokens(self, source, width):
        total, run = 1.0, 1.0
        for p in self.accept[source][:width] if source is not None else ():
            run *= p
            total += run
        return total

    def step_ms(self, option):
        cost = self.costs.get(option)
        if cost and cost.seen > self.warmup:
            return cost.ms
        if self.cost_hint is not None:
            hinted = self.cost_hint(*option)
            if hinted is not None:
                return float(hinted)
        source, width = option
        measured = [(abs(w - width), c.ms) for (s, w), c in self.costs.items()
                    if s == source and c.seen > self.warmup]
        if measured:
            return min(measured)[1]
        known = [c.ms for c in self.costs.values() if c.seen > self.warmup]
        return min(known) if known else 1.0

    def rate(self, option):
        return self.expected_tokens(*option) / max(self.step_ms(option), 1e-6)

    # -- decisions ---------------------------------------------------------------------
    def options(self, available=None):
        """Plain decoding plus every width each source can draft this step."""
        out = [PLAIN]
        for name, width in self.max_width.items():
            if available is not None:
                width = min(width, int(available.get(name, 0)))
            out.extend((name, k) for k in range(1, width + 1))
        return out

    def choose(self, available=None):
        """Return ``(source, width)``; ``available`` caps each source's width this step."""
        self.steps += 1
        options = self.options(available)
        if len(options) == 1:
            return PLAIN
        for option in options:
            cost = self.costs.get(option)
            if cost is None or cost.seen <= self.warmup:
                return option
        if self.probe_every and self.steps % self.probe_every == 0:
            return min(options, key=lambda o: self.costs[o].used if o in self.costs else -1)
        base = self.rate(PLAIN)
        best = max(options[1:], key=self.rate)
        return best if self.rate(best) > base * (1 + self.min_gain) else PLAIN

    def observe(self, option, proposed, accepted, ms):
        """Record one step: ``proposed`` drafts of ``option``, ``accepted`` of them, ``ms`` wall time.

        Positions ``0..accepted-1`` count as accepted and position ``accepted`` as rejected;
        positions after the first rejection were not tested and keep their estimate.
        """
        source, width = option
        if accepted > proposed or proposed > width or min(proposed, accepted) < 0:
            raise ValueError("the observed counts do not fit the chosen option")
        cost = self.costs.setdefault(option, _Cost())
        cost.seen += 1
        cost.used = self.steps
        if cost.seen > self.warmup:
            first = cost.seen == self.warmup + 1
            cost.ms = ms if first else cost.ms + self.ema * (ms - cost.ms)
        self.counts[option] = self.counts.get(option, 0) + 1
        if source is None:
            return
        rates = self.accept[source]
        for i in range(min(proposed, accepted + 1)):
            hit = 1.0 if i < accepted else 0.0
            rates[i] += self.ema * (hit - rates[i])

    def receipt(self):
        """Current estimates, for traces and benchmarks."""
        return dict(
            acceptance={name: [round(p, 3) for p in rates] for name, rates in self.accept.items()},
            step_ms={f"{s or 'plain'}:{w}": round(c.ms, 3) for (s, w), c in self.costs.items()
                     if c.seen > self.warmup},
            chosen={f"{s or 'plain'}:{w}": n for (s, w), n in self.counts.items()})
