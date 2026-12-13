from ..contracts import ns


class ReadinessLedger:
    """Append-only dependency DAG. Consumers cannot access future/unready packets."""
    def __init__(self, clock_domain='virtual'):
        self.clock_domain = clock_domain
        self._packets = {}

    def register(self, packet):
        if packet.clock_domain != self.clock_domain:
            raise ValueError("map packet timestamps before registration")
        if packet.packet_id in self._packets:
            raise ValueError("duplicate packet ID")
        for key in packet.dependencies:
            if key not in self._packets:
                raise ValueError("dependency must be registered first")
            if self._packets[key].t_ready > packet.t_ready:
                raise ValueError("feature ready before dependency")
        self._packets[packet.packet_id] = packet

    def is_ready(self, key, t_now):
        now = ns(t_now)
        p = self._packets.get(key)
        return bool(p is not None and p.valid and p.t_ready <= now and
                    all(self.is_ready(dep, now) for dep in p.dependencies))

    def require(self, key, t_now):
        if not self.is_ready(key, t_now):
            raise ValueError(f"packet {key} or dependency is not ready")
        return self._packets[key]

    def snapshot(self, t_now):
        return {k: p for k, p in self._packets.items() if self.is_ready(k, t_now)}
