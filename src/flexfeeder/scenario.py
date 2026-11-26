"""Prosumers on the feeder: a stylised future stock of rooftop PV, batteries, electric vehicles and heat pumps.

Load and PV shapes come from the SimBench profiles of the benchmark net (quarter hours of one year); the sizes of the
devices are assumptions chosen so that the feeder is congested on some days. Units are kW and kWh.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import network

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Stock:
    pv_factor: float = 5.0                # times the PV of the benchmark net
    battery_hours: float = 2.0
    battery_share_of_pv: float = 0.5      # battery power as a share of the PV capacity at the same bus
    ev_share: float = 0.7                 # share of connections with a wallbox
    ev_power: float = 11.0
    heat_pump_factor: float = 1.5
    efficiency: float = 0.92              # one way
    seed: int = 7


@dataclass
class Agent:
    bus: int
    load: np.ndarray                      # (T,) inflexible demand
    pv: np.ndarray                        # (T,) available PV
    pv_rating: float
    battery_kw: float
    battery_kwh: float
    ev_kwh: float                         # energy to deliver within the window (0: no vehicle)
    ev_window: np.ndarray                 # (T,) bool
    ev_kw: float
    hp: np.ndarray                        # (T,) baseline heat pump demand
    hp_max: float
    hp_buffer: float                      # kWh the heat pump may run ahead of or behind its baseline

    @property
    def flexible(self) -> bool:
        return self.battery_kw > 0 or self.ev_kwh > 0 or self.hp_max > 0 or self.pv_rating > 0

    def export_capacity(self) -> float:
        return self.pv_rating + self.battery_kw

    def import_capacity(self) -> float:
        return float(self.load.max()) + self.battery_kw + (self.ev_kw if self.ev_kwh else 0.0) + self.hp_max


class World:
    def __init__(self, stock: Stock = Stock()):
        import simbench as sb

        self.stock = stock
        self.feeder, meta = network.from_simbench()
        net = meta["net"]
        pos = meta["position"]
        profiles = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
        self.load_q = profiles[("load", "p_mw")].to_numpy() * 1000.0
        pv_q = profiles[("sgen", "p_mw")].to_numpy() * 1000.0
        kind = net.load.profile.astype(str)
        self.is_hp = kind.str.startswith(("Air", "Soil")).to_numpy()
        self.is_ev = kind.str.startswith(("HLS", "APLS")).to_numpy()      # replaced by the vehicle model below
        self.load_bus = np.array([pos[int(b)] for b in net.load.bus])
        self.pv_bus = np.array([pos[int(b)] for b in net.sgen.bus])
        self.pv_q = pv_q * stock.pv_factor
        self.buses = sorted(set(self.load_bus) | set(self.pv_bus))
        rng = np.random.default_rng(stock.seed)
        self.has_ev = {b: rng.random() < stock.ev_share for b in self.buses}
        self.prices = pd.read_csv(ROOT / "data" / "inputs" / "prices_2025.csv")

    @property
    def days(self) -> int:
        return self.load_q.shape[0] // 96

    def date(self, day: int) -> str:
        return sorted(self.prices.date.unique())[day]

    def price(self, day: int) -> tuple[np.ndarray, np.ndarray]:
        """Day-ahead price (EUR/MWh) and upward aFRR capacity price (EUR/MW/h) of the same day of 2025."""
        p = self.prices[self.prices.date == self.date(day % 365)]
        return p.day_ahead_eur_mwh.to_numpy(), p.afrr_up_capacity_eur_mw_h.to_numpy()

    def quarter(self, day: int) -> tuple[np.ndarray, np.ndarray]:
        """(load, available PV) per bus for the 96 quarter hours, kW."""
        part = slice(96 * day, 96 * (day + 1))
        load = np.zeros((self.feeder.n, 96))
        pv = np.zeros((self.feeder.n, 96))
        keep = ~(self.is_hp | self.is_ev)
        np.add.at(load, self.load_bus[keep], self.load_q[part][:, keep].T)
        np.add.at(pv, self.pv_bus, self.pv_q[part].T)
        return load, pv

    def agents(self, day: int) -> list[Agent]:
        """One agent per connected bus for one day, hourly."""
        s = self.stock
        load, pv = self.quarter(day)
        hourly = lambda a: a.reshape(a.shape[0], 24, 4).mean(axis=2)        # noqa: E731
        load, pv = hourly(load), hourly(pv)
        hp = np.zeros((self.feeder.n, 96))
        np.add.at(hp, self.load_bus[self.is_hp], self.load_q[96 * day: 96 * (day + 1)][:, self.is_hp].T)
        hp = hourly(hp) * s.heat_pump_factor
        year_hp = np.zeros(self.feeder.n)
        np.add.at(year_hp, self.load_bus[self.is_hp], self.load_q[:, self.is_hp].max(axis=0) * s.heat_pump_factor)
        pv_rating = np.zeros(self.feeder.n)
        np.add.at(pv_rating, self.pv_bus, self.pv_q.max(axis=0))
        rng = np.random.default_rng([s.seed, day])
        out = []
        for b in self.buses:
            window = np.zeros(24, bool)
            energy = 0.0
            if self.has_ev[b]:
                arrive = int(np.clip(round(rng.normal(18, 1.5)), 15, 22))
                leave = int(np.clip(round(rng.normal(7, 1.0)), 5, 9))
                window[arrive:] = True
                window[:leave] = True
                energy = float(rng.uniform(5, 18))
            kw = s.battery_share_of_pv * pv_rating[b]
            out.append(Agent(int(b), load[b], pv[b], float(pv_rating[b]), float(kw), float(kw * s.battery_hours),
                             energy, window, s.ev_power, hp[b], float(year_hp[b]), float(2.0 * hp[b].mean())))
        return out
