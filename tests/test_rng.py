"""Zufall: `egv_rng.py` ist die unveränderte Kopie der Vorlage (Kopier-Test), `egv_vecrng.Stream` liefert dieselbe Folge wie SplitMix64, nur blockweise."""

import hashlib
from pathlib import Path

import numpy as np

from egv_rng import SplitMix64
from egv_vecrng import Stream

ROOT = Path(__file__).resolve().parent.parent
# SHA-256 des Quelltexts von egv_rng.py (Zeilenenden auf LF normalisiert) = Vorlage `tools/templates/rng_splitmix64_exact.py` des Website-Repos (Stand 2026-12-12)
RNG_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_rng_ist_die_unveraenderte_kopie_der_vorlage():
    assert _sha(ROOT / "egv_rng.py") == RNG_SHA256
    vorlage = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if vorlage.is_file():  # nur im lokalen Projektordner vorhanden, nicht in der CI
        assert _sha(vorlage) == _sha(ROOT / "egv_rng.py")


def test_splitmix64_referenzwerte():
    """Bekannte Ausgaben von SplitMix64 mit Zufalls-Seed 0 (aus der Referenzimplementierung von Vigna): 0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4."""
    r = SplitMix64(0)
    assert r.next_u64() == 0xE220A8397B1DCDAF
    assert r.next_u64() == 0x6E789E6AA1B965F4


def test_block_stream_gleich_der_einzelfolge():
    for seed in (0, 1, 12345, 2**63 + 5, 2**64 - 1):
        ref = SplitMix64(seed)
        expect = [ref.next_u64() for _ in range(40)]
        s = Stream(seed)
        got = [int(x) for x in s.u64(15)] + [int(x) for x in s.u64((5, 5))[:].ravel()]
        assert got == expect


def test_random_und_below_gleich_der_einzelfolge():
    a, b = SplitMix64(7), Stream(7)
    assert list(b.random(6)) == [a.random() for _ in range(6)]
    assert [int(x) for x in b.below(20, 6)] == [a.below(20) for _ in range(6)]
    assert b.count == 12


def test_random_liegt_in_null_bis_eins_und_ist_gleichverteilt():
    x = Stream(99).random(100000)
    assert x.min() >= 0 and x.max() < 1
    assert abs(x.mean() - 0.5) < 0.01
    assert all(abs(np.mean((x >= k / 10) & (x < (k + 1) / 10)) - 0.1) < 0.01 for k in range(10))


def test_below_deckt_alle_werte_ab():
    v = Stream(5).below(7, 2000)
    assert set(v.tolist()) == set(range(7))


def test_permutation_ist_eine_permutation_und_reproduzierbar():
    p = Stream(3).permutation(50)
    assert sorted(p.tolist()) == list(range(50))
    assert Stream(3).permutation(50).tolist() == p.tolist()
    assert Stream(4).permutation(50).tolist() != p.tolist()


def test_gleicher_zufalls_seed_gleiche_folge_anderer_seed_andere():
    assert Stream(1).u64(10).tolist() == Stream(1).u64(10).tolist()
    assert Stream(1).u64(10).tolist() != Stream(2).u64(10).tolist()


def test_ein_test_findet_einen_falsch_gebauten_strom():
    """Selbsttest: ein Strom, der den Zähler bei 0 statt bei 1 beginnt, würde den Vergleich mit SplitMix64 verfehlen."""
    ref = SplitMix64(11)
    erste = ref.next_u64()
    s = Stream(11)
    s.count = -1  # absichtlich um eins verschoben
    assert int(s.u64(1)[0]) != erste
    assert int(Stream(11).u64(1)[0]) == erste
