"""BULGU-1 kalıcı regresyon guard'ı — `nihai/data/alpaca_stream_provider.py` kritik
sağlamlık/veri-kalite özelliklerini KORUMALI. (Eskiden MainHub kopyasıyla parite de
denetleniyordu; MainHub 2026-12-16'da kaldırıldı.)"""
from pathlib import Path

_NIHAI = Path(__file__).resolve().parents[1] / "nihai" / "data" / "alpaca_stream_provider.py"

_REQUIRED = [
    "_patched_run_forever",                       # CPU-spin/log-flood koruması (monkeypatch)
    "DataStream._run_forever = _patched_run_forever",
    "subscribe_trades",                           # gerçek son-işlem aboneliği
    "async def _on_trade",                        # gerçek son-işlem işleyicisi
    "hit[2] >= lookback_bars",                    # lookback-duyarlı seed cache
    "symbols_with_trades",                        # stream_status trade sayacı
    "backoff = min(backoff * 2.0, 60.0)",         # üstel reconnect backoff
]


def test_stream_provider_retains_reconciled_features():
    src = _NIHAI.read_text(encoding="utf-8")
    missing = [sig for sig in _REQUIRED if sig not in src]
    assert not missing, f"{_NIHAI.name} şu birleştirilmiş özellikleri kaybetmiş: {missing}"
