"""Security scanning (R02): ClamAV gate between intake and extraction."""

from .clamav import ScannerConfig, probe, update_database
from .scan import ScanResult, scan_document

__all__ = ["ScanResult", "ScannerConfig", "probe", "scan_document", "update_database"]
