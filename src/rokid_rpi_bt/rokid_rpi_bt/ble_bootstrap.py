"""BLE GATT discovery and classic Bluetooth connection bootstrap."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Iterable

from .caps import Caps, CapsError, CapsType

LOGGER = logging.getLogger(__name__)

BLE_SERVICE_UUID = "00009100-0000-1000-8000-00805f9b34fb"
BOOTSTRAP_CHARACTERISTIC_UUID = "00009301-0000-1000-8000-00805f9b34fb"


@dataclass(slots=True)
class ScanResult:
    address: str
    name: str | None
    rssi: int | None
    service_uuids: tuple[str, ...]


@dataclass(slots=True)
class DeviceInfo:
    ble_mac: str
    classic_mac: str
    socket_uuid: str
    rokid_account: str = ""
    glasses_type: int = 0
    name: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeviceInfo":
        known = {field.name for field in cls.__dataclass_fields__.values()}
        values = {key: value for key, value in data.items() if key in known}
        return cls(**values)


class DeviceCache:
    """JSON cache of BLE-to-classic connection information."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        if path is None:
            config_home = Path(
                os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")
            )
            path = config_home / "rokid-bt" / "devices.json"
        self.path = Path(path)

    def load(self) -> dict[str, DeviceInfo]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            LOGGER.warning("ignoring unreadable device cache %s", self.path)
            return {}
        devices = raw.get("devices", raw) if isinstance(raw, dict) else {}
        result: dict[str, DeviceInfo] = {}
        for key, value in devices.items():
            if not isinstance(value, dict):
                continue
            try:
                device = DeviceInfo.from_dict(value)
            except TypeError:
                continue
            result[key.upper().replace("-", ":")] = device
        return result

    def get(self, address: str) -> DeviceInfo | None:
        return self.load().get(address.upper().replace("-", ":"))

    def save_device(self, device: DeviceInfo) -> None:
        devices = self.load()
        key = device.ble_mac.upper().replace("-", ":")
        devices[key] = device
        self._write(devices)

    def _write(self, devices: dict[str, DeviceInfo]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "devices": {
                key: asdict(device) for key, device in sorted(devices.items())
            },
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            if os.name != "nt":
                os.chmod(temporary, 0o600)
            temporary.replace(self.path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _uuid_string(value: Any) -> str:
    return str(value).lower()


async def scan_devices(
    *,
    timeout: float = 8.0,
    name_filter: str | Iterable[str] | None = None,
    all_devices: bool = False,
) -> list[ScanResult]:
    """Scan for Rokid's 00009100 BLE service, or all nearby BLE devices."""

    try:
        from bleak import BleakScanner
    except ImportError as exc:
        raise RuntimeError("BLE bootstrap requires the 'bleak' package") from exc

    kwargs: dict[str, Any] = {"timeout": timeout}
    if not all_devices:
        kwargs["service_uuids"] = [BLE_SERVICE_UUID]
    try:
        discovered = await BleakScanner.discover(
            return_adv=True, **kwargs
        )
    except TypeError:
        # Older bleak versions expose the same result without keyword support.
        discovered = await BleakScanner.discover(**kwargs)

    if name_filter is None:
        filters: tuple[str, ...] = ()
    elif isinstance(name_filter, str):
        filters = (name_filter.casefold(),)
    else:
        filters = tuple(item.casefold() for item in name_filter)

    results: list[ScanResult] = []
    items = discovered.values() if isinstance(discovered, dict) else discovered
    for item in items:
        if isinstance(item, tuple) and len(item) == 2:
            device, advertisement = item
        else:
            device, advertisement = item, None
        name = getattr(device, "name", None)
        if advertisement is not None:
            name = getattr(advertisement, "local_name", None) or name
        if filters and not any(part in (name or "").casefold() for part in filters):
            continue
        service_uuids = tuple(
            _uuid_string(value)
            for value in getattr(advertisement, "service_uuids", None) or ()
        )
        results.append(
            ScanResult(
                address=str(getattr(device, "address", "")),
                name=name,
                rssi=getattr(advertisement, "rssi", None)
                if advertisement is not None
                else getattr(device, "rssi", None),
                service_uuids=service_uuids,
            )
        )
    results.sort(key=lambda item: item.rssi if item.rssi is not None else -999, reverse=True)
    return results


async def bootstrap_device(
    ble_mac: str,
    *,
    cache: DeviceCache | None = None,
    save: bool = False,
    timeout: float = 15.0,
) -> DeviceInfo:
    """Read 00009301 over BLE and return classic RFCOMM connection details."""

    try:
        from bleak import BleakClient
    except ImportError as exc:
        raise RuntimeError("BLE bootstrap requires the 'bleak' package") from exc

    async with BleakClient(ble_mac, timeout=timeout) as client:
        raw = await client.read_gatt_char(BOOTSTRAP_CHARACTERISTIC_UUID)
    device = parse_bootstrap_caps(bytes(raw), ble_mac=ble_mac)
    if save:
        (cache or DeviceCache()).save_device(device)
    return device


def parse_bootstrap_caps(
    raw: bytes | bytearray | memoryview,
    *,
    ble_mac: str = "",
    logger: Callable[[str], None] | None = None,
) -> DeviceInfo:
    """Parse the Android or iOS bootstrap Caps payload.

    Android returns ``[socket_uuid, classic_mac, account, glasses_type]`` at
    indexes 0-3. iOS/MFi returns ``[mfi, socket_uuid, account, glasses_type,
    version, classic_mac]`` at indexes 0-5.
    """

    caps = Caps.from_bytes(raw)
    if len(caps) < 2:
        raise CapsError("bootstrap Caps must contain at least two members")
    first_type = caps.type_at(0)
    if first_type is CapsType.STRING:
        socket_uuid = caps.get_string(0)
        if caps.type_at(1) is not CapsType.STRING:
            raise CapsError("bootstrap index 1 (classic MAC) must be a string")
        classic_mac = caps.get_string(1)
        rokid_account = ""
        glasses_type = 0
        if len(caps) > 2:
            if caps.type_at(2) is not CapsType.STRING:
                raise CapsError(
                    "bootstrap index 2 (Rokid account) must be a string"
                )
            rokid_account = caps.get_string(2)
        if len(caps) > 3:
            if caps.type_at(3) is CapsType.INT32:
                glasses_type = caps.get_int32(3)
            elif caps.type_at(3) is CapsType.UINT32:
                glasses_type = caps.get_uint32(3)
            else:
                raise CapsError(
                    "bootstrap index 3 (glasses type) must be int32 or uint32"
                )
    elif first_type is CapsType.UINT32:
        # MFi value at index 0 is informational for this client. The paired
        # service record itself is carried as a string at index 1.
        if caps.type_at(1) is not CapsType.STRING:
            raise CapsError(
                "iOS bootstrap index 1 (socket UUID) must be a string"
            )
        socket_uuid = caps.get_string(1)
        rokid_account = ""
        glasses_type = 0
        classic_mac = ""
        if len(caps) > 2:
            if caps.type_at(2) is not CapsType.STRING:
                raise CapsError(
                    "iOS bootstrap index 2 (Rokid account) must be a string"
                )
            rokid_account = caps.get_string(2)
        if len(caps) > 3:
            if caps.type_at(3) is CapsType.INT32:
                glasses_type = caps.get_int32(3)
            elif caps.type_at(3) is CapsType.UINT32:
                glasses_type = caps.get_uint32(3)
            else:
                raise CapsError(
                    "iOS bootstrap index 3 (glasses type) must be int32 or uint32"
                )
        if len(caps) > 4 and caps.type_at(4) is not CapsType.UINT32:
            raise CapsError("iOS bootstrap index 4 (version) must be uint32")
        if len(caps) > 5:
            if caps.type_at(5) is not CapsType.STRING:
                raise CapsError(
                    "iOS bootstrap index 5 (classic MAC) must be a string"
                )
            classic_mac = caps.get_string(5)
        message = (
            "bootstrap index 0 is uint32; parsed the iOS/MFi Caps layout "
            f"with service record {socket_uuid}"
        )
        (logger or LOGGER.warning)(message)
    else:
        raise CapsError(
            f"bootstrap index 0 must be string or uint32, got {first_type.value}"
        )
    return DeviceInfo(
        ble_mac=ble_mac.upper().replace("-", ":"),
        classic_mac=classic_mac,
        socket_uuid=socket_uuid,
        rokid_account=rokid_account,
        glasses_type=glasses_type,
    )


async def bootstrap_with_cache(
    ble_mac: str,
    *,
    cache: DeviceCache | None = None,
    refresh: bool = False,
    save: bool = True,
    timeout: float = 15.0,
) -> DeviceInfo:
    """Use a cached device record unless ``refresh`` is requested."""

    device_cache = cache or DeviceCache()
    if not refresh:
        cached = device_cache.get(ble_mac)
        if cached is not None:
            return cached
    return await bootstrap_device(
        ble_mac, cache=device_cache, save=save, timeout=timeout
    )


__all__ = [
    "BLE_SERVICE_UUID",
    "BOOTSTRAP_CHARACTERISTIC_UUID",
    "DeviceCache",
    "DeviceInfo",
    "ScanResult",
    "bootstrap_device",
    "bootstrap_with_cache",
    "parse_bootstrap_caps",
    "scan_devices",
]
