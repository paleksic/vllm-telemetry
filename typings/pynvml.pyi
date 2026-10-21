"""Types of the part of pynvml (nvidia-ml-py 13.615.71) that bench/sample/sample.py calls.

The module has no annotations; each name below is read from its code in pynvml.py of that
version (the venv's site-packages). Only these names: pyright reports any other one.
"""

from collections.abc import Sequence

NVML_FI_DEV_NVLINK_LINK_COUNT: int
NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX: int
NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX: int
NVML_FI_DEV_NVLINK_THROUGHPUT_RAW_TX: int
NVML_FI_DEV_NVLINK_THROUGHPUT_RAW_RX: int
NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL: int
NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_TOTAL: int
NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_TOTAL: int
NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_TOTAL: int
NVML_FI_DEV_NVLINK_ECC_DATA_ERROR_COUNT_TOTAL: int
NVML_FI_DEV_PCIE_REPLAY_COUNTER: int
NVML_FI_DEV_PCIE_REPLAY_ROLLOVER_COUNTER: int

class NVMLError(Exception):
    value: int  # the NVML return code

class c_nvmlDevice_t:
    """An opaque handle: the sampler only hands it back to NVML."""

class c_nvmlValue_t:
    """Union of the value types; which member is valid is told by c_nvmlFieldValue_t.valueType."""
    dVal: float
    uiVal: int
    ulVal: int
    ullVal: int
    sllVal: int
    siVal: int
    usVal: int

class c_nvmlFieldValue_t:
    fieldId: int
    scopeId: int
    valueType: int  # NVML_VALUE_TYPE_*: 0 double, 1 uint, 2 ulong, 3 ulonglong, 4 slonglong, 5 int, 6 ushort
    nvmlReturn: int  # 0 = the value is valid
    value: c_nvmlValue_t

def nvmlInit() -> None: ...
def nvmlShutdown() -> None: ...
def nvmlDeviceGetCount() -> int: ...
def nvmlDeviceGetHandleByIndex(index: int) -> c_nvmlDevice_t: ...
def nvmlDeviceGetUUID(handle: c_nvmlDevice_t) -> str: ...
def nvmlDeviceGetNvLinkState(device: c_nvmlDevice_t, link: int) -> int: ...
def nvmlDeviceGetFieldValues(
    handle: c_nvmlDevice_t, fieldIds: Sequence[int | tuple[int, int]]
) -> Sequence[c_nvmlFieldValue_t]: ...
