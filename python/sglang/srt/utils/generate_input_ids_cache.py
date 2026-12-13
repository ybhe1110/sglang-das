"""Reuse Generate input-ID validation's int64 pack (opt-in).

The public value remains a list; mutations invalidate the private packed copy.
Embeddings and the default API path retain the original validator.
"""

import os
from array import array

from sglang.srt.utils.field_validators import validate_optional_list_i64_1d_2d


class ValidatedInt64Ids(list):
    __slots__ = ("_packed_int64",)

    def __init__(self, values=(), packed=None):
        super().__init__(values)
        self._packed_int64 = packed

    def _invalidate(self):
        self._packed_int64 = None

    def __setitem__(self, key, value):
        self._invalidate()
        return super().__setitem__(key, value)

    def __delitem__(self, key):
        self._invalidate()
        return super().__delitem__(key)

    def append(self, value):
        self._invalidate()
        return super().append(value)

    def extend(self, values):
        self._invalidate()
        return super().extend(values)

    def insert(self, index, value):
        self._invalidate()
        return super().insert(index, value)

    def pop(self, index=-1):
        self._invalidate()
        return super().pop(index)

    def remove(self, value):
        self._invalidate()
        return super().remove(value)

    def clear(self):
        self._invalidate()
        return super().clear()

    def sort(self, *args, **kwargs):
        self._invalidate()
        return super().sort(*args, **kwargs)

    def reverse(self):
        self._invalidate()
        return super().reverse()

    def __iadd__(self, values):
        self._invalidate()
        return super().__iadd__(values)

    def __imul__(self, count):
        self._invalidate()
        return super().__imul__(count)

    def __reduce_ex__(self, protocol):
        # IPC/dump/copy round-trips preserve the public list and rebuild its
        # pack if subsequently needed; don't serialize a duplicate private array.
        return (type(self), (list(self),))


def _validate_and_pack_row(value):
    if value is None:
        raise ValueError("must not be None")
    if not isinstance(value, list):
        raise ValueError(f"must be list; got {type(value).__name__}")
    if not value:
        return value
    if not isinstance(value[0], int):
        raise ValueError(f"elements must be int; got {type(value[0]).__name__}")
    try:
        packed = array("q", value)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"contains non-int64 element: {exc}") from None
    return ValidatedInt64Ids(value, packed)


def validate_generate_input_ids(value):
    if os.environ.get("SGLANG_GENERATE_REUSE_VALIDATED_IDS", "0") != "1":
        return validate_optional_list_i64_1d_2d(value)
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"must be list or null; got {type(value).__name__}")
    if not value:
        return value
    if isinstance(value[0], int):
        return _validate_and_pack_row(value)
    if isinstance(value[0], list):
        result = []
        for index, row in enumerate(value):
            try:
                result.append(_validate_and_pack_row(row))
            except ValueError as exc:
                raise ValueError(f"row {index}: {exc}") from None
        return result
    raise ValueError(f"elements must be int or list; got {type(value[0]).__name__}")


def cached_input_ids_array(value):
    if value is None:
        return None
    if isinstance(value, ValidatedInt64Ids) and value._packed_int64 is not None:
        return value._packed_int64
    return array("q", value)
