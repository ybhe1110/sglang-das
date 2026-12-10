import copy
import json
import os
import pickle
import unittest
from array import array
from unittest.mock import patch

from sglang.srt.utils.generate_input_ids_cache import (
    ValidatedInt64Ids,
    cached_input_ids_array,
    validate_generate_input_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_FLAG = "SGLANG_GENERATE_REUSE_VALIDATED_IDS"


class TestGenerateInputIdsCache(CustomTestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {_FLAG: "1"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_disabled_preserves_original_values(self):
        for flag in (None, "0", "true"):
            for raw in (None, [], [1, 2], [[1], [], [2, 3]]):
                with self.subTest(flag=flag, raw=raw):
                    with patch.dict(os.environ):
                        if flag is None:
                            os.environ.pop(_FLAG, None)
                        else:
                            os.environ[_FLAG] = flag
                        self.assertIs(validate_generate_input_ids(raw), raw)

    def test_long_input_reuses_validation_array(self):
        raw = list(range(131072))
        ids = validate_generate_input_ids(raw)
        self.assertIsInstance(ids, list)
        self.assertIsInstance(ids, ValidatedInt64Ids)
        self.assertEqual(ids, raw)
        packed = ids._packed_int64
        self.assertEqual(packed.typecode, "q")
        self.assertEqual(packed.itemsize, 8)
        self.assertEqual(packed, array("q", raw))
        self.assertIs(cached_input_ids_array(ids), packed)

    def test_batch_rows_have_independent_caches(self):
        ids = validate_generate_input_ids([[1, 2], [], [3]])
        self.assertEqual(ids, [[1, 2], [], [3]])
        for row in (ids[0], ids[2]):
            self.assertIs(cached_input_ids_array(row), row._packed_int64)
        unaffected = ids[2]._packed_int64
        ids[0][0] = 4
        self.assertEqual(cached_input_ids_array(ids[0]), array("q", [4, 2]))
        self.assertIs(cached_input_ids_array(ids[2]), unaffected)
        self.assertEqual(cached_input_ids_array(ids[1]), array("q"))

    def test_empty_and_none(self):
        self.assertIsNone(validate_generate_input_ids(None))
        self.assertIsNone(cached_input_ids_array(None))
        raw = []
        self.assertIs(validate_generate_input_ids(raw), raw)
        self.assertEqual(cached_input_ids_array(raw), array("q"))

    def test_int64_boundaries(self):
        values = [-(2**63), 0, 2**63 - 1]
        ids = validate_generate_input_ids(values)
        self.assertEqual(cached_input_ids_array(ids), array("q", values))

    def test_validation_errors_match_default_validator(self):
        """Caching must preserve strict integer types and invalid-ID diagnostics."""
        for raw in (
            (1, 2),
            "123",
            42,
            [1.5],
            [None],
            [True],
            [1, False],
            [1, 2.5],
            [0, 2**63],
            [-(2**63) - 1],
            [[1], ["x"]],
            [[1], [True]],
            [[1], [0, 2**63]],
            [[1], None],
            [[1], 2],
        ):
            with self.subTest(raw=raw):
                messages = []
                for flag in ("0", "1"):
                    with patch.dict(os.environ, {_FLAG: flag}):
                        with self.assertRaises(ValueError) as error:
                            validate_generate_input_ids(raw)
                        messages.append(str(error.exception))
                self.assertEqual(messages[0], messages[1])

    def test_mutations_invalidate_cache(self):
        mutations = {
            "setitem": lambda ids: ids.__setitem__(1, 9),
            "setslice": lambda ids: ids.__setitem__(slice(1, 2), [9]),
            "delitem": lambda ids: ids.__delitem__(1),
            "delslice": lambda ids: ids.__delitem__(slice(1, 2)),
            "append": lambda ids: ids.append(9),
            "extend": lambda ids: ids.extend([9]),
            "insert": lambda ids: ids.insert(1, 9),
            "pop": lambda ids: ids.pop(),
            "remove": lambda ids: ids.remove(1),
            "clear": lambda ids: ids.clear(),
            "sort": lambda ids: ids.sort(),
            "reverse": lambda ids: ids.reverse(),
            "iadd": lambda ids: ids.__iadd__([9]),
            "imul": lambda ids: ids.__imul__(2),
        }
        for name, mutate in mutations.items():
            with self.subTest(operation=name):
                ids = validate_generate_input_ids([3, 1, 2])
                packed = ids._packed_int64
                mutate(ids)
                self.assertIsNone(ids._packed_int64)
                rebuilt = cached_input_ids_array(ids)
                self.assertIsNot(rebuilt, packed)
                self.assertEqual(rebuilt, array("q", ids))

    def test_auto_truncate_repacks_current_input(self):
        ids = validate_generate_input_ids([1, 2, 3, 4])
        del ids[2:]
        self.assertEqual(cached_input_ids_array(ids), array("q", [1, 2]))

    def test_invalid_mutation_is_not_hidden_by_cache(self):
        ids = validate_generate_input_ids([1, 2])
        ids[1] = "bad"
        with self.assertRaises(TypeError):
            cached_input_ids_array(ids)
        ids[1] = 2**63
        with self.assertRaises(OverflowError):
            cached_input_ids_array(ids)

    def test_source_and_requests_do_not_share_state(self):
        raw = [1, 2, 3]
        first = validate_generate_input_ids(raw)
        second = validate_generate_input_ids(raw)
        self.assertIsNot(first, second)
        self.assertIsNot(first._packed_int64, second._packed_int64)
        raw[0] = 9
        self.assertEqual(first, [1, 2, 3])
        first[0] = 5
        self.assertEqual(cached_input_ids_array(second), array("q", [1, 2, 3]))
        self.assertEqual(cached_input_ids_array(first), array("q", [5, 2, 3]))

    def test_copy_and_pickle_drop_private_cache(self):
        ids = validate_generate_input_ids([1, 2, 3])
        for clone in (
            copy.copy(ids),
            copy.deepcopy(ids),
            pickle.loads(pickle.dumps(ids)),
        ):
            with self.subTest(clone_type=type(clone)):
                self.assertEqual(clone, ids)
                self.assertIsNot(clone, ids)
                self.assertIsNone(clone._packed_int64)
                self.assertEqual(cached_input_ids_array(clone), array("q", ids))
                clone[0] = 9
                self.assertEqual(ids, [1, 2, 3])
        self.assertEqual(json.loads(json.dumps(ids)), [1, 2, 3])

    def test_plain_lists_fall_back_to_original_packing(self):
        raw = [1, 2, 3]
        self.assertEqual(cached_input_ids_array(raw), array("q", raw))


if __name__ == "__main__":
    unittest.main()
