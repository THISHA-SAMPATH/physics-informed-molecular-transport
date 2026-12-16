"""Tests for read-only benchmark provenance hashing and verification."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import importlib.util
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from src.data.provenance import (
    GROUND_TRUTH_SUMMARY_COLUMNS,
    PROVENANCE_FILENAME,
    PROVENANCE_SCHEMA_VERSION,
    ProvenanceError,
    canonical_sha256,
    describe_file,
    hash_dataset_files,
    is_valid_sha256_hex,
    load_provenance,
    parse_provenance_json,
    raw_sha256,
    summarize_csv,
    unsafe_name_reason,
    validate_provenance_record,
    verify_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "randomized_benchmark.py"

TRAJ_LF = (
    b"track_id,frame,x,y,time\n"
    b"1,0,0.0,0.0,0.0\n"
    b"1,1,0.1,-0.2,0.05\n"
    b"2,0,1.5,2.5,0.0\n"
)
SUMMARY_LF = b"track_id,motion_model\n1,brownian\n2,directed\n"
GT_LF = b'{\n  "num_tracks": 2,\n  "tracks": [\n    {"track_id": 1},\n    {"track_id": 2}\n  ]\n}\n'
MANIFEST_LF = b'{\n  "experiment": "fixture"\n}\n'


def _crlf(data: bytes) -> bytes:
    return data.replace(b"\n", b"\r\n")


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("randomized_benchmark_cli", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _snapshot(directory: Path) -> dict[str, tuple[bytes, int]]:
    return {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(directory.iterdir())
    }


class _FixtureMixin:
    """Create a small v1-like dataset directory in a temporary folder."""

    def _make_dataset(self, root: Path, *, crlf: bool = False) -> Path:
        ds = root / "dataset"
        ds.mkdir()
        conv = _crlf if crlf else (lambda b: b)
        (ds / "trajectories.csv").write_bytes(conv(TRAJ_LF))
        (ds / "ground_truth_summary.csv").write_bytes(conv(SUMMARY_LF))
        (ds / "ground_truth.json").write_bytes(conv(GT_LF))
        (ds / "manifest.json").write_bytes(conv(MANIFEST_LF))
        return ds

    def _make_provenance(self, ds: Path) -> dict:
        files = hash_dataset_files(ds)
        for entry in files.values():
            entry.pop("sha256_raw_local")
            entry.pop("raw_bytes_local")
        return {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "dataset_id": "fixture",
            "dataset_version": "v1",
            "files": files,
        }


class TestCanonicalHashing(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, name: str, data: bytes) -> Path:
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_raw_sha256_matches_hashlib(self) -> None:
        data = b"abc\r\ndef\n" * 1000
        path = self._write("a.bin", data)
        digest, size = raw_sha256(path, chunk_size=7)
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        self.assertEqual(size, len(data))

    def test_known_vector(self) -> None:
        path = self._write("abc.txt", b"abc")
        self.assertEqual(
            canonical_sha256(path)[0],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )

    def test_crlf_and_lf_have_identical_canonical_hash(self) -> None:
        lf = self._write("lf.csv", TRAJ_LF)
        crlf = self._write("crlf.csv", _crlf(TRAJ_LF))
        expected = hashlib.sha256(TRAJ_LF).hexdigest()
        for chunk in (1, 2, 3, 5, 64, 1 << 20):
            h_lf, n_lf = canonical_sha256(lf, chunk_size=chunk)
            h_crlf, n_crlf = canonical_sha256(crlf, chunk_size=chunk)
            self.assertEqual(h_lf, expected, msg=f"chunk={chunk}")
            self.assertEqual(h_crlf, expected, msg=f"chunk={chunk}")
            self.assertEqual(n_lf, len(TRAJ_LF))
            self.assertEqual(n_crlf, len(TRAJ_LF))
        self.assertNotEqual(raw_sha256(lf)[0], raw_sha256(crlf)[0])

    def test_crlf_split_across_chunk_boundary(self) -> None:
        # With chunk_size=4 the first CRLF pair straddles a block boundary.
        data = b"abc\r\nxyz\r\n"
        path = self._write("split.txt", data)
        expected = hashlib.sha256(b"abc\nxyz\n").hexdigest()
        for chunk in range(1, len(data) + 2):
            self.assertEqual(canonical_sha256(path, chunk_size=chunk)[0], expected)

    def test_lone_cr_and_trailing_cr_preserved(self) -> None:
        data = b"a\rb\r\r\nc\r"
        path = self._write("cr.txt", data)
        expected_bytes = b"a\rb\r\nc\r"
        for chunk in (1, 2, 3, 100):
            digest, size = canonical_sha256(path, chunk_size=chunk)
            self.assertEqual(digest, hashlib.sha256(expected_bytes).hexdigest())
            self.assertEqual(size, len(expected_bytes))

    def test_empty_file(self) -> None:
        path = self._write("empty.txt", b"")
        self.assertEqual(canonical_sha256(path), (hashlib.sha256(b"").hexdigest(), 0))

    def test_invalid_chunk_size_rejected(self) -> None:
        path = self._write("x.txt", b"x")
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                canonical_sha256(path, chunk_size=bad)  # type: ignore[arg-type]

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            canonical_sha256(self.root / "nope.csv")

    def test_sha256_format_validator(self) -> None:
        good = hashlib.sha256(b"").hexdigest()
        self.assertTrue(is_valid_sha256_hex(good))
        self.assertFalse(is_valid_sha256_hex(good[:63]))
        self.assertFalse(is_valid_sha256_hex(good.upper()))
        self.assertFalse(is_valid_sha256_hex(good[:63] + "g"))
        self.assertFalse(is_valid_sha256_hex(None))


class TestCsvAndFileSummaries(_FixtureMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_csv_summary_counts_and_ids(self) -> None:
        for crlf in (False, True):
            path = self.root / f"t_{crlf}.csv"
            path.write_bytes(_crlf(TRAJ_LF) if crlf else TRAJ_LF)
            summary = summarize_csv(path, id_column="track_id")
            self.assertEqual(summary.columns, ("track_id", "frame", "x", "y", "time"))
            self.assertEqual(summary.num_rows, 3)
            self.assertEqual(summary.num_distinct_ids, 2)

    def test_csv_edge_cases(self) -> None:
        empty = self.root / "empty.csv"
        empty.write_bytes(b"")
        with self.assertRaises(ProvenanceError):
            summarize_csv(empty)
        header_only = self.root / "header.csv"
        header_only.write_bytes(b"track_id,frame\n")
        self.assertEqual(summarize_csv(header_only).num_rows, 0)
        ragged = self.root / "ragged.csv"
        ragged.write_bytes(b"a,b\n1,2\n3\n")
        with self.assertRaises(ProvenanceError):
            summarize_csv(ragged)
        with self.assertRaises(ProvenanceError):
            summarize_csv(header_only, id_column="missing")

    def test_hash_dataset_files_excludes_provenance(self) -> None:
        ds = self._make_dataset(self.root)
        (ds / PROVENANCE_FILENAME).write_text("{}", encoding="utf-8")
        files = hash_dataset_files(ds)
        self.assertEqual(
            sorted(files),
            ["ground_truth.json", "ground_truth_summary.csv", "manifest.json", "trajectories.csv"],
        )
        self.assertEqual(files["ground_truth.json"]["num_records"], 2)
        self.assertEqual(files["trajectories.csv"]["num_distinct_ids"], 2)
        for entry in files.values():
            self.assertEqual(len(entry["sha256_canonical"]), 64)

    def test_describe_invalid_json(self) -> None:
        bad = self.root / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ProvenanceError):
            describe_file(bad)
        with self.assertRaises(ProvenanceError):
            describe_file(bad, json_records_key="tracks")

    def test_hash_missing_directory(self) -> None:
        with self.assertRaises(ProvenanceError):
            hash_dataset_files(self.root / "missing")


class TestProvenanceValidation(_FixtureMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ds = self._make_dataset(self.root)
        self.prov = self._make_provenance(self.ds)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_record_accepted(self) -> None:
        self.assertIs(validate_provenance_record(self.prov), self.prov)

    def test_invalid_records_rejected(self) -> None:
        name = "trajectories.csv"
        mutations = [
            lambda r: r.pop("files"),
            lambda r: r.pop("dataset_id"),
            lambda r: r.__setitem__("schema_version", "9.9"),
            lambda r: r.__setitem__("files", {}),
            lambda r: r.__setitem__("files", []),
            lambda r: r["files"][name].__setitem__("sha256_canonical", "abc"),
            lambda r: r["files"][name].__setitem__(
                "sha256_canonical", r["files"][name]["sha256_canonical"].upper()
            ),
            lambda r: r["files"][name].pop("canonical_bytes"),
            lambda r: r["files"][name].__setitem__("num_rows", -1),
            lambda r: r["files"][name].__setitem__("num_rows", True),
            lambda r: r["files"][name].__setitem__("columns", "track_id"),
            lambda r: r["files"].__setitem__("../escape.csv", r["files"][name]),
            lambda r: r["files"].__setitem__("sub/dir.csv", r["files"][name]),
            lambda r: r["files"].__setitem__(PROVENANCE_FILENAME, r["files"][name]),
        ]
        for idx, mutate in enumerate(mutations):
            record = copy.deepcopy(self.prov)
            mutate(record)
            with self.assertRaises(ProvenanceError, msg=f"mutation {idx}"):
                validate_provenance_record(record)
        with self.assertRaises(ProvenanceError):
            validate_provenance_record(["not", "a", "dict"])

    def test_load_provenance_errors(self) -> None:
        with self.assertRaises(ProvenanceError):
            load_provenance(self.root / "absent.json")
        bad = self.root / "bad.json"
        bad.write_text("{oops", encoding="utf-8")
        with self.assertRaises(ProvenanceError):
            load_provenance(bad)
        good = self.root / "good.json"
        good.write_text(json.dumps(self.prov), encoding="utf-8")
        self.assertEqual(load_provenance(good)["dataset_id"], "fixture")


class TestVerification(_FixtureMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ds = self._make_dataset(self.root)
        self.prov = self._make_provenance(self.ds)

    def tearDown(self) -> None:
        for path in self.root.rglob("*"):
            if path.is_file():
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        self._tmp.cleanup()

    def _failed(self, report) -> set[tuple[str, str]]:
        return {(c.file, c.check) for c in report.failures}

    def test_verification_passes_for_lf_and_crlf_checkouts(self) -> None:
        self.assertTrue(verify_dataset(self.ds, self.prov).passed)
        other = self.root / "crlf_root"
        other.mkdir()
        ds_crlf = self._make_dataset(other, crlf=True)
        report = verify_dataset(
            ds_crlf,
            self.prov,
            required_files=("trajectories.csv", "manifest.json"),
            expected_columns={"trajectories.csv": ("track_id", "frame", "x", "y", "time")},
        )
        self.assertTrue(report.passed, msg=report.failures)

    def test_missing_file_detected(self) -> None:
        (self.ds / "ground_truth.json").unlink()
        report = verify_dataset(self.ds, self.prov)
        self.assertFalse(report.passed)
        self.assertIn(("ground_truth.json", "exists"), self._failed(report))

    def test_incorrect_checksum_detected(self) -> None:
        data = (self.ds / "trajectories.csv").read_bytes().replace(b"0.1,", b"0.2,")
        (self.ds / "trajectories.csv").write_bytes(data)
        report = verify_dataset(self.ds, self.prov)
        self.assertIn(("trajectories.csv", "sha256_canonical"), self._failed(report))
        self.assertNotIn(("trajectories.csv", "canonical_bytes"), self._failed(report))

    def test_recorded_checksum_mismatch_detected(self) -> None:
        record = copy.deepcopy(self.prov)
        record["files"]["manifest.json"]["sha256_canonical"] = "0" * 64
        report = verify_dataset(self.ds, record)
        self.assertEqual(self._failed(report), {("manifest.json", "sha256_canonical")})

    def test_incorrect_csv_schema_detected(self) -> None:
        (self.ds / "trajectories.csv").write_bytes(
            TRAJ_LF.replace(b"track_id,frame,x,y,time", b"track_id,frame,y,x,time")
        )
        report = verify_dataset(
            self.ds,
            self.prov,
            expected_columns={"trajectories.csv": ("track_id", "frame", "x", "y", "time")},
        )
        failed = self._failed(report)
        self.assertIn(("trajectories.csv", "columns"), failed)
        self.assertIn(("trajectories.csv", "expected_schema"), failed)

    def test_row_count_and_ragged_csv_detected(self) -> None:
        (self.ds / "trajectories.csv").write_bytes(TRAJ_LF + b"2,1,1.6,2.4,0.05\n")
        self.assertIn(
            ("trajectories.csv", "num_rows"), self._failed(verify_dataset(self.ds, self.prov))
        )
        (self.ds / "trajectories.csv").write_bytes(TRAJ_LF + b"2,1\n")
        self.assertIn(
            ("trajectories.csv", "csv_parse"), self._failed(verify_dataset(self.ds, self.prov))
        )

    def test_json_record_count_and_parse_failures(self) -> None:
        (self.ds / "ground_truth.json").write_text(
            json.dumps({"num_tracks": 1, "tracks": [{"track_id": 1}]}), encoding="utf-8"
        )
        self.assertIn(
            ("ground_truth.json", "num_records"),
            self._failed(verify_dataset(self.ds, self.prov)),
        )
        (self.ds / "ground_truth.json").write_text("{bad", encoding="utf-8")
        self.assertIn(
            ("ground_truth.json", "json_parse"),
            self._failed(verify_dataset(self.ds, self.prov)),
        )

    def test_required_file_not_listed_and_unlisted_extra(self) -> None:
        record = copy.deepcopy(self.prov)
        record["files"].pop("manifest.json")
        (self.ds / "extra.txt").write_bytes(b"x")
        report = verify_dataset(self.ds, record, required_files=("manifest.json",))
        self.assertIn(("manifest.json", "listed_in_provenance"), self._failed(report))
        self.assertEqual(report.unlisted_files, ("extra.txt", "manifest.json"))

    def test_missing_directory(self) -> None:
        report = verify_dataset(self.root / "nope", self.prov)
        self.assertFalse(report.passed)

    def test_invalid_provenance_rejected_by_verify(self) -> None:
        record = copy.deepcopy(self.prov)
        record["files"]["trajectories.csv"]["sha256_canonical"] = "xyz"
        with self.assertRaises(ProvenanceError):
            verify_dataset(self.ds, record)

    def test_verify_and_hash_are_read_only(self) -> None:
        (self.ds / PROVENANCE_FILENAME).write_text(json.dumps(self.prov), encoding="utf-8")
        before = _snapshot(self.ds)
        for path in self.ds.iterdir():
            os.chmod(path, stat.S_IREAD)  # writing would now raise PermissionError
        try:
            self.assertTrue(verify_dataset(self.ds, self.prov).passed)
            hash_dataset_files(self.ds)
            cli = _load_cli_module()
            with contextlib.redirect_stdout(io.StringIO()):
                # Exit 1: the small fixture summary CSV lacks the full v1 schema.
                # This test only asserts that no file is written or modified.
                self.assertEqual(cli.main(["verify", "--dataset", str(self.ds)]), 1)
                self.assertEqual(cli.main(["hash", "--dataset", str(self.ds)]), 0)
        finally:
            for path in self.ds.iterdir():
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        self.assertEqual(before, _snapshot(self.ds))


class TestCommandLine(_FixtureMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ds = self._make_dataset(self.root)
        self.cli = _load_cli_module()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_hash_outputs_json(self) -> None:
        code, out, _ = self._run(["hash", "--dataset", str(self.ds)])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(
            payload["trajectories.csv"]["sha256_canonical"], hashlib.sha256(TRAJ_LF).hexdigest()
        )

    def test_verify_exit_codes(self) -> None:
        code, _, err = self._run(["verify", "--dataset", str(self.ds)])
        self.assertEqual(code, 2)  # no provenance.json yet
        self.assertIn("Provenance file not found", err)

        prov = self._make_provenance(self.ds)
        prov_path = self.root / "prov.json"
        prov_path.write_text(json.dumps(prov), encoding="utf-8")
        code, out, _ = self._run(
            ["verify", "--dataset", str(self.ds), "--provenance", str(prov_path)]
        )
        self.assertEqual(code, 1)  # fixture summary CSV lacks the full v1 schema
        self.assertIn("expected_schema", out)

        code, _, _ = self._run(["verify", "--dataset", str(self.root / "missing")])
        self.assertEqual(code, 2)

        prov_path.write_text("{bad", encoding="utf-8")
        code, _, _ = self._run(
            ["verify", "--dataset", str(self.ds), "--provenance", str(prov_path)]
        )
        self.assertEqual(code, 2)

    def test_no_write_commands_or_force_option(self) -> None:
        parser = self.cli.build_parser()
        sub = next(a for a in parser._actions if a.dest == "command")
        # Phase 5.5 added the read-only ``replay`` command; no generation command exists.
        self.assertEqual(sorted(sub.choices), ["hash", "replay", "verify"])
        self.assertNotIn("generate", sub.choices)
        for name, sp in sub.choices.items():
            opts = {o for a in sp._actions for o in a.option_strings}
            self.assertFalse(
                opts & {"--force", "--overwrite", "--output", "--out", "-o"}, msg=name
            )


FULL_SUMMARY_LF = (
    ",".join(GROUND_TRUTH_SUMMARY_COLUMNS).encode()
    + b"\n"
    + b"\n".join(
        ",".join([str(tid), "brownian"] + ["0"] * (len(GROUND_TRUTH_SUMMARY_COLUMNS) - 2)).encode()
        for tid in (1, 2)
    )
    + b"\n"
)


class _FullSchemaMixin(_FixtureMixin):
    """Fixture whose files satisfy the full v1 schema expected by the CLI."""

    def _make_full_dataset(self, root: Path, *, with_provenance: bool = True) -> tuple[Path, dict]:
        ds = self._make_dataset(root)
        (ds / "ground_truth_summary.csv").write_bytes(FULL_SUMMARY_LF)
        prov = self._make_provenance(ds)
        if with_provenance:
            (ds / PROVENANCE_FILENAME).write_text(json.dumps(prov, indent=2), encoding="utf-8")
        return ds, prov


class TestStrictJsonLoading(_FixtureMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.prov = self._make_provenance(self._make_dataset(self.root))
        self.text = json.dumps(self.prov, indent=2)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_text_parses(self) -> None:
        self.assertEqual(parse_provenance_json(self.text), self.prov)

    def test_duplicate_top_level_key_rejected(self) -> None:
        text = self.text.replace('"dataset_id": "fixture"', '"dataset_id": "x", "dataset_id": "fixture"', 1)
        with self.assertRaisesRegex(ProvenanceError, "Duplicate JSON object key 'dataset_id'"):
            parse_provenance_json(text)

    def test_duplicate_nested_keys_rejected(self) -> None:
        digest = self.prov["files"]["manifest.json"]["sha256_canonical"]
        nested = self.text.replace(
            f'"sha256_canonical": "{digest}"',
            f'"sha256_canonical": "{"0" * 64}", "sha256_canonical": "{digest}"',
            1,
        )
        with self.assertRaisesRegex(ProvenanceError, "Duplicate JSON object key 'sha256_canonical'"):
            parse_provenance_json(nested)
        entry = json.dumps(self.prov["files"]["manifest.json"])
        dup_file = self.text.replace('"files": {', f'"files": {{"manifest.json": {entry}, ', 1)
        with self.assertRaisesRegex(ProvenanceError, "Duplicate JSON object key 'manifest.json'"):
            parse_provenance_json(dup_file)

    def test_load_provenance_rejects_duplicates_and_bad_utf8(self) -> None:
        path = self.root / "dup.json"
        path.write_text(
            self.text.replace('"dataset_version": "v1"', '"dataset_version": "v1", "dataset_version": "v2"', 1),
            encoding="utf-8",
        )
        with self.assertRaises(ProvenanceError):
            load_provenance(path)
        bad = self.root / "bad_utf8.json"
        bad.write_bytes(b'{"schema_version": "\xff"}')
        with self.assertRaisesRegex(ProvenanceError, "UTF-8"):
            load_provenance(bad)


class TestSafeNamesAndTypes(_FixtureMixin, unittest.TestCase):
    UNSAFE = [
        " trajectories.csv", "trajectories.csv ", "trajectories.csv.", "tab\tname.csv",
        "a\x00b.csv", "line\nbreak.csv", "del\x7f.csv", "NUL", "nul.txt", "CON .csv",
        "Com1.json", "LPT9", "COM¹.csv", "CONIN$", "aux.tar.gz", "../x.csv", "..\\x.csv",
        "a/b.csv", "C:x.csv", "file.csv:stream", "a*b.csv", "a?b.csv", 'a"b.csv', "a<b.csv",
        "a|b.csv", ".", "..", "",
    ]
    SAFE = [
        "trajectories.csv", "ground_truth.json", "ground_truth_summary.csv", "manifest.json",
        ".hidden", "CONFIG.json", "console.csv", "COM10.csv", "nul_data.csv", "data v1.csv",
        "LPT.csv", "a.b.c.json",
    ]

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.prov = self._make_provenance(self._make_dataset(self.root))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_unsafe_names_rejected(self) -> None:
        for name in self.UNSAFE:
            self.assertIsNotNone(unsafe_name_reason(name), msg=repr(name))
            record = copy.deepcopy(self.prov)
            record["files"][name] = copy.deepcopy(record["files"]["manifest.json"])
            with self.assertRaises(ProvenanceError, msg=repr(name)):
                validate_provenance_record(record)
        self.assertIsNotNone(unsafe_name_reason(None))

    def test_valid_names_accepted(self) -> None:
        for name in self.SAFE:
            self.assertIsNone(unsafe_name_reason(name), msg=repr(name))

    def test_case_only_alias_rejected(self) -> None:
        record = copy.deepcopy(self.prov)
        record["files"]["Trajectories.csv"] = copy.deepcopy(record["files"]["trajectories.csv"])
        with self.assertRaisesRegex(ProvenanceError, "differ only by case"):
            validate_provenance_record(record)

    def test_field_types_validated(self) -> None:
        name = "trajectories.csv"
        mutations = [
            lambda r: r.__setitem__("dataset_id", 123),
            lambda r: r.__setitem__("dataset_id", ""),
            lambda r: r.__setitem__("dataset_version", None),
            lambda r: r["files"][name].__setitem__("format", 42),
            lambda r: r["files"][name].__setitem__("format", "xml"),
            lambda r: r["files"][name].__setitem__("id_column", 5),
            lambda r: r["files"][name].__setitem__("columns", []),
            lambda r: r["files"][name].__setitem__("columns", ["x", "x"]),
            lambda r: r["files"][name].__setitem__("columns", ["x", ""]),
            lambda r: r["files"][name].pop("id_column"),
            lambda r: r["files"]["ground_truth.json"].pop("json_records_key"),
            lambda r: r["files"]["ground_truth.json"].__setitem__("json_records_key", ""),
        ]
        for idx, mutate in enumerate(mutations):
            record = copy.deepcopy(self.prov)
            mutate(record)
            with self.assertRaises(ProvenanceError, msg=f"mutation {idx}"):
                validate_provenance_record(record)


class TestStrictDirectoryVerification(_FullSchemaMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ds, self.prov = self._make_full_dataset(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _failed(self, report) -> set[tuple[str, str]]:
        return {(c.file, c.check) for c in report.failures}

    def test_clean_directory_with_provenance_sidecar_passes(self) -> None:
        report = verify_dataset(self.ds, self.prov)
        self.assertTrue(report.passed, msg=report.failures)
        self.assertEqual(report.unlisted_files, ())
        self.assertEqual(report.ignored_metadata_files, ())

    def test_extra_file_fails(self) -> None:
        (self.ds / "true_positions.csv").write_bytes(b"track_id,x_true\n1,0.0\n")
        report = verify_dataset(self.ds, self.prov)
        self.assertEqual(self._failed(report), {("true_positions.csv", "unlisted_entry")})
        self.assertEqual(report.unlisted_files, ("true_positions.csv",))

    def test_extra_subdirectory_fails(self) -> None:
        (self.ds / "nested").mkdir()
        (self.ds / "nested" / "extra.csv").write_bytes(b"a\n1\n")
        report = verify_dataset(self.ds, self.prov)
        self.assertEqual(self._failed(report), {("nested", "unlisted_entry")})
        detail = next(c.detail for c in report.failures)
        self.assertEqual(detail, "unlisted subdirectory")
        with self.assertRaisesRegex(ProvenanceError, "subdirectory"):
            hash_dataset_files(self.ds)

    def test_empty_subdirectory_fails(self) -> None:
        (self.ds / "empty_dir").mkdir()
        self.assertIn(("empty_dir", "unlisted_entry"), self._failed(verify_dataset(self.ds, self.prov)))

    def test_os_metadata_reported_not_failed(self) -> None:
        (self.ds / "Thumbs.db").write_bytes(b"\x00\x01")
        (self.ds / ".DS_Store").write_bytes(b"\x00")
        report = verify_dataset(self.ds, self.prov)
        self.assertTrue(report.passed, msg=report.failures)
        self.assertEqual(report.ignored_metadata_files, (".DS_Store", "Thumbs.db"))
        self.assertNotIn("Thumbs.db", hash_dataset_files(self.ds))

    def test_os_metadata_name_as_directory_fails(self) -> None:
        (self.ds / "desktop.ini").mkdir()
        self.assertIn(
            ("desktop.ini", "unlisted_entry"), self._failed(verify_dataset(self.ds, self.prov))
        )

    def test_canonical_bytes_mismatch_only(self) -> None:
        record = copy.deepcopy(self.prov)
        record["files"]["manifest.json"]["canonical_bytes"] += 1
        self.assertEqual(
            self._failed(verify_dataset(self.ds, record)), {("manifest.json", "canonical_bytes")}
        )

    def test_num_distinct_ids_mismatch(self) -> None:
        record = copy.deepcopy(self.prov)
        record["files"]["trajectories.csv"]["num_distinct_ids"] = 99
        self.assertEqual(
            self._failed(verify_dataset(self.ds, record)),
            {("trajectories.csv", "num_distinct_ids")},
        )

    def test_invalid_utf8_csv_reported(self) -> None:
        (self.ds / "trajectories.csv").write_bytes(b"track_id,frame,x,y,time\n\xff,0,0,0,0\n")
        failed = self._failed(
            verify_dataset(
                self.ds,
                self.prov,
                expected_columns={"trajectories.csv": ("track_id", "frame", "x", "y", "time")},
            )
        )
        self.assertIn(("trajectories.csv", "csv_parse"), failed)
        self.assertIn(("trajectories.csv", "sha256_canonical"), failed)
        with self.assertRaises(UnicodeDecodeError):
            summarize_csv(self.ds / "trajectories.csv", id_column="track_id")

    def test_case_variant_name_does_not_alias(self) -> None:
        record = copy.deepcopy(self.prov)
        record["files"]["MANIFEST.JSON"] = record["files"].pop("manifest.json")
        report = verify_dataset(self.ds, record)
        failed = self._failed(report)
        self.assertIn(("MANIFEST.JSON", "exists"), failed)  # exact listing match required
        self.assertIn(("manifest.json", "unlisted_entry"), failed)

    def test_traversal_name_rejected_before_any_read(self) -> None:
        record = copy.deepcopy(self.prov)
        record["files"]["..\\manifest.json"] = record["files"].pop("manifest.json")
        with self.assertRaises(ProvenanceError):
            verify_dataset(self.ds, record)

    def _symlink_or_skip(self, target: Path, link: Path, *, is_dir: bool = False) -> None:
        try:
            os.symlink(target, link, target_is_directory=is_dir)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"Cannot create symlinks on this platform/account: {exc}")

    def test_listed_file_replaced_by_symlink_rejected(self) -> None:
        outside = self.root / "outside_manifest.json"
        outside.write_bytes(MANIFEST_LF)  # identical content outside the dataset
        (self.ds / "manifest.json").unlink()
        self._symlink_or_skip(outside, self.ds / "manifest.json")
        report = verify_dataset(self.ds, self.prov)
        check = next(c for c in report.failures if c.file == "manifest.json")
        self.assertEqual(check.check, "exists")
        self.assertIn("symlink", check.detail)
        with self.assertRaisesRegex(ProvenanceError, "symlink"):
            hash_dataset_files(self.ds)

    def test_unlisted_symlink_rejected(self) -> None:
        outside = self.root / "outside.txt"
        outside.write_bytes(b"x")
        self._symlink_or_skip(outside, self.ds / "link.txt")
        report = verify_dataset(self.ds, self.prov)
        self.assertIn(("link.txt", "unlisted_entry"), self._failed(report))

    def test_unlisted_junction_rejected(self) -> None:
        try:
            import _winapi  # type: ignore[import-not-found]
        except ImportError:
            self.skipTest("Junctions are Windows-only.")
        target = self.root / "junction_target"
        target.mkdir()
        try:
            _winapi.CreateJunction(str(target), str(self.ds / "junction"))
        except OSError as exc:
            self.skipTest(f"Cannot create junction: {exc}")
        try:
            failures = [c for c in verify_dataset(self.ds, self.prov).failures]
            self.assertEqual([(c.file, c.check) for c in failures], [("junction", "unlisted_entry")])
            self.assertIn("junction", failures[0].detail)
            with self.assertRaisesRegex(ProvenanceError, "junction"):
                hash_dataset_files(self.ds)
        finally:
            os.rmdir(self.ds / "junction")  # removes the junction only, not its target


class TestCommandLineFullSchema(_FullSchemaMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ds, self.prov = self._make_full_dataset(self.root)
        self.cli = _load_cli_module()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_verify_passes_with_exit_code_zero_and_is_read_only(self) -> None:
        before = _snapshot(self.ds)
        code, out, err = self._run(["verify", "--dataset", str(self.ds)])
        self.assertEqual(code, 0, msg=out + err)
        self.assertIn("Result: PASSED", out)
        self.assertEqual(before, _snapshot(self.ds))

    def test_verify_fails_on_extra_entries(self) -> None:
        (self.ds / "extra.csv").write_bytes(b"a\n")
        code, out, _ = self._run(["verify", "--dataset", str(self.ds)])
        self.assertEqual(code, 1)
        self.assertIn("unlisted_entry", out)

    def test_verify_duplicate_keys_exit_two(self) -> None:
        text = (self.ds / PROVENANCE_FILENAME).read_text(encoding="utf-8")
        (self.ds / PROVENANCE_FILENAME).write_text(
            text.replace('"dataset_id": "fixture"', '"dataset_id": "fixture", "dataset_id": "y"', 1),
            encoding="utf-8",
        )
        code, _, err = self._run(["verify", "--dataset", str(self.ds)])
        self.assertEqual(code, 2)
        self.assertIn("Duplicate JSON object key", err)

    def test_hash_rejects_subdirectory(self) -> None:
        (self.ds / "sub").mkdir()
        code, _, err = self._run(["hash", "--dataset", str(self.ds)])
        self.assertEqual(code, 2)
        self.assertIn("subdirectory", err)

    def test_hash_notes_os_metadata(self) -> None:
        (self.ds / "Thumbs.db").write_bytes(b"\x00")
        code, out, err = self._run(["hash", "--dataset", str(self.ds)])
        self.assertEqual(code, 0)
        self.assertNotIn("Thumbs.db", json.loads(out))
        self.assertIn("Thumbs.db", err)


if __name__ == "__main__":
    unittest.main()
