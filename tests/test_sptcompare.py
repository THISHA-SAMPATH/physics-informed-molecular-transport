import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import sptcompare as sc
from sptcompare import cli, report


def tracks(rng, n=20, points=8, scale=1.0):
    p = np.cumsum(rng.normal(0, np.sqrt(scale / 2), (n, points, 2)), axis=1)
    return pd.DataFrame({"track_id": np.repeat(np.arange(n), points), "frame": np.tile(np.arange(points), n), "x": p[..., 0].ravel(), "y": p[..., 1].ravel()})


def movie(name, group, value, rep="", rng=np.random.default_rng(0)):
    return sc.Movie(name, group, rep, [name], value + rng.normal(0, .3, 40))


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir, self.rng = Path(t.name), np.random.default_rng(5)

    def file(self, name, text):
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def folder(self, name, n=5, scale=1.0, names=None):
        for i in range(n):
            self.file(f"{name}/{names[i] if names else f'cell{i}'}.csv", tracks(self.rng, scale=scale * np.exp(self.rng.normal(0, .1))).to_csv(index=False))
        return self.dir / name

    def run_cli(self, *a):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main([str(x) for x in a])
        return code, out.getvalue(), err.getvalue()


class Reading(Base):
    def test_trackmate_csv_with_extra_header_rows_and_unlinked_spots(self):
        p = self.file("a.csv", "LABEL,TRACK_ID,FRAME,POSITION_X,POSITION_Y\nLabel,Track ID,Frame,X,Y\nLabel,Track ID,Frame,X,Y\n,,,(micron),(micron)\na,3,0,1.5,2\nb,3,1,1.6,2\nc,,1,9,9\n")
        d, notes = sc.read_tracks(p)
        self.assertEqual(d.values.tolist(), [["3", 0, 1.5, 2], ["3", 1, 1.6, 2]])
        self.assertIn("1 positions without a track", notes[0])

    def test_semicolon_and_decimal_comma(self):
        self.assertEqual(sc.read_tracks(self.file("a.csv", "Trajectory;Frame;x;y\n1;0;1,5;2,5\n"))[0].values.tolist(), [["1", 0, 1.5, 2.5]])

    def test_clear_errors(self):
        for text, part in (("a,b\n1,2\n", "no track column"), ("track,frame,x,y\n1,0,1,1\n1,1,oops,1\n", "line 3"), ("track,frame,x,y\n1,0.5,1,1\n", "whole numbers"),
                           ("track,frame,x,y\n1,0,inf,1\n", "infinite"), ("track,frame,x,y\n1,0,1,1\n1,0,2,2\n", "two positions"), ("", "no track column"), ("track,frame,x,y\n", "no")):
            with self.assertRaisesRegex(sc.InputError, part, msg=text):
                sc.read_tracks(self.file("a.csv", text))
        with self.assertRaisesRegex(sc.InputError, "larger than"):
            sc.read_tracks(self.file("a.csv", "x" * 5000), max_mb=.001)

    def test_columns_cannot_shift(self):
        for text in ("name,track,frame,x,y\na,b,1,0,1,1\n", "track,frame,x,y\n1,0,1,1\n1,1,2,2,9\n"):
            with self.assertRaisesRegex(sc.InputError, "more fields|not a regular table"):
                sc.read_tracks(self.file("a.csv", text))
        with self.assertRaisesRegex(sc.InputError, "several columns"):
            sc.read_tracks(self.file("a.csv", "track_id,trajectory,frame,x,y\n1,9,0,1,1\n"))

    def test_minus_one_means_no_track(self):
        d, notes = sc.read_tracks(self.file("a.csv", "trajectory,frame,x,y\n-1,0,1,1\n-1,1,3,3\n5,0,1,1\n5,1,2,1\n"))
        self.assertEqual(set(d.track), {"5"})
        self.assertIn("2 positions without a track", notes[0])

    def test_header_spelling_units_and_old_mac_lines(self):
        self.assertEqual(sc.read_tracks(self.file("a.csv", "Track ID, Frame ,X (um),Y (um)\r1,0,1,1\r1,1,2,2\r"))[0].shape, (2, 4))
        with self.assertRaisesRegex(sc.InputError, "different units"):
            sc.read_tracks(self.file("a.csv", "track,frame,x_um,y_nm\n1,0,1,1\n"))
        for g, unit in (("um", "x_um,y_um"), ("nm", "x [nm],y [nm]")):
            for i in range(2):
                self.file(f"{g}/{i}.csv", f"track_id,frame,{unit}\n" + tracks(self.rng).to_csv(index=False, header=False))
        with self.assertRaisesRegex(ValueError, "different length units"):
            sc.compare(sc.load_folder(self.dir / "um")[0] + sc.load_folder(self.dir / "nm")[0])

    def test_missing_positions_in_the_middle_are_not_hidden(self):
        with self.assertRaisesRegex(sc.InputError, "line 4"):
            sc.read_tracks(self.file("a.csv", "track,frame,x,y\n1,0,1,1\n1,1,1,1\n1,2,,\n"))

    def test_both_trackmate_xml_formats(self):
        full = ('<TrackMate><Model><AllSpots>' + "".join(f'<Spot ID="{i}" FRAME="{i}" POSITION_X="{i}.5" POSITION_Y="0"/>' for i in range(4)) + '</AllSpots><AllTracks><Track TRACK_ID="0"><Edge SPOT_SOURCE_ID="0" SPOT_TARGET_ID="1"/></Track>'
                '<Track TRACK_ID="1"><Edge SPOT_SOURCE_ID="2" SPOT_TARGET_ID="3"/></Track></AllTracks><FilteredTracks><TrackID TRACK_ID="1"/></FilteredTracks></Model></TrackMate>')
        self.assertEqual(sc.read_tracks(self.file("a.xml", full))[0].values.tolist(), [["1", 2, 2.5, 0], ["1", 3, 3.5, 0]])
        simple = '<Tracks><particle nSpots="2"><detection t="0" x="1" y="2" z="0"/><detection t="1" x="2" y="2" z="0"/></particle></Tracks>'
        self.assertEqual(len(sc.read_tracks(self.file("b.xml", simple))[0]), 2)

    def test_xml_entities_are_refused(self):
        bomb = '<!DOCTYPE a [<!ENTITY b "x"><!ENTITY c "&b;&b;">]><Tracks>&c;</Tracks>'
        with self.assertRaisesRegex(sc.InputError, "refused"):
            sc.read_tracks(self.file("a.xml", bomb))
        with self.assertRaisesRegex(sc.InputError, "not a readable"):
            sc.read_tracks(self.file("a.xml", "<a><b></a>"))

    def test_pieces_and_copies_of_one_movie_are_stopped(self):
        with self.assertRaisesRegex(sc.InputError, "pieces of one movie"):
            sc.load_folder(self.folder("p", 2, names=["cell1_crop1", "cell1_crop2"]))
        f = self.folder("q", 1)
        self.file("q/copy_of.csv", (f / "cell0.csv").read_text())
        with self.assertRaisesRegex(sc.InputError, "same tracks"):
            sc.load_folder(f)

    def test_manifest_joins_pieces_into_one_movie(self):
        self.folder("d", 3)
        m = self.file("m.csv", "file,group,cell,replicate\nd/cell0.csv,a,one,1\nd/cell1.csv,a,one,1\nd/cell2.csv,a,two,1\n")
        movies, _ = sc.load_manifest(m)
        self.assertEqual([(x.name, len(x.values)) for x in movies], [("one", 40), ("two", 20)])


    def test_frame_time_and_unit_are_read_and_must_agree(self):
        def xml(name, dt, unit="micron", time_unit="sec"):
            t = tracks(self.rng, 12)
            t = "".join("<particle>" + "".join(f'<detection t="{f}" x="{x}" y="{y}"/>' for f, x, y in g[["frame", "x", "y"]].itertuples(index=False)) + "</particle>" for _, g in t.groupby("track_id"))
            self.file(name, f'<Tracks frameInterval="{dt}" timeUnits="{time_unit}" spaceUnits="{unit}">{t}</Tracks>')
        for i in range(2):
            xml(f"a/{i}.xml", .05); xml(f"same/{i}.xml", 50, "\u00b5m", "ms"); xml(f"slow/{i}.xml", .5); xml(f"px/{i}.xml", .05, "pixel"); xml(f"raw/{i}.xml", 1, "micron", "frame")
        a = sc.load_folder(self.dir / "a")[0]
        self.assertEqual((a[0].frame_time, a[0].unit), (.05, "micron"))
        known = lambda g: not any("frame time is not known" in w for w in sc.compare(a + sc.load_folder(self.dir / g)[0]).warnings)  # noqa: E731
        self.assertTrue(known("same"))
        self.assertFalse(known("raw"))
        for g, part in (("slow", "different frame times"), ("px", "different length units")):
            with self.assertRaisesRegex(ValueError, part):
                sc.compare(a + sc.load_folder(self.dir / g)[0])

    def test_manifest_frame_time(self):
        self.folder("d", 2)
        self.assertEqual([m.frame_time for m in sc.load_manifest(self.file("m.csv", "file,group,frame_time\nd/cell0.csv,a,0.05\nd/cell1.csv,a,\n"))[0]], [.05, None])
        with self.assertRaisesRegex(sc.InputError, "frame_time must be"):
            sc.load_manifest(self.file("m.csv", "file,group,frame_time\nd/cell0.csv,a,fast\n"))


class Statistics(Base):
    def test_value_ignores_gaps(self):
        d = pd.DataFrame({"track": 1, "frame": [0, 1, 2, 3, 4, 9], "x": [0, 1, 2, 3, 4, 100.], "y": 0.})
        self.assertAlmostEqual(sc.summarize([d], "a").mean, 0)

    def test_agrees_with_welch_on_movie_means(self):
        ms = [movie(f"a{i}", "a", self.rng.normal(0, .2)) for i in range(5)] + [movie(f"b{i}", "b", self.rng.normal(.4, .2)) for i in range(7)]
        a, b = ([m.mean for m in ms if m.group == g] for g in "ab")
        c = sc.compare(ms)
        self.assertAlmostEqual(c.p, stats.ttest_ind(a, b, equal_var=False).pvalue)
        self.assertAlmostEqual(np.log(c.ratio), np.mean(b) - np.mean(a))
        self.assertLess(c.low, c.ratio)
        self.assertEqual(c.different, not c.low <= 1 <= c.high)

    def test_false_alarms_and_coverage(self):
        false_movie = false_track = covered = 0
        n = 600
        for _ in range(n):
            ms = [sc.Movie(f"{g}{i}", g, "", [], self.rng.normal(0, .3) + s + self.rng.normal(0, .5, 60)) for g, s in (("a", 0), ("b", 0)) for i in range(5)]
            a, b = ([m for m in ms if m.group == g] for g in "ab")
            r = stats.ttest_ind([m.mean for m in b], [m.mean for m in a], equal_var=False)
            false_movie += r.pvalue < .05
            covered += r.confidence_interval().low <= 0 <= r.confidence_interval().high
            false_track += stats.ttest_ind(np.concatenate([m.values for m in a]), np.concatenate([m.values for m in b])).pvalue < .05
        self.assertLess(false_movie / n, .08)
        self.assertGreater(covered / n, .92)
        self.assertGreater(false_track / n, .3)

    def test_planning_matches_simulation(self):
        k = sc.movies_needed(.25, 1.5)
        x, y = self.rng.normal(0, .25, (6000, k)), self.rng.normal(np.log(1.5), .25, (6000, k))
        found = (stats.ttest_ind(x, y, axis=1).pvalue < .05).mean()
        self.assertGreater(found, .78)
        self.assertLess(sc.power(.25, k - 1, 1.5), .8)
        self.assertEqual([sc.movies_needed(.21, r) for r in (1.25, 1.5, 2)], [15, 6, 3])

    def test_too_few_movies_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "at least two usable movies"):
            sc.compare([movie("a", "a", 0), movie("b", "b", 0), movie("c", "b", 0)])

    def test_day_shift_is_flagged_and_pairing_used(self):
        ms = [movie(f"{g}{r}{i}", g, .5 * r + .3 * (g == "b"), str(r)) for g in "ab" for r in range(4) for i in range(3)]
        c = sc.compare(ms)
        self.assertTrue(c.replicate_result["paired"])
        self.assertLess(c.replicate_result["p"], .05)
        c = sc.compare([movie(f"{g}{i}", g, 0, g) for g in "ab" for i in range(4)])
        self.assertTrue(any("No replicate contains both groups" in w for w in c.warnings))

    def test_extreme_values_give_messages(self):
        with self.assertRaisesRegex(ValueError, "same value"):
            sc.compare([sc.Movie(str(i), g, "", [], np.ones(5)) for g in "ab" for i in range(3)])
        c = sc.compare([movie(f"{g}{i}", g, v) for g in "ab" for i, v in enumerate((0, 0, 900))])
        self.assertIn("over a million", report.html([movie("m", "a", 0), movie("n", "b", 0)], c, [], "0", 5))
        for bad in ((0, 3, 1.5), (.2, 1, 1.5), (.2, 3, 0)):
            with self.assertRaises(ValueError):
                sc.power(*bad)

    def test_no_difference_is_not_called_equal(self):
        c = sc.compare([movie(f"{g}{i}", g, v) for g in "ab" for i, v in enumerate((-.3, 0, .3))])
        self.assertIn("does not show that the groups are equal", c.verdict)


class CommandLine(Base):
    def test_demo_compare_plan(self):
        self.assertEqual(self.run_cli("demo", self.dir / "demo")[0], 0)
        a, b, out = self.dir / "demo/control", self.dir / "demo/treated", self.dir / "out"
        code, text, err = self.run_cli("compare", a, b, "--out", out)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("The groups differ", text)
        self.assertEqual(len(pd.read_csv(out / "movies.csv")), 16)
        self.assertEqual(self.run_cli("compare", a, b, "--out", out)[0], 2)  # keeps the earlier report
        self.assertEqual(self.run_cli("compare", a, b, "--out", out, "--force")[0], 0)
        self.assertIn("careful plan", self.run_cli("plan", a, "--change", "1.5")[1])

    def test_errors_are_messages_not_tracebacks(self):
        a = self.folder("a")
        for args in (("compare", a), ("compare", a, a), ("compare", a, self.dir / "none"), ("plan", a, "--change", "1"), ("plan", a, "--change", "nan"), ("compare", "--manifest", self.dir / "x.csv")):
            code, _, err = self.run_cli(*args)
            self.assertEqual(code, 2, args)
            self.assertTrue(err.startswith("sptcompare: "), err)

    def test_japanese_names(self):
        ms = [movie(n, g, v) for g in ("\u7d30\u80de", "\u5bfe\u7167") for n, v in (("a", 0), ("b", .1))]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertIn("\u7d30\u80de", report.html(ms, sc.compare(ms), [], "0", 5))

    def test_names_cannot_inject_html_or_formulas(self):
        ms = [movie(n, g, v) for g in ("<script>alert(1)</script>", "$x_{$") for n, v in (("=cmd()", 0), ("b", .1), ("c", .2))]
        h = report.html(ms, sc.compare(ms), ["<img src=x>"], "0", 5)
        self.assertNotIn("<script", h)
        self.assertNotIn("<img src=x", h)
        self.assertTrue(report.table(ms).movie[0].startswith("'="))


if __name__ == "__main__":
    unittest.main()
