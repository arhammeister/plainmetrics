"""Input handling and helpful errors for the 0.4.0 group tests."""

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import _groupdata as gd


def test_samples_from_every_shape():
    df = pd.DataFrame({"y": [1, 2, 3, 4, 5, 6, np.nan], "g": list("aabbccc")})
    names, s = gd.samples_from((), df, "y", "g")
    assert names == ["a", "b", "c"] and [x.size for x in s] == [2, 2, 2]
    names, _ = gd.samples_from(({"x": [1, 2], "z": [3, 4]},))
    assert names == ["x", "z"]
    names, _ = gd.samples_from(([[1, 2], [3, 4]],))
    assert names == ["group 1", "group 2"]
    names, _ = gd.samples_from((pd.Series([1, 2], name="u"), pd.Series([3, 4], name="v")))
    assert names == ["u", "v"]
    names, _ = gd.samples_from((pd.Series([1, 2], name="u"), pd.Series([3, 4], name="u")))
    assert names == ["group 1", "group 2"]
    cat = df.assign(g=pd.Categorical(df.g, categories=list("cab")))
    assert gd.samples_from((), cat, "y", "g")[0] == ["c", "a", "b"]


def test_input_errors():
    df = pd.DataFrame({"y": [1, 2, 3, 4], "g": list("aabb")})
    with pytest.raises(ValueError, match="name the outcome"):
        gd.samples_from((df,))
    with pytest.raises(KeyError, match="not in the data"):
        gd.samples_from((), df, "nope", "g")
    with pytest.raises(TypeError, match="numbers"):
        gd.clean(["a", "b"])
    with pytest.raises(ValueError, match="at least 3"):
        gd.clean([1, 2], minimum=3)
    with pytest.raises(ValueError, match="at least 2 groups"):
        gd.need_groups([np.ones(3)], 2, None, "Test")
    with pytest.raises(ValueError, match="exactly 2"):
        gd.need_groups([np.ones(3)] * 3, 2, 2, "Test")
    with pytest.raises(ValueError, match="conf_level"):
        gd.check_conf(1.5)
    assert gd.check_alternative("two.sided") == "two-sided"


def test_paired_and_blocks_inputs():
    df = pd.DataFrame({"pre": [1, 2, 3, np.nan], "post": [2, 3, 5, 1]})
    a, b, names = gd.paired_from(None, data=df, before="pre", after="post")
    assert a.size == 3 and names == ["pre", "post"]
    with pytest.raises(ValueError, match="name the two columns"):
        gd.paired_from(df)
    with pytest.raises(ValueError, match="two measurements"):
        gd.paired_from([1, 2])
    with pytest.raises(ValueError, match="at least 2 complete"):
        gd.paired_from([1, np.nan], [2, 3])
    long = pd.DataFrame({"s": [1, 1, 2, 2, 3, 3], "c": list("ababab"), "v": [1, 2, 2, 3, 3, 5]})
    m, conds, subj = gd.blocks_from(long, "v", "c", "s")
    assert m.shape == (3, 2) and conds == ["a", "b"]
    with pytest.raises(ValueError, match="within="):
        gd.blocks_from(long, "v")
    with pytest.raises(KeyError):
        gd.blocks_from(long, "v", "zz", "s")
    with pytest.raises(ValueError, match="more than one value"):
        gd.blocks_from(pd.concat([long, long]), "v", "c", "s")
    m2, conds2, _ = gd.blocks_from(np.array([[1, 2, 3], [2, 3, 4]]))
    assert conds2[0] == "condition 1"
    with pytest.raises(ValueError, match="2 conditions"):
        gd.blocks_from(np.array([[1], [2]]))
    with pytest.raises(ValueError, match="complete subjects"):
        gd.blocks_from(np.array([[1, 2]]))
    m3, _, _ = gd.blocks_from(pd.DataFrame({"a": [1, np.nan, 3], "b": [2, 3, 4]}), allow_missing=True)
    assert m3.shape == (3, 2)


def test_more_error_paths():
    with pytest.raises(ValueError, match="2 x k"):
        pm.cochran_armitage(np.array([[1, 2, 3], [3, 2, 1], [1, 1, 1]]))
    assert pm.cochran_armitage(np.array([[5, 10], [7, 8], [9, 6]])).p_value < 1
    with pytest.raises(ValueError, match="scores"):
        pm.cochran_armitage(np.array([[1, 2, 3], [3, 2, 1]]), scores=[1, 2])
    with pytest.raises(ValueError, match="2 x 2"):
        pm.mcnemar(np.array([[1, 2, 3], [3, 2, 1], [1, 1, 1]]))
    with pytest.raises(ValueError, match="square"):
        pm.bowker(np.array([[1, 2, 3], [3, 2, 1]]))
    with pytest.raises(ValueError, match="nothing to test"):
        pm.bowker(np.eye(3) * 5)
    with pytest.raises(ValueError, match="2 rows"):
        pm.chi_square([[1, 2, 3]])
    with pytest.raises(ValueError, match="empty"):
        pm.chi_square([[0, 0], [0, 0]])
    with pytest.raises(ValueError, match="2-D"):
        pm.chi_square([1, 2, 3])
    with pytest.raises(ValueError, match="expected"):
        pm.chi_square_gof([1, 2], expected=[1])
    with pytest.raises(ValueError, match="not both"):
        pm.chi_square_gof([1, 2], expected=[1, 1], probs=[0.5, 0.5])
    assert pm.chi_square_gof([10, 20], expected=[1, 2]).p_value == pytest.approx(1.0)
    with pytest.raises(ValueError, match="same length"):
        pm.spearman([1, 2, 3, 4], [1, 2, 3])
    with pytest.raises(ValueError, match="at least 4"):
        pm.kendall([1, 2, 3], [1, 2, 3])
    with pytest.raises(ValueError, match="variant"):
        pm.kendall([1, 2, 3, 4], [1, 2, 3, 4], variant="a")
    with pytest.raises(ValueError, match="one side"):
        pm.runs_test([1, 1, 1, 2, 2], cutoff=5)
    with pytest.raises(ValueError, match="ties between"):
        pm.wald_wolfowitz([1, 2, 3], [3, 4, 5])
    with pytest.raises(ValueError, match="nothing to count"):
        pm.sign_test([1, 1, 1], mu=1)
    with pytest.raises(ValueError, match="nothing to count"):
        pm.cox_stuart([1, 1, 1, 1])
    with pytest.raises(ValueError, match="all tied|Every pair"):
        pm.goodman_kruskal_gamma([1, 1, 1, 1], [2, 2, 2, 2])
    with pytest.raises(ValueError, match="method"):
        pm.bootstrap_ci([1, 2, 3], method="jack")
    with pytest.raises(ValueError, match="statistic"):
        pm.bootstrap_ci([1, 2, 3], statistic="mode")
    assert pm.runs_test([1, 5, 2, 6, 3, 7, 4, 8], cutoff="mean").details["cutoff"] == 4.5
    assert pm.runs_test([1, 5, 2, 6, 3, 7, 4, 8], cutoff=4.5, alternative="greater").p_value < 0.5
    assert pm.mann_kendall([3, 2, 4, 5, 7, 6, 9], alternative="greater").p_value < 0.05
    assert pm.mann_kendall([9, 7, 8, 5, 4, 3], alternative="less").p_value < 0.05
    assert pm.cox_stuart([1, 2, 3, 4, 5, 6, 7, 8], alternative="greater").p_value == pytest.approx(0.0625)
    assert pm.ks_test([0.1, 0.4, 0.5, 0.9, 0.3], dist="uniform", method="exact").p_value > 0.05
    assert pm.cramer_von_mises([0.1, 0.4, 0.5, 0.9, 0.3], dist="uniform").p_value > 0.05
    with pytest.raises(ValueError):
        pm.cramer_von_mises([1, 2, 3], dist="nope")
    assert pm.mood_scale([1, 2, 3, 4, 5], [0, 3, 6, 9, 12], alternative="less").p_value < 0.5
    paired = pm.bootstrap_ci([1, 2, 3, 4, 5], [0.5, 2.5, 2, 3, 4], paired=True, n_resamples=500)
    assert "change" in paired.checks


def test_cramer_von_mises_routes_to_the_right_test():
    """pm.cramer_von_mises picks the normality, one-sample or two-sample version."""
    import numpy as np

    from plainmetrics import nonparametric, normality_more

    rng = np.random.default_rng(3)
    a, b = rng.normal(size=40), rng.normal(1, size=40)
    assert pm.cramer_von_mises(a).p_value == normality_more.cramer_von_mises(a).p_value
    assert pm.cramer_von_mises(a, b).key == "cvm_two"
    assert pm.cramer_von_mises(a, dist="norm").key == "cvm_one"
    assert (
        pm.cramer_von_mises(a, params=(0, 1)).p_value
        == nonparametric.cramer_von_mises(a, params=(0, 1)).p_value
    )
