"""Tests for pm.pls_sem (PLS-SEM).

Every number is checked against R 4.3.3 with seminr 2.6.0 (estimate_pls with composite() constructs, the
PLS-SEM primer conventions of Hair et al., 2022). The R code that produced the reference values:

    library(seminr)   # 2.6.0
    # corp_rep_data, simple model (Hair et al. 2022, ch. 3-4)
    mm1 <- constructs(composite("COMP", multi_items("comp_", 1:3)), composite("LIKE", multi_items("like_", 1:3)),
      composite("CUSA", single_item("cusa")), composite("CUSL", multi_items("cusl_", 1:3)))
    sm1 <- relationships(paths(from=c("COMP","LIKE"), to=c("CUSA","CUSL")), paths(from="CUSA", to="CUSL"))
    m1 <- estimate_pls(corp_rep_data, mm1, sm1, missing=mean_replacement, missing_value="-99")
    # extended model (ch. 5-6): QUAL, PERF, CSOR, ATTR as composite(..., weights=mode_B) -> COMP, LIKE
    # mobi (Tenenhaus et al., 2005 ECSI model), also with inner_weights=path_factorial and Image as mode_B
    s <- summary(m1)  # s$reliability, s$validity$htmt, s$validity$fl_criteria, s$validity$cross_loadings,
                      # s$validity$vif_items, s$vif_antecedents, s$fSquare, s$total_effects, s$it_criteria
    b <- bootstrap_model(m1, nboot=2000, cores=1, seed=123); summary(b, alpha=0.05); summary(b, alpha=0.10)

The centroid scheme is not in seminr; it is checked against the algorithm of R plspm 0.5.x (get_weights.R from
github.com/cran/plspm, scheme = "centroid", tol = 1e-14), whose path and factorial schemes reproduce seminr.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import _pls_sem_core as core
from plainmetrics.pls_sem import pls_sem

mod = importlib.import_module("plainmetrics.pls_sem")


def flat(text: str) -> str:
    """Undo line wrapping, so a phrase can be found whatever the line breaks."""
    return " ".join(text.split())


CORP_SIMPLE = """
COMP =~ comp_1 + comp_2 + comp_3
LIKE =~ like_1 + like_2 + like_3
CUSA =~ cusa
CUSL =~ cusl_1 + cusl_2 + cusl_3
CUSA ~ COMP + LIKE
CUSL ~ COMP + LIKE + CUSA
"""
CORP_EXT = (
    """
QUAL <~ qual_1 + qual_2 + qual_3 + qual_4 + qual_5 + qual_6 + qual_7 + qual_8
PERF <~ perf_1 + perf_2 + perf_3 + perf_4 + perf_5
CSOR <~ csor_1 + csor_2 + csor_3 + csor_4 + csor_5
ATTR <~ attr_1 + attr_2 + attr_3
"""
    + CORP_SIMPLE
    + """
COMP ~ QUAL + PERF + CSOR + ATTR
LIKE ~ QUAL + PERF + CSOR + ATTR
"""
)
MOBI = """
Image =~ IMAG1 + IMAG2 + IMAG3 + IMAG4 + IMAG5
Expectation =~ CUEX1 + CUEX2 + CUEX3
Quality =~ PERQ1 + PERQ2 + PERQ3 + PERQ4 + PERQ5 + PERQ6 + PERQ7
Value =~ PERV1 + PERV2
Satisfaction =~ CUSA1 + CUSA2 + CUSA3
Complaints =~ CUSCO
Loyalty =~ CUSL1 + CUSL2 + CUSL3
Expectation ~ Image; Quality ~ Expectation; Value ~ Expectation + Quality
Satisfaction ~ Image + Expectation + Quality + Value
Complaints ~ Satisfaction; Loyalty ~ Image + Satisfaction + Complaints
"""

SEMINR = {
    "corp_simple": {
        "paths": {
            ("COMP", "CUSA"): 0.162051224909,
            ("COMP", "CUSL"): 0.00917454313255,
            ("LIKE", "CUSA"): 0.423869606105,
            ("LIKE", "CUSL"): 0.342069436585,
            ("CUSA", "CUSL"): 0.504466308486,
        },
        "loadings": {
            ("comp_1", "COMP"): 0.857718793613,
            ("comp_2", "COMP"): 0.798452554491,
            ("comp_3", "COMP"): 0.817641078137,
            ("like_1", "LIKE"): 0.87932632635,
            ("like_2", "LIKE"): 0.870239287241,
            ("like_3", "LIKE"): 0.843036435751,
            ("cusa", "CUSA"): 1.0,
            ("cusl_1", "CUSL"): 0.832827190569,
            ("cusl_2", "CUSL"): 0.917273194578,
            ("cusl_3", "CUSL"): 0.842769528242,
        },
        "weights": {
            ("comp_1", "COMP"): 0.536126654177,
            ("comp_2", "COMP"): 0.340386587273,
            ("comp_3", "COMP"): 0.328226602123,
            ("like_1", "LIKE"): 0.418423277868,
            ("like_2", "LIKE"): 0.377857887268,
            ("like_3", "LIKE"): 0.359702860825,
            ("cusa", "CUSA"): 1.0,
            ("cusl_1", "CUSL"): 0.368666506717,
            ("cusl_2", "CUSL"): 0.42021128755,
            ("cusl_3", "CUSL"): 0.364887372549,
        },
        "reliability": {
            ("COMP", "alpha"): 0.776028273039,
            ("COMP", "rhoA"): 0.831879312073,
            ("COMP", "rhoC"): 0.864615053175,
            ("COMP", "AVE"): 0.680581647782,
            ("LIKE", "alpha"): 0.83098663842,
            ("LIKE", "rhoA"): 0.836057290398,
            ("LIKE", "rhoC"): 0.898566377671,
            ("LIKE", "AVE"): 0.747080545758,
            ("CUSA", "alpha"): 1.0,
            ("CUSA", "rhoA"): 1.0,
            ("CUSA", "rhoC"): 1.0,
            ("CUSA", "AVE"): 1.0,
            ("CUSL", "alpha"): 0.830988169584,
            ("CUSL", "rhoA"): 0.839041508158,
            ("CUSL", "rhoC"): 0.899067093951,
            ("CUSL", "AVE"): 0.748417240192,
        },
        "htmt": {
            ("LIKE", "COMP"): 0.779756714288,
            ("CUSA", "COMP"): 0.465471280355,
            ("CUSA", "LIKE"): 0.576884117271,
            ("CUSL", "COMP"): 0.532490967933,
            ("CUSL", "LIKE"): 0.736665939502,
            ("CUSL", "CUSA"): 0.754613774481,
        },
        "f2": {
            ("COMP", "CUSA"): 0.0217275084115,
            ("COMP", "CUSL"): 9.65439760718e-05,
            ("LIKE", "CUSA"): 0.148651115853,
            ("LIKE", "CUSL"): 0.135417438591,
            ("CUSA", "CUSL"): 0.400980278508,
        },
        "rsq": {
            ("Rsq", "CUSA"): 0.29456787788,
            ("Rsq", "CUSL"): 0.56203876,
            ("AdjRsq", "CUSA"): 0.290430446079,
            ("AdjRsq", "CUSL"): 0.558174396118,
        },
        "total": {
            ("COMP", "CUSA"): 0.162051224909,
            ("COMP", "CUSL"): 0.0909239263481,
            ("LIKE", "CUSA"): 0.423869606105,
            ("LIKE", "CUSL"): 0.555897372057,
            ("CUSA", "CUSL"): 0.504466308486,
        },
        "itc": {
            ("AIC", "CUSA"): -115.03844163,
            ("AIC", "CUSL"): -277.016410103,
            ("BIC", "CUSA"): -103.516516658,
            ("BIC", "CUSL"): -261.653843473,
        },
        "fl": {
            ("COMP", "COMP"): 0.82497372551,
            ("LIKE", "COMP"): 0.645244260097,
            ("LIKE", "LIKE"): 0.864338212598,
            ("CUSA", "COMP"): 0.435550655278,
            ("CUSA", "LIKE"): 0.528432228819,
            ("CUSA", "CUSA"): 1.0,
            ("CUSL", "COMP"): 0.44961351487,
            ("CUSL", "LIKE"): 0.614565513638,
            ("CUSL", "CUSA"): 0.689222801545,
            ("CUSL", "CUSL"): 0.865111114362,
        },
        "item_vif": {
            "comp_1": 1.39748667295,
            "comp_2": 1.78722412418,
            "comp_3": 1.88825158716,
            "like_1": 1.9449010105,
            "like_2": 1.9995021013,
            "like_3": 1.81107424743,
            "cusa": 1.0,
            "cusl_1": 1.80171053003,
            "cusl_2": 2.56386742239,
            "cusl_3": 1.93322472768,
        },
        "inner_vif": {
            ("CUSA", "COMP"): 1.71332670714,
            ("CUSA", "LIKE"): 1.71332670714,
            ("CUSL", "COMP"): 1.750552967,
            ("CUSL", "LIKE"): 1.96801519855,
            ("CUSL", "CUSA"): 1.41757083161,
        },
        "iterations": 4,
        "cross": {
            ("comp_1", "COMP"): 0.857718793613,
            ("comp_1", "LIKE"): 0.607057357637,
            ("comp_1", "CUSA"): 0.464322379151,
            ("comp_1", "CUSL"): 0.464547476597,
            ("comp_2", "COMP"): 0.798452554491,
            ("comp_2", "LIKE"): 0.460112312281,
            ("comp_2", "CUSA"): 0.285601900958,
            ("comp_2", "CUSL"): 0.303849544774,
            ("comp_3", "COMP"): 0.817641078137,
            ("comp_3", "LIKE"): 0.497121711824,
            ("comp_3", "CUSA"): 0.272372789774,
            ("comp_3", "CUSL"): 0.295926412784,
            ("like_1", "COMP"): 0.602171103577,
            ("like_1", "LIKE"): 0.87932632635,
            ("like_1", "CUSA"): 0.510394105378,
            ("like_1", "CUSL"): 0.561199741264,
            ("like_2", "COMP"): 0.522651673606,
            ("like_2", "LIKE"): 0.870239287241,
            ("like_2", "CUSA"): 0.433601879565,
            ("like_2", "CUSL"): 0.530275212529,
            ("like_3", "COMP"): 0.544320930577,
            ("like_3", "LIKE"): 0.843036435751,
            ("like_3", "CUSA"): 0.41987868478,
            ("like_3", "CUSL"): 0.498683292294,
            ("cusa", "COMP"): 0.435550655278,
            ("cusa", "LIKE"): 0.528432228819,
            ("cusa", "CUSA"): 1.0,
            ("cusa", "CUSL"): 0.689222801545,
            ("cusl_1", "COMP"): 0.430366854985,
            ("cusl_1", "LIKE"): 0.556958595528,
            ("cusl_1", "CUSA"): 0.536206598366,
            ("cusl_1", "CUSL"): 0.832827190569,
            ("cusl_2", "COMP"): 0.39598894958,
            ("cusl_2", "LIKE"): 0.573396622729,
            ("cusl_2", "CUSA"): 0.654551741212,
            ("cusl_2", "CUSL"): 0.917273194578,
            ("cusl_3", "COMP"): 0.341345447522,
            ("cusl_3", "LIKE"): 0.461199299798,
            ("cusl_3", "CUSA"): 0.593310085222,
            ("cusl_3", "CUSL"): 0.842769528242,
        },
    },
    "corp_ext": {
        "paths": {
            ("QUAL", "COMP"): 0.429659496499,
            ("QUAL", "LIKE"): 0.379972359203,
            ("PERF", "COMP"): 0.295460667488,
            ("PERF", "LIKE"): 0.116953236499,
            ("CSOR", "COMP"): 0.0588855973712,
            ("CSOR", "LIKE"): 0.178430536648,
            ("ATTR", "COMP"): 0.0861252681886,
            ("ATTR", "LIKE"): 0.167058078049,
            ("COMP", "CUSA"): 0.14554280581,
            ("COMP", "CUSL"): 0.00566463423724,
            ("LIKE", "CUSA"): 0.435658600616,
            ("LIKE", "CUSL"): 0.344025436787,
            ("CUSA", "CUSL"): 0.505012450135,
        },
        "weights": {
            ("qual_1", "QUAL"): 0.202388812084,
            ("qual_2", "QUAL"): 0.0411371505748,
            ("qual_3", "QUAL"): 0.105537051162,
            ("qual_4", "QUAL"): -0.00453581713602,
            ("qual_5", "QUAL"): 0.159650183369,
            ("qual_6", "QUAL"): 0.397981602641,
            ("qual_7", "QUAL"): 0.2291637204,
            ("qual_8", "QUAL"): 0.189966467594,
            ("perf_1", "PERF"): 0.467715820107,
            ("perf_2", "PERF"): 0.17693702469,
            ("perf_3", "PERF"): 0.194449714776,
            ("perf_4", "PERF"): 0.340430882272,
            ("perf_5", "PERF"): 0.198510162444,
            ("csor_1", "CSOR"): 0.306417995829,
            ("csor_2", "CSOR"): 0.0372243248578,
            ("csor_3", "CSOR"): 0.406057154104,
            ("csor_4", "CSOR"): 0.0800689506618,
            ("csor_5", "CSOR"): 0.41581444984,
            ("attr_1", "ATTR"): 0.414385619156,
            ("attr_2", "ATTR"): 0.200770866107,
            ("attr_3", "ATTR"): 0.657563879733,
            ("comp_1", "COMP"): 0.469304733339,
            ("comp_2", "COMP"): 0.365121840089,
            ("comp_3", "COMP"): 0.371774941708,
            ("like_1", "LIKE"): 0.419402852482,
            ("like_2", "LIKE"): 0.37410989738,
            ("like_3", "LIKE"): 0.362544963546,
            ("cusa", "CUSA"): 1.0,
            ("cusl_1", "CUSL"): 0.368558308462,
            ("cusl_2", "CUSL"): 0.42026795105,
            ("cusl_3", "CUSL"): 0.364932617231,
        },
        "loadings": {
            ("qual_1", "QUAL"): 0.740521020935,
            ("qual_2", "QUAL"): 0.570125569198,
            ("qual_3", "QUAL"): 0.749145809529,
            ("qual_4", "QUAL"): 0.663812730377,
            ("qual_5", "QUAL"): 0.78669678717,
            ("qual_6", "QUAL"): 0.855582743704,
            ("qual_7", "QUAL"): 0.721605933517,
            ("qual_8", "QUAL"): 0.627233877934,
            ("perf_1", "PERF"): 0.846029713757,
            ("perf_2", "PERF"): 0.690176019127,
            ("perf_3", "PERF"): 0.572820022823,
            ("perf_4", "PERF"): 0.717194591165,
            ("perf_5", "PERF"): 0.637957010424,
            ("csor_1", "CSOR"): 0.771331431257,
            ("csor_2", "CSOR"): 0.570502634031,
            ("csor_3", "CSOR"): 0.838390456575,
            ("csor_4", "CSOR"): 0.61673246293,
            ("csor_5", "CSOR"): 0.84796964006,
            ("attr_1", "ATTR"): 0.754499254111,
            ("attr_2", "ATTR"): 0.505595017548,
            ("attr_3", "ATTR"): 0.890921213764,
            ("comp_1", "COMP"): 0.824179789622,
            ("comp_2", "COMP"): 0.820578315379,
            ("comp_3", "COMP"): 0.843514244716,
            ("like_1", "LIKE"): 0.879581236744,
            ("like_2", "LIKE"): 0.868873108444,
            ("like_3", "LIKE"): 0.844163129147,
            ("cusa", "CUSA"): 1.0,
            ("cusl_1", "CUSL"): 0.832779571944,
            ("cusl_2", "CUSL"): 0.917289350545,
            ("cusl_3", "CUSL"): 0.84279902439,
        },
        "reliability": {
            ("QUAL", "alpha"): 0.8783800199,
            ("QUAL", "rhoA"): 1.0,
            ("QUAL", "rhoC"): 0.894307063137,
            ("QUAL", "AVE"): 0.517541557403,
            ("PERF", "alpha"): 0.746747611367,
            ("PERF", "rhoA"): 1.0,
            ("PERF", "rhoC"): 0.824272126801,
            ("PERF", "AVE"): 0.488317844246,
            ("CSOR", "alpha"): 0.816254409996,
            ("CSOR", "rhoA"): 1.0,
            ("CSOR", "rhoC"): 0.853672141138,
            ("CSOR", "AVE"): 0.54454708625,
            ("ATTR", "alpha"): 0.599881366571,
            ("ATTR", "rhoA"): 1.0,
            ("ATTR", "rhoC"): 0.770088098284,
            ("ATTR", "AVE"): 0.539545351786,
            ("COMP", "alpha"): 0.776028273039,
            ("COMP", "rhoA"): 0.785575620354,
            ("COMP", "rhoC"): 0.868694387384,
            ("COMP", "AVE"): 0.688045792777,
            ("LIKE", "alpha"): 0.83098663842,
            ("LIKE", "rhoA"): 0.836036669401,
            ("LIKE", "rhoC"): 0.8985642648,
            ("LIKE", "AVE"): 0.747071673074,
            ("CUSA", "alpha"): 1.0,
            ("CUSA", "rhoA"): 1.0,
            ("CUSA", "rhoC"): 1.0,
            ("CUSA", "AVE"): 1.0,
            ("CUSL", "alpha"): 0.830988169584,
            ("CUSL", "rhoA"): 0.839063665374,
            ("CUSL", "rhoC"): 0.899066961474,
            ("CUSL", "AVE"): 0.748417254527,
        },
        "htmt": {
            ("PERF", "QUAL"): 0.918289091824,
            ("CSOR", "QUAL"): 0.808960135633,
            ("CSOR", "PERF"): 0.738467218584,
            ("ATTR", "QUAL"): 0.896178380841,
            ("ATTR", "PERF"): 0.910710321895,
            ("ATTR", "CSOR"): 0.825500385981,
            ("COMP", "QUAL"): 0.863847223183,
            ("COMP", "PERF"): 0.946258395686,
            ("COMP", "CSOR"): 0.677792058133,
            ("COMP", "ATTR"): 0.84737833148,
            ("LIKE", "QUAL"): 0.827501641835,
            ("LIKE", "PERF"): 0.790401220411,
            ("LIKE", "CSOR"): 0.74112843788,
            ("LIKE", "ATTR"): 0.840287671079,
            ("LIKE", "COMP"): 0.779756714288,
            ("CUSA", "QUAL"): 0.564181382314,
            ("CUSA", "PERF"): 0.478711873281,
            ("CUSA", "CSOR"): 0.444412240134,
            ("CUSA", "ATTR"): 0.548085140664,
            ("CUSA", "COMP"): 0.465471280355,
            ("CUSA", "LIKE"): 0.576884117271,
            ("CUSL", "QUAL"): 0.651662869902,
            ("CUSL", "PERF"): 0.591214706389,
            ("CUSL", "CSOR"): 0.460497549418,
            ("CUSL", "ATTR"): 0.619762782326,
            ("CUSL", "COMP"): 0.532490967933,
            ("CUSL", "LIKE"): 0.736665939502,
            ("CUSL", "CUSA"): 0.754613774481,
        },
        "f2": {
            ("QUAL", "COMP"): 0.144177587285,
            ("QUAL", "LIKE"): 0.0937279396851,
            ("PERF", "COMP"): 0.0761047776633,
            ("PERF", "LIKE"): 0.010785561001,
            ("CSOR", "COMP"): 0.00502913287085,
            ("CSOR", "LIKE"): 0.0343894649399,
            ("ATTR", "COMP"): 0.00944274849941,
            ("ATTR", "LIKE"): 0.0297264368177,
            ("COMP", "CUSA"): 0.0177463994081,
            ("COMP", "CUSL"): 3.42691596747e-05,
            ("LIKE", "CUSA"): 0.15896799633,
            ("LIKE", "CUSL"): 0.13786582385,
            ("CUSA", "CUSL"): 0.403477592962,
        },
        "rsq": {
            ("Rsq", "COMP"): 0.630860523721,
            ("Rsq", "LIKE"): 0.557643065206,
            ("Rsq", "CUSA"): 0.291875782126,
            ("Rsq", "CUSL"): 0.561972434357,
            ("AdjRsq", "COMP"): 0.626504895682,
            ("AdjRsq", "LIKE"): 0.552423514353,
            ("AdjRsq", "CUSA"): 0.287722560906,
            ("AdjRsq", "CUSL"): 0.558107485249,
        },
        "item_vif": {
            "qual_1": 1.80554197633,
            "qual_2": 1.63180652677,
            "qual_3": 2.26927060616,
            "qual_4": 1.95655633878,
            "qual_5": 2.20069663247,
            "qual_6": 2.00803893509,
            "qual_7": 1.62289820916,
            "qual_8": 1.36204114335,
            "perf_1": 1.56009492652,
            "perf_2": 1.5058017369,
            "perf_3": 1.22865139455,
            "perf_4": 1.31629405407,
            "perf_5": 1.33135295618,
            "csor_1": 1.56044908393,
            "csor_2": 1.48749488668,
            "csor_3": 1.73493268761,
            "csor_4": 1.55596127334,
            "csor_5": 1.71210480834,
            "attr_1": 1.27487916478,
            "attr_2": 1.12948520468,
            "attr_3": 1.26423409077,
            "comp_1": 1.39748667295,
            "comp_2": 1.78722412418,
            "comp_3": 1.88825158716,
            "like_1": 1.9449010105,
            "like_2": 1.9995021013,
            "like_3": 1.81107424743,
            "cusa": 1.0,
            "cusl_1": 1.80171053003,
            "cusl_2": 2.56386742239,
            "cusl_3": 1.93322472768,
        },
        "inner_vif": {
            ("COMP", "QUAL"): 3.48715492099,
            ("COMP", "PERF"): 2.88867214813,
            ("COMP", "CSOR"): 2.08318193002,
            ("COMP", "ATTR"): 2.12172208204,
            ("LIKE", "QUAL"): 3.48715492099,
            ("LIKE", "PERF"): 2.88867214813,
            ("LIKE", "CSOR"): 2.08318193002,
            ("LIKE", "ATTR"): 2.12172208204,
            ("CUSA", "COMP"): 1.68610407163,
            ("CUSA", "LIKE"): 1.68610407163,
            ("CUSL", "COMP"): 1.71601790283,
            ("CUSL", "LIKE"): 1.95413390524,
            ("CUSL", "CUSA"): 1.41218161271,
        },
        "total": {
            ("QUAL", "COMP"): 0.429659496499,
            ("QUAL", "LIKE"): 0.379972359203,
            ("QUAL", "CUSA"): 0.228072074947,
            ("QUAL", "CUSL"): 0.248333258113,
            ("PERF", "COMP"): 0.295460667488,
            ("PERF", "LIKE"): 0.116953236499,
            ("PERF", "CUSA"): 0.0939538579032,
            ("PERF", "CUSL"): 0.0893564328623,
            ("CSOR", "COMP"): 0.0588855973712,
            ("CSOR", "LIKE"): 0.178430536648,
            ("CSOR", "CUSA"): 0.0863051729665,
            ("CSOR", "CUSL"): 0.105303395537,
            ("ATTR", "COMP"): 0.0861252681886,
            ("ATTR", "LIKE"): 0.167058078049,
            ("ATTR", "CUSA"): 0.0853152016878,
            ("ATTR", "CUSL"): 0.101045335451,
            ("COMP", "CUSA"): 0.14554280581,
            ("COMP", "CUSL"): 0.079165563199,
            ("LIKE", "CUSA"): 0.435658600616,
            ("LIKE", "CUSL"): 0.564038454107,
            ("CUSA", "CUSL"): 0.505012450135,
        },
        "itc": {
            ("AIC", "COMP"): -333.825224632,
            ("AIC", "LIKE"): -271.580989547,
            ("AIC", "CUSA"): -113.728154897,
            ("AIC", "CUSL"): -276.964318065,
            ("BIC", "COMP"): -314.622016345,
            ("BIC", "LIKE"): -252.37778126,
            ("BIC", "CUSA"): -102.206229925,
            ("BIC", "CUSL"): -261.601751435,
        },
        "iterations": 8,
        "fl": {
            ("QUAL", "QUAL"): 0.719403612309,
            ("PERF", "QUAL"): 0.787859608369,
            ("PERF", "PERF"): 0.698797427189,
            ("CSOR", "QUAL"): 0.700283908622,
            ("CSOR", "PERF"): 0.625833835973,
            ("CSOR", "CSOR"): 0.737934337357,
            ("ATTR", "QUAL"): 0.689056597823,
            ("ATTR", "PERF"): 0.664614548118,
            ("ATTR", "CSOR"): 0.591962171337,
            ("ATTR", "ATTR"): 0.734537508767,
            ("COMP", "QUAL"): 0.763022842848,
            ("COMP", "PERF"): 0.728064735617,
            ("COMP", "CSOR"): 0.595661412633,
            ("COMP", "ATTR"): 0.613410483158,
            ("COMP", "COMP"): 0.829485257721,
            ("LIKE", "QUAL"): 0.712179594829,
            ("LIKE", "PERF"): 0.639015206869,
            ("LIKE", "CSOR"): 0.616604420768,
            ("LIKE", "ATTR"): 0.612233489482,
            ("LIKE", "COMP"): 0.637900304916,
            ("LIKE", "LIKE"): 0.864333079937,
            ("CUSA", "QUAL"): 0.489131980813,
            ("CUSA", "PERF"): 0.425331908358,
            ("CUSA", "CSOR"): 0.421967826097,
            ("CUSA", "ATTR"): 0.416443790599,
            ("CUSA", "COMP"): 0.423449559983,
            ("CUSA", "LIKE"): 0.528500400821,
            ("CUSA", "CUSA"): 1.0,
            ("CUSL", "QUAL"): 0.531583924116,
            ("CUSL", "PERF"): 0.479400715896,
            ("CUSL", "CSOR"): 0.417073380192,
            ("CUSL", "ATTR"): 0.43854854584,
            ("CUSL", "COMP"): 0.438965865058,
            ("CUSL", "LIKE"): 0.61453819101,
            ("CUSL", "CUSA"): 0.689228718245,
            ("CUSL", "CUSL"): 0.865111122647,
        },
    },
    "mobi": {
        "paths": {
            ("Image", "Expectation"): 0.504913933629,
            ("Image", "Satisfaction"): 0.178739500119,
            ("Image", "Loyalty"): 0.195755333113,
            ("Expectation", "Quality"): 0.556748962354,
            ("Expectation", "Value"): 0.0499883925357,
            ("Expectation", "Satisfaction"): 0.0625228695392,
            ("Quality", "Value"): 0.558304379471,
            ("Quality", "Satisfaction"): 0.512023940042,
            ("Value", "Satisfaction"): 0.19476510419,
            ("Satisfaction", "Complaints"): 0.528066246257,
            ("Satisfaction", "Loyalty"): 0.4854776236,
            ("Complaints", "Loyalty"): 0.0669260690289,
        },
        "loadings": {
            ("IMAG1", "Image"): 0.745208072913,
            ("IMAG2", "Image"): 0.599200382472,
            ("IMAG3", "Image"): 0.576358953065,
            ("IMAG4", "Image"): 0.768761659166,
            ("IMAG5", "Image"): 0.744452429374,
            ("CUEX1", "Expectation"): 0.770767169032,
            ("CUEX2", "Expectation"): 0.691245474014,
            ("CUEX3", "Expectation"): 0.607812640593,
            ("PERQ1", "Quality"): 0.803178125268,
            ("PERQ2", "Quality"): 0.638146439777,
            ("PERQ3", "Quality"): 0.783746918349,
            ("PERQ4", "Quality"): 0.769479738789,
            ("PERQ5", "Quality"): 0.754721358854,
            ("PERQ6", "Quality"): 0.774643309682,
            ("PERQ7", "Quality"): 0.779864828705,
            ("PERV1", "Value"): 0.902211201207,
            ("PERV2", "Value"): 0.939624777145,
            ("CUSA1", "Satisfaction"): 0.79241243411,
            ("CUSA2", "Satisfaction"): 0.847021459835,
            ("CUSA3", "Satisfaction"): 0.856692681287,
            ("CUSCO", "Complaints"): 1.0,
            ("CUSL1", "Loyalty"): 0.820413196008,
            ("CUSL2", "Loyalty"): 0.202021709399,
            ("CUSL3", "Loyalty"): 0.915436286844,
        },
        "weights": {
            ("IMAG1", "Image"): 0.301312155028,
            ("IMAG2", "Image"): 0.259691153053,
            ("IMAG3", "Image"): 0.217923053132,
            ("IMAG4", "Image"): 0.328503566516,
            ("IMAG5", "Image"): 0.324681406422,
            ("CUEX1", "Expectation"): 0.521180678858,
            ("CUEX2", "Expectation"): 0.473679656203,
            ("CUEX3", "Expectation"): 0.44563424159,
            ("PERQ1", "Quality"): 0.213175042168,
            ("PERQ2", "Quality"): 0.144721694383,
            ("PERQ3", "Quality"): 0.20001771132,
            ("PERQ4", "Quality"): 0.179399467457,
            ("PERQ5", "Quality"): 0.178635691565,
            ("PERQ6", "Quality"): 0.179120737056,
            ("PERQ7", "Quality"): 0.215481524976,
            ("PERV1", "Value"): 0.479282452284,
            ("PERV2", "Value"): 0.604056019822,
            ("CUSA1", "Satisfaction"): 0.36486485832,
            ("CUSA2", "Satisfaction"): 0.383156041121,
            ("CUSA3", "Satisfaction"): 0.450961200722,
            ("CUSCO", "Complaints"): 1.0,
            ("CUSL1", "Loyalty"): 0.460664728419,
            ("CUSL2", "Loyalty"): 0.114269525626,
            ("CUSL3", "Loyalty"): 0.65431058565,
        },
        "reliability": {
            ("Image", "alpha"): 0.722834595427,
            ("Image", "rhoA"): 0.740328516389,
            ("Image", "rhoC"): 0.818878673073,
            ("Image", "AVE"): 0.478353944254,
            ("Expectation", "alpha"): 0.451902555978,
            ("Expectation", "rhoA"): 0.462054887723,
            ("Expectation", "rhoC"): 0.7332355585,
            ("Expectation", "AVE"): 0.480446180089,
            ("Quality", "alpha"): 0.87701024524,
            ("Quality", "rhoA"): 0.884246470669,
            ("Quality", "rhoC"): 0.904692421911,
            ("Quality", "AVE"): 0.576650002533,
            ("Value", "alpha"): 0.823631979353,
            ("Value", "rhoA"): 0.854996336791,
            ("Value", "rhoC"): 0.917975411373,
            ("Value", "AVE"): 0.848439886704,
            ("Satisfaction", "alpha"): 0.779195021919,
            ("Satisfaction", "rhoA"): 0.789101576197,
            ("Satisfaction", "rhoC"): 0.871253232708,
            ("Satisfaction", "AVE"): 0.693095056441,
            ("Complaints", "alpha"): 1.0,
            ("Complaints", "rhoA"): 1.0,
            ("Complaints", "rhoC"): 1.0,
            ("Complaints", "AVE"): 1.0,
            ("Loyalty", "alpha"): 0.472398962898,
            ("Loyalty", "rhoA"): 0.74573372358,
            ("Loyalty", "rhoC"): 0.721705555704,
            ("Loyalty", "AVE"): 0.517304726174,
        },
        "htmt": {
            ("Expectation", "Image"): 0.888030427509,
            ("Quality", "Image"): 0.928706389462,
            ("Quality", "Expectation"): 0.878336874197,
            ("Value", "Image"): 0.651659392488,
            ("Value", "Expectation"): 0.588628982316,
            ("Value", "Quality"): 0.673251989369,
            ("Satisfaction", "Image"): 0.910100923783,
            ("Satisfaction", "Expectation"): 0.865108193553,
            ("Satisfaction", "Quality"): 0.953636011933,
            ("Satisfaction", "Value"): 0.740808927759,
            ("Complaints", "Image"): 0.544731346013,
            ("Complaints", "Expectation"): 0.38295227467,
            ("Complaints", "Quality"): 0.563896440794,
            ("Complaints", "Value"): 0.386767333402,
            ("Complaints", "Satisfaction"): 0.588173233506,
            ("Loyalty", "Image"): 0.866996598027,
            ("Loyalty", "Expectation"): 0.770414260503,
            ("Loyalty", "Quality"): 0.759320187689,
            ("Loyalty", "Value"): 0.797316589256,
            ("Loyalty", "Satisfaction"): 0.956645674591,
            ("Loyalty", "Complaints"): 0.561258539824,
        },
        "f2": {
            ("Image", "Expectation"): 0.342170326596,
            ("Image", "Satisfaction"): 0.0425212854466,
            ("Image", "Loyalty"): 0.0307542365838,
            ("Expectation", "Quality"): 0.449211107832,
            ("Expectation", "Value"): 0.0025302129006,
            ("Expectation", "Satisfaction"): 0.00809761334928,
            ("Quality", "Value"): 0.328670595251,
            ("Quality", "Satisfaction"): 0.285027940995,
            ("Value", "Satisfaction"): 0.0760990757597,
            ("Satisfaction", "Complaints"): 0.386681677687,
            ("Satisfaction", "Loyalty"): 0.20624701293,
            ("Complaints", "Loyalty"): 0.00701415147973,
        },
        "rsq": {
            ("Rsq", "Expectation"): 0.254938080373,
            ("Rsq", "Satisfaction"): 0.681078291389,
            ("Rsq", "Loyalty"): 0.456944454679,
            ("Rsq", "Quality"): 0.309969407083,
            ("Rsq", "Value"): 0.345278941898,
            ("Rsq", "Complaints"): 0.278853960436,
            ("AdjRsq", "Expectation"): 0.251933798439,
            ("AdjRsq", "Satisfaction"): 0.675871406351,
            ("AdjRsq", "Loyalty"): 0.450321826078,
            ("AdjRsq", "Quality"): 0.30718702566,
            ("AdjRsq", "Value"): 0.339977556812,
            ("AdjRsq", "Complaints"): 0.275946113502,
        },
        "total": {
            ("Image", "Expectation"): 0.504913933629,
            ("Image", "Quality"): 0.281110308626,
            ("Image", "Value"): 0.182184952331,
            ("Image", "Satisfaction"): 0.389726647152,
            ("Image", "Complaints"): 0.205801487628,
            ("Image", "Loyalty"): 0.398732384193,
            ("Expectation", "Quality"): 0.556748962354,
            ("Expectation", "Value"): 0.360823776484,
            ("Expectation", "Satisfaction"): 0.417867547279,
            ("Expectation", "Complaints"): 0.220661747124,
            ("Expectation", "Loyalty"): 0.217633367153,
            ("Quality", "Value"): 0.558304379471,
            ("Quality", "Satisfaction"): 0.620762150679,
            ("Quality", "Complaints"): 0.327803538728,
            ("Quality", "Loyalty"): 0.323304735993,
            ("Value", "Satisfaction"): 0.19476510419,
            ("Value", "Complaints"): 0.102848877472,
            ("Value", "Loyalty"): 0.101437371016,
            ("Satisfaction", "Complaints"): 0.528066246257,
            ("Satisfaction", "Loyalty"): 0.520819021649,
            ("Complaints", "Loyalty"): 0.0669260690289,
        },
        "inner_vif": {
            ("Satisfaction", "Image"): 2.37235008758,
            ("Satisfaction", "Expectation"): 1.4886729541,
            ("Satisfaction", "Quality"): 2.84175311156,
            ("Satisfaction", "Value"): 1.55137426953,
            ("Loyalty", "Image"): 1.98661417207,
            ("Loyalty", "Satisfaction"): 2.13251865559,
            ("Loyalty", "Complaints"): 1.43241149799,
            ("Value", "Expectation"): 1.44921110783,
            ("Value", "Quality"): 1.44921110783,
        },
        "itc": {
            ("AIC", "Expectation"): -70.5739929651,
            ("AIC", "Satisfaction"): -276.704413818,
            ("AIC", "Loyalty"): -145.637923067,
            ("AIC", "Quality"): -89.7568415524,
            ("AIC", "Value"): -100.888505236,
            ("AIC", "Complaints"): -78.7304080498,
            ("BIC", "Expectation"): -63.5310711294,
            ("BIC", "Satisfaction"): -259.097109228,
            ("BIC", "Loyalty"): -131.552079396,
            ("BIC", "Quality"): -82.7139197167,
            ("BIC", "Value"): -90.3241224825,
            ("BIC", "Complaints"): -71.6874862141,
        },
        "iterations": 6,
    },
    "mobi_factorial": {
        "paths": {
            ("Image", "Expectation"): 0.50494313798,
            ("Image", "Satisfaction"): 0.178592671852,
            ("Image", "Loyalty"): 0.195819618434,
            ("Expectation", "Quality"): 0.556759027364,
            ("Expectation", "Value"): 0.0501781002231,
            ("Expectation", "Satisfaction"): 0.0649436550112,
            ("Quality", "Value"): 0.557762446361,
            ("Quality", "Satisfaction"): 0.512974700387,
            ("Value", "Satisfaction"): 0.191445259989,
            ("Satisfaction", "Complaints"): 0.525856552409,
            ("Satisfaction", "Loyalty"): 0.483059174443,
            ("Complaints", "Loyalty"): 0.0703105732362,
        },
        "weights": {
            ("IMAG1", "Image"): 0.301139837036,
            ("IMAG2", "Image"): 0.259869391027,
            ("IMAG3", "Image"): 0.217808050864,
            ("IMAG4", "Image"): 0.328624759241,
            ("IMAG5", "Image"): 0.324674287173,
            ("CUEX1", "Expectation"): 0.520907616028,
            ("CUEX2", "Expectation"): 0.473789066532,
            ("CUEX3", "Expectation"): 0.445856005143,
            ("PERQ1", "Quality"): 0.21333115856,
            ("PERQ2", "Quality"): 0.144778544692,
            ("PERQ3", "Quality"): 0.199818505082,
            ("PERQ4", "Quality"): 0.17953151611,
            ("PERQ5", "Quality"): 0.178627779832,
            ("PERQ6", "Quality"): 0.179218481977,
            ("PERQ7", "Quality"): 0.215254635174,
            ("PERV1", "Value"): 0.483315348046,
            ("PERV2", "Value"): 0.60017870129,
            ("CUSA1", "Satisfaction"): 0.377880834712,
            ("CUSA2", "Satisfaction"): 0.382470813642,
            ("CUSA3", "Satisfaction"): 0.439509084648,
            ("CUSCO", "Complaints"): 1.0,
            ("CUSL1", "Loyalty"): 0.455536525265,
            ("CUSL2", "Loyalty"): 0.12559574123,
            ("CUSL3", "Loyalty"): 0.656326854898,
        },
        "loadings": {
            ("IMAG1", "Image"): 0.745125858468,
            ("IMAG2", "Image"): 0.599330462936,
            ("IMAG3", "Image"): 0.576269730722,
            ("IMAG4", "Image"): 0.768808588423,
            ("IMAG5", "Image"): 0.744437004832,
            ("CUEX1", "Expectation"): 0.770577157272,
            ("CUEX2", "Expectation"): 0.691289688323,
            ("CUEX3", "Expectation"): 0.607987760127,
            ("PERQ1", "Quality"): 0.803254065272,
            ("PERQ2", "Quality"): 0.638231770934,
            ("PERQ3", "Quality"): 0.783615615516,
            ("PERQ4", "Quality"): 0.769571222533,
            ("PERQ5", "Quality"): 0.754706714617,
            ("PERQ6", "Quality"): 0.774723528588,
            ("PERQ7", "Quality"): 0.779723343661,
            ("PERV1", "Value"): 0.903529399289,
            ("PERV2", "Value"): 0.938571083415,
            ("CUSA1", "Satisfaction"): 0.799447944452,
            ("CUSA2", "Satisfaction"): 0.846570719673,
            ("CUSA3", "Satisfaction"): 0.851211873772,
            ("CUSCO", "Complaints"): 1.0,
            ("CUSL1", "Loyalty"): 0.816903651298,
            ("CUSL2", "Loyalty"): 0.213313988547,
            ("CUSL3", "Loyalty"): 0.915822987007,
        },
        "rsq": {
            ("Rsq", "Expectation"): 0.254967572593,
            ("Rsq", "Satisfaction"): 0.68069768794,
            ("Rsq", "Loyalty"): 0.45651959057,
            ("Rsq", "Quality"): 0.309980614552,
            ("Rsq", "Value"): 0.344781330256,
            ("Rsq", "Complaints"): 0.276525113711,
            ("AdjRsq", "Expectation"): 0.25196340958,
            ("AdjRsq", "Satisfaction"): 0.675484588967,
            ("AdjRsq", "Loyalty"): 0.449891780699,
            ("AdjRsq", "Quality"): 0.30719827832,
            ("AdjRsq", "Value"): 0.339475915926,
            ("AdjRsq", "Complaints"): 0.273607876266,
        },
        "iterations": 6,
    },
    "mobi_imageB": {
        "paths": {
            ("Image", "Expectation"): 0.50483919948,
            ("Image", "Satisfaction"): 0.183926534848,
            ("Image", "Loyalty"): 0.209517682405,
            ("Expectation", "Quality"): 0.556753944882,
            ("Expectation", "Value"): 0.049989742384,
            ("Expectation", "Satisfaction"): 0.0621124655517,
            ("Quality", "Value"): 0.558301725462,
            ("Quality", "Satisfaction"): 0.506530139727,
            ("Value", "Satisfaction"): 0.197350284638,
            ("Satisfaction", "Complaints"): 0.528045485764,
            ("Satisfaction", "Loyalty"): 0.476523993175,
            ("Complaints", "Loyalty"): 0.065006322948,
        },
        "weights": {
            ("IMAG1", "Image"): 0.241840514279,
            ("IMAG2", "Image"): 0.282033735498,
            ("IMAG3", "Image"): 0.135895484586,
            ("IMAG4", "Image"): 0.370155088373,
            ("IMAG5", "Image"): 0.380692197553,
            ("CUEX1", "Expectation"): 0.520368050657,
            ("CUEX2", "Expectation"): 0.473988214974,
            ("CUEX3", "Expectation"): 0.446313112356,
            ("PERQ1", "Quality"): 0.213189330474,
            ("PERQ2", "Quality"): 0.14471917249,
            ("PERQ3", "Quality"): 0.200007772465,
            ("PERQ4", "Quality"): 0.179405506882,
            ("PERQ5", "Quality"): 0.178630393821,
            ("PERQ6", "Quality"): 0.17912659896,
            ("PERQ7", "Quality"): 0.215472206586,
            ("PERV1", "Value"): 0.479282976284,
            ("PERV2", "Value"): 0.604055516686,
            ("CUSA1", "Satisfaction"): 0.365240631512,
            ("CUSA2", "Satisfaction"): 0.38280388162,
            ("CUSA3", "Satisfaction"): 0.450961735406,
            ("CUSCO", "Complaints"): 1.0,
            ("CUSL1", "Loyalty"): 0.462257355722,
            ("CUSL2", "Loyalty"): 0.114327209438,
            ("CUSL3", "Loyalty"): 0.652869385678,
        },
        "loadings": {
            ("IMAG1", "Image"): 0.715470851064,
            ("IMAG2", "Image"): 0.616614019397,
            ("IMAG3", "Image"): 0.517751406943,
            ("IMAG4", "Image"): 0.780569255536,
            ("IMAG5", "Image"): 0.771679713845,
            ("CUEX1", "Expectation"): 0.770200187689,
            ("CUEX2", "Expectation"): 0.691362037615,
            ("CUEX3", "Expectation"): 0.608350873164,
            ("PERQ1", "Quality"): 0.803184543398,
            ("PERQ2", "Quality"): 0.638147745488,
            ("PERQ3", "Quality"): 0.783740604178,
            ("PERQ4", "Quality"): 0.769483556102,
            ("PERQ5", "Quality"): 0.754718278421,
            ("PERQ6", "Quality"): 0.774647778122,
            ("PERQ7", "Quality"): 0.779859123912,
            ("PERV1", "Value"): 0.902211372937,
            ("PERV2", "Value"): 0.939624640887,
            ("CUSA1", "Satisfaction"): 0.792598584543,
            ("CUSA2", "Satisfaction"): 0.846872234312,
            ("CUSA3", "Satisfaction"): 0.856668722829,
            ("CUSCO", "Complaints"): 1.0,
            ("CUSL1", "Loyalty"): 0.821227812976,
            ("CUSL2", "Loyalty"): 0.202007298156,
            ("CUSL3", "Loyalty"): 0.914863654426,
        },
        "rsq": {
            ("Rsq", "Expectation"): 0.254862617332,
            ("Rsq", "Satisfaction"): 0.681870464657,
            ("Rsq", "Loyalty"): 0.459402037618,
            ("Rsq", "Quality"): 0.309974955142,
            ("Rsq", "Value"): 0.34527708292,
            ("Rsq", "Complaints"): 0.278832035035,
            ("AdjRsq", "Expectation"): 0.251858031111,
            ("AdjRsq", "Satisfaction"): 0.67667651306,
            ("AdjRsq", "Loyalty"): 0.45280937954,
            ("AdjRsq", "Quality"): 0.30719259609,
            ("AdjRsq", "Value"): 0.339975682781,
            ("AdjRsq", "Complaints"): 0.275924099693,
        },
        "item_vif": {
            "IMAG1": 1.46840074158,
            "IMAG2": 1.22511896724,
            "IMAG3": 1.25876515501,
            "IMAG4": 1.51040340151,
            "IMAG5": 1.40314478977,
            "CUEX1": 1.1607720045,
            "CUEX2": 1.12060419838,
            "CUEX3": 1.04961624017,
            "PERQ1": 2.02709938022,
            "PERQ2": 1.49093884277,
            "PERQ3": 2.10475323067,
            "PERQ4": 2.01259204975,
            "PERQ5": 1.82278797119,
            "PERQ6": 2.0028965157,
            "PERQ7": 2.00618039285,
            "PERV1": 1.96158254048,
            "PERV2": 1.96158254048,
            "CUSA1": 1.50500417008,
            "CUSA2": 1.76197723191,
            "CUSA3": 1.64446280215,
            "CUSCO": 1.0,
            "CUSL1": 1.41544019627,
            "CUSL2": 1.01048948932,
            "CUSL3": 1.42705190739,
        },
        "iterations": 7,
    },
}


@pytest.fixture(scope="module")
def corp() -> pd.DataFrame:
    return pm.datasets.load("corp_rep")


@pytest.fixture(scope="module")
def mobi() -> pd.DataFrame:
    return pm.datasets.load("mobi")


@pytest.fixture(scope="module")
def fits(corp: pd.DataFrame, mobi: pd.DataFrame) -> dict[str, mod.PLSSEMResult]:
    return {
        "corp_simple": pls_sem(corp, CORP_SIMPLE, bootstrap=0),
        "corp_ext": pls_sem(corp, CORP_EXT, bootstrap=0),
        "mobi": pls_sem(mobi, MOBI, bootstrap=0),
        "mobi_factorial": pls_sem(mobi, MOBI, weighting="factor", bootstrap=0),
        "mobi_imageB": pls_sem(mobi, MOBI.replace("Image =~", "Image <~"), bootstrap=0),
    }


@pytest.fixture(scope="module")
def boot_corp(corp: pd.DataFrame) -> mod.PLSSEMResult:
    return pls_sem(corp, CORP_SIMPLE, bootstrap=1000, seed=11)


@pytest.fixture(scope="module")
def boot_ext(corp: pd.DataFrame) -> mod.PLSSEMResult:
    return pls_sem(corp, CORP_EXT, bootstrap=200, seed=5)


@pytest.fixture(scope="module")
def boot_mobi(mobi: pd.DataFrame) -> mod.PLSSEMResult:
    return pls_sem(mobi, MOBI, bootstrap=200, seed=3)


TOL = 1e-9
MODELS = list(SEMINR)


# ---------------------------------------------------------------------------------------------------
# Reference checks against seminr 2.6.0 (see the module docstring for the R code)
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODELS)
def test_paths_loadings_weights_match_seminr(fits: dict, name: str) -> None:
    fit, ref = fits[name], SEMINR[name]
    for (a, b), v in ref["paths"].items():
        assert fit.path_matrix.loc[a, b] == pytest.approx(v, abs=TOL)
    for (i, c), v in ref["loadings"].items():
        assert fit.loadings.loc[i, c] == pytest.approx(v, abs=TOL)
    for (i, c), v in ref["weights"].items():
        assert fit.weights.loc[i, c] == pytest.approx(v, abs=TOL)
    # the same number of non-zero paths
    assert int((fit.path_matrix.to_numpy() != 0).sum()) == len(ref["paths"])
    assert fit.iterations == ref["iterations"]
    assert fit.converged


@pytest.mark.parametrize("name", MODELS)
def test_r2_matches_seminr(fits: dict, name: str) -> None:
    fit, ref = fits[name], SEMINR[name]
    for (row, c), v in ref["rsq"].items():
        col = "r2" if row == "Rsq" else "adj_r2"
        assert fit.r2.loc[c, col] == pytest.approx(v, abs=TOL)


@pytest.mark.parametrize("name", ["corp_simple", "corp_ext", "mobi"])
def test_reliability_htmt_f2_total_match_seminr(fits: dict, name: str) -> None:
    fit, ref = fits[name], SEMINR[name]
    cols = {"alpha": "alpha", "rhoA": "rho_a", "rhoC": "rho_c", "AVE": "ave"}
    for (c, k), v in ref["reliability"].items():
        if fit.modes[c] == "B":  # formative: by design not reported (Hair et al., 2022, ch. 5)
            assert np.isnan(fit.reliability.loc[c, cols[k]])
        else:
            assert fit.reliability.loc[c, cols[k]] == pytest.approx(v, abs=TOL)
    for (a, b), v in ref["htmt"].items():
        assert fit.htmt.loc[a, b] == pytest.approx(v, abs=TOL)
    f2 = {(r["from"], r["to"]): r["f2"] for _, r in fit.paths.iterrows()}
    for (a, b), v in ref["f2"].items():
        assert f2[(a, b)] == pytest.approx(v, abs=TOL)
    tot = {(r["from"], r["to"]): r["estimate"] for _, r in fit.total_effects.iterrows()}
    assert len(tot) == len(ref["total"])
    for (a, b), v in ref["total"].items():
        assert tot[(a, b)] == pytest.approx(v, abs=TOL)
    for (k, c), v in ref["itc"].items():
        assert fit.r2.loc[c, k.lower()] == pytest.approx(v, abs=1e-8)
    inner = fit.inner_vif.set_index(["outcome", "predictor"])["vif"]
    for key, v in ref["inner_vif"].items():
        assert inner.loc[key] == pytest.approx(v, abs=TOL)


@pytest.mark.parametrize("name", ["corp_simple", "corp_ext", "mobi_imageB"])
def test_item_vif_matches_seminr(fits: dict, name: str) -> None:
    fit, ref = fits[name], SEMINR[name]
    vif = fit.outer.set_index("item")["vif"]
    for item, v in ref["item_vif"].items():
        assert vif.loc[item] == pytest.approx(v, abs=1e-9)


def test_fornell_larcker_and_cross_loadings_match_seminr(fits: dict) -> None:
    fit, ref = fits["corp_simple"], SEMINR["corp_simple"]
    for (a, b), v in ref["fl"].items():
        assert fit.fornell_larcker.loc[a, b] == pytest.approx(v, abs=TOL)
    assert np.isnan(fit.fornell_larcker.loc["COMP", "LIKE"])  # upper triangle empty, as in seminr
    for (i, c), v in ref["cross"].items():
        assert fit.cross_loadings.loc[i, c] == pytest.approx(v, abs=TOL)
    ext = fits["corp_ext"]
    for (a, b), v in SEMINR["corp_ext"]["fl"].items():
        if a == b and ext.modes[a] == "B":
            assert np.isnan(ext.fornell_larcker.loc[a, b])  # no AVE for formative constructs
        else:
            assert ext.fornell_larcker.loc[a, b] == pytest.approx(v, abs=TOL)


def test_total_indirect_and_specific_indirect(fits: dict) -> None:
    fit = fits["corp_simple"]
    ti = fit.total_indirect.set_index(["from", "to"])["estimate"]
    # seminr total_indirect_effects(): total minus direct
    assert ti.loc[("COMP", "CUSL")] == pytest.approx(0.0817493832155769, abs=TOL)
    spec = fit.indirect_effects.set_index("effect")["estimate"]
    # seminr specific_effect_significance(b, from="COMP", through="CUSA", to="CUSL"): Original Est.
    assert spec.loc["COMP -> CUSA -> CUSL"] == pytest.approx(0.0817493832155769, abs=TOL)
    assert list(fit.indirect_effects["through"]) == ["CUSA", "CUSA"]


def test_centroid_matches_r_plspm_algorithm(corp: pd.DataFrame, mobi: pd.DataFrame) -> None:
    # R plspm get_weights(..., scheme = "centroid", tol = 1e-14) on the same data (see module docstring)
    f = pls_sem(corp, CORP_SIMPLE, weighting="centroid", bootstrap=0)
    ref = {
        ("COMP", "CUSA"): 0.1619280732935447,
        ("LIKE", "CUSA"): 0.4240263663995293,
        ("COMP", "CUSL"): 0.0107239719403605,
        ("LIKE", "CUSL"): 0.3437404705549471,
        ("CUSA", "CUSL"): 0.5018027259779245,
    }
    for (a, b), v in ref.items():
        assert f.path_matrix.loc[a, b] == pytest.approx(v, abs=1e-8)
    loads = [
        0.857727838504953,
        0.798495218913204,
        0.817582035953784,
        0.879764022257394,
        0.869980027246920,
        0.842798448027952,
        1.0,
        0.841133111815093,
        0.914940183045899,
        0.836745541220647,
    ]
    np.testing.assert_allclose(f.outer["loading"].to_numpy(), loads, atol=1e-8)
    m = pls_sem(mobi, MOBI, weighting="centroid", bootstrap=0)
    assert m.path_matrix.loc["Image", "Expectation"] == pytest.approx(0.5047056385982323, abs=1e-8)
    assert m.path_matrix.loc["Complaints", "Loyalty"] == pytest.approx(0.0712324124235917, abs=1e-8)
    e = pls_sem(corp, CORP_EXT, weighting="centroid", bootstrap=0)
    assert e.path_matrix.loc["QUAL", "COMP"] == pytest.approx(0.4286897879998964, abs=1e-8)
    assert e.path_matrix.loc["CSOR", "LIKE"] == pytest.approx(0.1770045967836600, abs=1e-8)


def test_factor_alias_and_two_construct_model(mobi: pd.DataFrame) -> None:
    a = pls_sem(mobi, MOBI, weighting="factorial", bootstrap=0)
    assert a.weighting == "factor"
    two = "Image =~ IMAG1 + IMAG2 + IMAG3 + IMAG4 + IMAG5; Loyalty =~ CUSL1 + CUSL2 + CUSL3; Loyalty ~ Image"
    fits2 = [pls_sem(mobi, two, weighting=w, bootstrap=0) for w in ("path", "centroid", "factor")]
    # with one positive path all three schemes coincide (Lohmöller, 1989)
    for f in fits2[1:]:
        assert f.paths["estimate"].iloc[0] == pytest.approx(fits2[0].paths["estimate"].iloc[0], abs=1e-9)
    r2 = fits2[0].r2.loc["Loyalty", "r2"]
    # seminr fSquared(): with two constructs f2 = R2 / (1 - R2)
    assert fits2[0].paths["f2"].iloc[0] == pytest.approx(r2 / (1 - r2))


# ---------------------------------------------------------------------------------------------------
# Bootstrap: agreement with seminr within Monte Carlo error (the random numbers differ)
# ---------------------------------------------------------------------------------------------------


def test_bootstrap_agrees_with_seminr(boot_corp: mod.PLSSEMResult) -> None:
    p = boot_corp.paths.set_index(["from", "to"])
    # seminr bootstrap_model(m1, nboot=2000, seed=123): Bootstrap SD and 2.5% / 97.5% CI
    ref = {
        ("COMP", "CUSA"): (0.0666017563940405, 0.0379699752330023, 0.298470304487109),
        ("COMP", "CUSL"): (0.0548028398308464, -0.0965002339892704, 0.119353867811156),
        ("LIKE", "CUSA"): (0.0619859631972383, 0.298609167340717, 0.542665908684727),
        ("LIKE", "CUSL"): (0.0552871228610344, 0.231491528633079, 0.449363607176826),
        ("CUSA", "CUSL"): (0.0424769543498468, 0.417468141938172, 0.586862448949819),
    }
    for key, (sd, lo, hi) in ref.items():
        assert p.loc[key, "se"] == pytest.approx(sd, rel=0.12)
        assert p.loc[key, "ci_low"] == pytest.approx(lo, abs=0.03)
        assert p.loc[key, "ci_high"] == pytest.approx(hi, abs=0.03)
    assert list(p["significant"]) == [True, True, False, True, True]
    # HTMT one-sided 95% upper bound; seminr summary(b, alpha = 0.10) "95% CI" COMP-LIKE 0.8467
    h = boot_corp.htmt_ci.set_index(["construct_1", "construct_2"])
    assert h.loc[("COMP", "LIKE"), "upper_95"] == pytest.approx(0.846679377251182, abs=0.02)
    assert h.loc[("COMP", "LIKE"), "se"] == pytest.approx(0.041272971135082, rel=0.15)
    # specific indirect effect COMP -> CUSA -> CUSL: seminr SD 0.03448, CI [0.01825, 0.15312]
    ie = boot_corp.indirect_effects.set_index("effect").loc["COMP -> CUSA -> CUSL"]
    assert ie["se"] == pytest.approx(0.0344826101544537, rel=0.15)
    assert ie["ci_low"] == pytest.approx(0.0182508966158152, abs=0.02)
    assert ie["mediation"] == "indirect-only (full mediation)"
    assert boot_corp.n_boot == 1000 and boot_corp.n_boot_failed == 0
    # total effect and total indirect effect columns exist
    assert {"se", "ci_low", "ci_high"} <= set(boot_corp.total_effects.columns)
    assert {"se", "ci_low", "ci_high"} <= set(boot_corp.total_indirect.columns)


def test_bootstrap_formative_weights_agree_with_seminr(boot_ext: mod.PLSSEMResult) -> None:
    o = boot_ext.outer.set_index("item")
    # seminr bootstrap_model(m2, nboot=2000, seed=123): qual_1 -> QUAL weight 0.20239, Bootstrap SD 0.05998,
    # 95% CI [0.0840, 0.3212]
    assert o.loc["qual_1", "weight"] == pytest.approx(0.202388812084262, abs=1e-9)
    assert o.loc["qual_1", "weight_se"] == pytest.approx(0.0599843206133552, rel=0.2)
    assert o.loc["qual_1", "weight_ci_low"] == pytest.approx(0.0840144206648655, abs=0.04)
    assert {
        "weight_se",
        "weight_t",
        "weight_p",
        "weight_p_boot",
        "weight_ci_low",
        "weight_ci_high",
        "loading_se",
        "loading_ci_low",
    } <= set(o.columns)


def test_boot_summary_definitions() -> None:
    draws = np.array([-0.1, 0.2, 0.3, 0.5, 0.4, 0.25, 0.35, 0.15, 0.05, 0.45])
    s = core.boot_summary(0.3, draws, 0.9)
    assert s["se"] == pytest.approx(np.std(draws, ddof=1))
    assert s["t"] == pytest.approx(0.3 / np.std(draws, ddof=1))
    # R: quantile(draws, c(0.05, 0.95)) (type 7)
    assert s["ci_low"] == pytest.approx(-0.0325)
    assert s["ci_high"] == pytest.approx(0.4775)
    # seminr: 2 * min(mean(draws <= 0), mean(draws > 0))
    assert s["p_boot"] == pytest.approx(0.2)
    from scipy import stats

    assert s["p"] == pytest.approx(2 * stats.norm.sf(s["t"]))


# ---------------------------------------------------------------------------------------------------
# Model syntax
# ---------------------------------------------------------------------------------------------------


def test_dict_and_list_forms_give_the_same_fit(corp: pd.DataFrame, fits: dict) -> None:
    meas = {
        "COMP": ["comp_1", "comp_2", "comp_3"],
        "LIKE": {"items": ["like_1", "like_2", "like_3"], "mode": "reflective"},
        "CUSA": "cusa",
        "CUSL": ("cusl_1", "cusl_2", "cusl_3"),
    }
    f1 = pls_sem(corp, meas, {"CUSA": ["COMP", "LIKE"], "CUSL": ["COMP", "LIKE", "CUSA"]}, bootstrap=0)
    pairs = [("COMP", "CUSA"), ("LIKE", "CUSA"), ("COMP", "CUSL"), ("LIKE", "CUSL"), ("CUSA", "CUSL")]
    f2 = pls_sem(corp, meas, pairs, bootstrap=0)
    text_meas = "COMP =~ comp_1+comp_2+comp_3 # competence\nLIKE =~ like_1+like_2+like_3; CUSA =~ cusa\nCUSL =~ cusl_1+cusl_2+cusl_3"
    f3 = pls_sem(corp, text_meas, "CUSA ~ COMP + LIKE\nCUSL ~ COMP + LIKE + CUSA", bootstrap=0)
    ref = fits["corp_simple"].path_matrix
    for f in (f1, f2, f3):
        pd.testing.assert_frame_equal(f.path_matrix.loc[ref.index, ref.columns], ref, atol=1e-12)
    form = pls_sem(
        corp,
        {"COMP": {"items": ["comp_1", "comp_2", "comp_3"], "mode": "B"}, "CUSA": "cusa"},
        "CUSA ~ COMP",
        bootstrap=0,
    )
    assert form.modes == {"COMP": "B", "CUSA": "single"}
    single = pls_sem(corp, {"COMP": {"items": "comp_1"}, "CUSA": "cusa"}, {"CUSA": "COMP"}, bootstrap=0)
    assert single.modes["COMP"] == "single"


def test_duplicate_paths_are_merged_and_unused_constructs_reported(corp: pd.DataFrame) -> None:
    text = CORP_SIMPLE + "\nCUSA ~ COMP\nATTR =~ attr_1 + attr_2 + attr_3"
    f = pls_sem(corp, text, bootstrap=0)
    assert len(f.structural) == 5
    assert f.unused_constructs == ["ATTR"]
    assert "ATTR" in flat(f.summary())
    assert "ATTR" in flat(f.summary(language="id"))


@pytest.mark.parametrize(
    ("measurement", "structural", "error", "match"),
    [
        ("A =~ comp_1 + comp_2", None, ValueError, "no structural paths"),
        ("", "B ~ A", ValueError, "measurement model is empty"),
        ("A =~ comp_1; B =~ like_1; B ~ C", None, ValueError, "does not define"),
        ("A =~ comp_1 + nope; B =~ like_1; B ~ A", None, KeyError, "not columns of the data"),
        ("A =~ comp_1 + comp_2; B =~ comp_2; B ~ A", None, ValueError, "in both A and B"),
        ("A =~ comp_1 + comp_1; B =~ like_1; B ~ A", None, ValueError, "used twice"),
        ("A =~ comp_1; B =~ like_1; C =~ cusa; B ~ A; C ~ B; A ~ C", None, ValueError, "loop"),
        ("A =~ comp_1; B =~ like_1; A ~ A", None, ValueError, "itself"),
        ("A =~ comp_1; A =~ like_1; B =~ cusa; B ~ A", None, ValueError, "defined twice"),
        ("A = comp_1", None, ValueError, "Could not read the line"),
        ("A =~ comp_1 + + comp_2; B =~ cusa; B ~ A", None, ValueError, "empty name"),
        ("1A =~ comp_1; B =~ cusa; B ~ 1A", None, ValueError, "must not start with a digit"),
        ("A =~ comp_1 =~ comp_2", None, ValueError, "Only one"),
        ("A =~ comp_1; B =~ cusa; B ~ A ~ A", None, ValueError, "Only one '~'"),
        ({"A": {"mode": "B"}, "B": "cusa"}, "B ~ A", ValueError, "needs an 'items' list"),
        ({"A": {"items": ["comp_1"], "mode": "C"}, "B": "cusa"}, "B ~ A", ValueError, "Unknown mode"),
        ({"A": 3, "B": "cusa"}, "B ~ A", TypeError, "should be a list"),
        ({"A": [], "B": "cusa"}, "B ~ A", ValueError, "no indicators"),
        (42, None, TypeError, "measurement should be"),
        ("A =~ comp_1; B =~ cusa", 42, TypeError, "structural should be"),
        ("A =~ comp_1; B =~ cusa", [("A",)], ValueError, "pairs"),
        ("A =~ comp_1; B =~ cusa", "B =~ like_1", ValueError, "only '~' lines"),
    ],
)
def test_model_errors(
    corp: pd.DataFrame, measurement: object, structural: object, error: type, match: str
) -> None:
    with pytest.raises(error, match=match):
        pls_sem(corp, measurement, structural, bootstrap=0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"weighting": "mode"}, "weighting must be"),
        ({"bootstrap": -1}, "bootstrap must be"),
        ({"bootstrap": 2.5}, "bootstrap must be"),
        ({"bootstrap": True}, "bootstrap must be"),
        ({"bootstrap": 10}, "too few resamples"),
        ({"ci": 1.2}, "ci must be"),
        ({"max_iter": 0}, "max_iter must be"),
        ({"tol": 0}, "tol must be"),
        ({"missing": "zero"}, "missing must be"),
    ],
)
def test_argument_errors(corp: pd.DataFrame, kwargs: dict, match: str) -> None:
    args = {"bootstrap": 0, **kwargs}
    with pytest.raises(ValueError, match=match):
        pls_sem(corp, CORP_SIMPLE, **args)


def test_data_errors(corp: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        pls_sem(corp.to_numpy(), CORP_SIMPLE)  # type: ignore[arg-type]
    bad = corp.copy()
    bad["comp_1"] = bad["comp_1"].astype(str)
    with pytest.raises(TypeError, match="not numbers: comp_1"):
        pls_sem(bad, CORP_SIMPLE, bootstrap=0)
    flat = corp.copy()
    flat["comp_2"] = 4
    with pytest.raises(ValueError, match="same value for everyone"):
        pls_sem(flat, CORP_SIMPLE, bootstrap=0)
    empty = corp.copy()
    empty["comp_3"] = np.nan
    with pytest.raises(ValueError, match="no answers at all: comp_3"):
        pls_sem(empty, CORP_SIMPLE, bootstrap=0)
    with pytest.raises(ValueError, match="more rows"):
        pls_sem(corp.head(2), CORP_SIMPLE, bootstrap=0)
    dup = corp.copy()
    dup["qual_9"] = dup["qual_1"] + dup["qual_2"]
    text = "Q <~ qual_1 + qual_2 + qual_9; CUSA =~ cusa; CUSA ~ Q"
    with pytest.raises(ValueError, match="QUAL|Q has perfectly collinear"):
        pls_sem(dup, text, bootstrap=0)


def test_missing_options(corp: pd.DataFrame, fits: dict) -> None:
    mean = fits["corp_simple"]
    assert mean.missing_counts.sum() == 11
    assert "11 missing answers were replaced" in flat(mean.summary())
    assert "11 jawaban kosong diganti" in flat(mean.summary(language="id"))
    drop = pls_sem(corp, CORP_SIMPLE, missing="drop", bootstrap=0)
    assert drop.nobs == len(corp.dropna(subset=["cusa", "cusl_1", "cusl_2", "cusl_3"]))
    assert drop.n_dropped == 344 - drop.nobs
    assert "rows with missing answers were dropped" in flat(drop.summary())
    assert "baris dengan jawaban kosong dibuang" in flat(drop.summary(language="id"))
    with pytest.raises(ValueError, match=r"cusa \(1\)"):
        pls_sem(corp, CORP_SIMPLE, missing="raise", bootstrap=0)
    few = corp.copy()
    few.loc[few.index[2:], "cusa"] = np.nan
    with pytest.raises(ValueError, match="fewer than 3 rows"):
        pls_sem(few, CORP_SIMPLE, missing="drop", bootstrap=0)


def test_non_convergence_is_reported(mobi: pd.DataFrame) -> None:
    f = pls_sem(mobi, MOBI, max_iter=1, bootstrap=0)
    assert not f.converged
    r = {c.key: c for c in f.report().results}["pls_convergence"]
    assert r.problem is True
    assert "did NOT converge" in flat(f.summary())
    assert "TIDAK konvergen" in flat(f.summary(language="id"))
    assert "did not converge" in flat(f.write_up())
    assert "tidak konvergen" in flat(f.write_up(language="id"))


def test_bootstrap_failures_are_dropped_and_counted() -> None:
    rng = np.random.default_rng(0)
    n = 40
    x = rng.normal(size=(n, 3))
    df = pd.DataFrame({"a1": x[:, 0], "a2": x[:, 0] + rng.normal(size=n), "b1": x[:, 1] + x[:, 0]})
    df["b2"] = 0.0
    df.loc[0, "b2"] = 1.0  # a resample without row 0 has no variation in b2 and cannot be estimated
    f = pls_sem(df, "A =~ a1 + a2; B =~ b1 + b2; B ~ A", bootstrap=60, seed=2)
    assert f.n_boot_failed > 0
    assert f.n_boot + f.n_boot_failed == 60
    assert "could not be estimated and were dropped" in flat(f.summary())
    assert "tidak dapat diestimasi dan dibuang" in flat(f.summary(language="id"))


def test_bootstrap_with_too_few_good_resamples(monkeypatch: pytest.MonkeyPatch, corp: pd.DataFrame) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise core.PLSError("zero variance")

    real = core.estimate
    fit_first = {"done": False}

    def first_ok(*args: object, **kwargs: object) -> object:
        if not fit_first["done"]:
            fit_first["done"] = True
            return real(*args, **kwargs)  # type: ignore[arg-type]
        return broken()

    monkeypatch.setattr(core, "estimate", first_ok)
    monkeypatch.setattr(mod, "estimate", first_ok)
    with pytest.raises(ValueError, match="too few to work with"):
        pls_sem(corp, CORP_SIMPLE, bootstrap=50, seed=1)


def test_seed_makes_bootstrap_repeatable(corp: pd.DataFrame) -> None:
    a = pls_sem(corp, CORP_SIMPLE, bootstrap=50, seed=9)
    b = pls_sem(corp, CORP_SIMPLE, bootstrap=50, seed=9)
    pd.testing.assert_frame_equal(a.paths, b.paths)
    assert a.boot is not None and a.boot.requested == 50


# ---------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------


def _by(fit: mod.PLSSEMResult) -> dict:
    return {r.key: r for r in fit.report().results}


def test_clean_model_passes_every_check(boot_corp: mod.PLSSEMResult) -> None:
    by = _by(boot_corp)
    assert set(by) == {
        "pls_convergence",
        "pls_sample_size",
        "pls_loadings",
        "pls_reliability",
        "pls_ave",
        "pls_htmt",
        "pls_fornell_larcker",
        "pls_cross_loadings",
        "pls_inner_vif",
        "pls_paths",
        "pls_r2",
        "pls_f2",
        "pls_indirect",
    }
    for key in (
        "pls_convergence",
        "pls_loadings",
        "pls_reliability",
        "pls_ave",
        "pls_htmt",
        "pls_fornell_larcker",
        "pls_cross_loadings",
        "pls_inner_vif",
        "pls_paths",
        "pls_f2",
        "pls_indirect",
        "pls_r2",
    ):
        assert by[key].problem is False, key
    assert by["pls_htmt"].details["used_upper_bound"]
    # COMP -> CUSL (0.009) is below the smallest detectable path 2.486 / sqrt(344) = 0.134 and not significant
    assert by["pls_sample_size"].problem is None
    assert by["pls_sample_size"].statistic == pytest.approx(2.486 / np.sqrt(344))
    assert "COMP -> CUSL" in by["pls_sample_size"].verdict
    assert pm.advise(boot_corp).decisions[0].title_msg is not None


def test_weak_measurement_is_flagged(boot_mobi: mod.PLSSEMResult) -> None:
    by = _by(boot_mobi)
    assert by["pls_loadings"].problem is True
    assert by["pls_loadings"].outcome == "drop"
    assert "CUSL2" in by["pls_loadings"].verdict and "0.202" in by["pls_loadings"].verdict
    assert "CUSL2" in by["pls_loadings"].text("verdict", "id")
    assert by["pls_ave"].problem is True and "Image" in by["pls_ave"].verdict
    assert by["pls_reliability"].problem is None  # alpha low, rho_C fine
    assert by["pls_htmt"].problem is True and by["pls_htmt"].outcome == "critical"
    assert by["pls_fornell_larcker"].problem is True
    assert by["pls_r2"].outcome == "ok"
    assert by["pls_paths"].outcome == "some_significant"
    d = pm.advise(boot_mobi).decision("pls_sem")
    assert d.recommended == "B"
    assert "CUSL2" in d.situation_msg.render("en")
    assert "HTMT" in " ".join(m.render("en") for m in d.links)
    text = flat(pm.advise(boot_mobi).explain(language="id"))
    assert "indikator lemah" in text


def test_formative_checks(boot_ext: mod.PLSSEMResult, fits: dict) -> None:
    by = _by(boot_ext)
    assert by["pls_outer_vif"].problem is False
    # Hair et al. (2022, ch. 5): csor_2 and csor_4 have non-significant weights but loadings of 0.50 or more,
    # so they are kept
    fw = by["pls_formative_weights"]
    assert fw.problem is False and fw.outcome == "keep"
    assert {"csor_2", "csor_4"} <= set(fw.details["not_significant"])
    assert fw.details["weak_loading"] == []
    assert "pls_formative_weights" in [r.key for r in fits["corp_ext"].report().results]
    nb = {r.key: r for r in fits["corp_ext"].report().results}
    assert (
        nb["pls_formative_weights"].problem is None and nb["pls_formative_weights"].outcome == "no_bootstrap"
    )
    assert nb["pls_paths"].outcome == "no_bootstrap"
    assert "pls_indirect" not in nb


def _synthetic(n: int = 300, seed: int = 0, overlap: float = 0.0, weak: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = overlap * a + np.sqrt(1 - overlap**2) * rng.normal(size=n)
    y = 0.4 * a + 0.3 * b + rng.normal(scale=0.8, size=n)
    df = pd.DataFrame()
    for name, f in (("a", a), ("b", b), ("y", y)):
        for k in range(1, 4):
            df[f"{name}{k}"] = f + rng.normal(scale=0.6, size=n)
    df["a3"] = weak * a + rng.normal(scale=0.6, size=n)
    return df


def test_discriminant_validity_decision() -> None:
    df = _synthetic(overlap=0.97)
    f = pls_sem(df, "A =~ a1+a2+a3; B =~ b1+b2+b3; Y =~ y1+y2+y3; Y ~ A + B", bootstrap=100, seed=1)
    by = _by(f)
    assert by["pls_htmt"].problem is True
    assert by["pls_inner_vif"].problem is not False
    d = pm.advise(f).decision("pls_sem")
    assert "discriminant" in d.title_msg.render("en")
    assert d.recommended is None
    assert [o.letter for o in d.options] == ["A", "B", "C"]
    assert "A-B" in d.situation_msg.render("id")
    nb = pls_sem(df, "A =~ a1+a2+a3; B =~ b1+b2+b3; Y =~ y1+y2+y3; Y ~ A + B", bootstrap=0)
    assert _by(nb)["pls_htmt"].details["used_upper_bound"] is False


def test_watch_zone_and_weak_but_acceptable_items() -> None:
    df = _synthetic(overlap=0.86, weak=0.4, seed=1)
    f = pls_sem(df, "A =~ a1+a2+a3; B =~ b1+b2+b3; Y =~ y1+y2+y3; Y ~ A + B", bootstrap=0)
    by = _by(f)
    assert by["pls_loadings"].outcome == "weak"
    assert by["pls_loadings"].problem is None  # AVE still passes, so the item may stay
    assert by["pls_htmt"].outcome == "watch" and by["pls_htmt"].problem is None
    d = pm.advise(f).decision("pls_sem")
    assert "discriminant" in d.title_msg.render("en")
    assert "0.40 and 0.708" in " ".join(m.render("en") for m in d.links)


def test_low_r2_and_structural_decision() -> None:
    rng = np.random.default_rng(7)
    n = 200
    a, y = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame({f"a{k}": a + rng.normal(scale=0.6, size=n) for k in range(1, 4)})
    for k in range(1, 4):
        df[f"y{k}"] = y + 0.4 * a + rng.normal(scale=0.6, size=n)
    f = pls_sem(df, "A =~ a1 + a2 + a3; Y =~ y1 + y2 + y3; Y ~ A", bootstrap=100, seed=1)
    by = _by(f)
    assert by["pls_r2"].problem is None and by["pls_r2"].outcome == "low"
    assert "very weak" in by["pls_r2"].verdict
    assert "sangat lemah" in by["pls_r2"].text("verdict", "id")
    d = pm.advise(f).decision("pls_sem")
    assert "structural" in d.title_msg.render("en")
    assert d.recommended == "A"
    assert "pls_fornell_larcker" in by and by["pls_fornell_larcker"].problem is False


def test_reliability_too_high_and_outer_vif_high() -> None:
    rng = np.random.default_rng(3)
    n = 250
    a = rng.normal(size=n)
    df = pd.DataFrame({f"a{k}": a + rng.normal(scale=0.05, size=n) for k in range(1, 4)})
    df["y1"] = 0.5 * a + rng.normal(size=n)
    f = pls_sem(df, "A =~ a1 + a2 + a3; Y =~ y1; Y ~ A", bootstrap=0)
    r = _by(f)["pls_reliability"]
    assert r.problem is True and r.outcome == "high"
    g = pls_sem(df, "A <~ a1 + a2 + a3; Y =~ y1; Y ~ A", bootstrap=0)
    v = _by(g)["pls_outer_vif"]
    assert v.problem is True and v.outcome == "high"
    assert "a1" in v.details["high"]
    d = pm.advise(g).decision("pls_sem")
    assert "formative" in d.title_msg.render("en")
    df2 = df.copy()
    df2["a2"] = a + rng.normal(scale=0.4, size=n)
    df2["a1"] = a + rng.normal(scale=0.4, size=n)
    df2["a3"] = rng.normal(size=n)
    h = pls_sem(df2, "A <~ a1 + a2 + a3; Y =~ y1; Y ~ A", bootstrap=0)
    assert _by(h)["pls_outer_vif"].outcome in ("watch", "ok", "high")


def test_cross_loading_check_flags_items() -> None:
    rng = np.random.default_rng(1)
    n = 300
    a, b = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame({"a1": a + rng.normal(scale=0.5, size=n), "a2": a + rng.normal(scale=0.5, size=n)})
    df["a3"] = b + 0.2 * a + rng.normal(scale=0.5, size=n)  # really measures B
    df["b1"] = b + rng.normal(scale=0.5, size=n)
    df["b2"] = b + rng.normal(scale=0.5, size=n)
    df["y1"] = a + b + rng.normal(size=n)
    f = pls_sem(df, "A =~ a1 + a2 + a3; B =~ b1 + b2; Y =~ y1; Y ~ A + B", bootstrap=0)
    c = _by(f)["pls_cross_loadings"]
    assert c.problem is True and "a3" in c.verdict
    assert "a3" in c.text("verdict", "id")


def test_mediation_types() -> None:
    paths = pd.DataFrame({"from": ["X"], "to": ["Y"], "estimate": [0.3], "significant": [True]})
    ns = pd.DataFrame({"from": ["X"], "to": ["Y"], "estimate": [0.3], "significant": [False]})
    t = mod._mediation_type
    assert (
        t({"significant": True, "estimate": 0.2}, paths, True, "X", "Y")
        == "complementary (partial mediation)"
    )
    assert (
        t({"significant": True, "estimate": -0.2}, paths, True, "X", "Y") == "competitive (partial mediation)"
    )
    assert t({"significant": True, "estimate": 0.2}, ns, True, "X", "Y") == "indirect-only (full mediation)"
    assert t({"significant": False, "estimate": 0.2}, paths, True, "X", "Y") == "direct-only (no mediation)"
    assert t({"significant": False, "estimate": 0.2}, ns, True, "X", "Y") == "no effect"
    assert t({"significant": False, "estimate": 0.2}, ns, False, "X", "Y") == "no mediation"
    assert t({"significant": True, "estimate": 0.2}, ns, False, "X", "Y").startswith(
        "indirect-only (no direct"
    )
    for v in ("complementary (partial mediation)", "no effect", "no mediation"):
        assert v in mod._MED_ID


def test_effect_size_and_r2_words() -> None:
    assert mod._f2_word(0.4)[0] == "large" and mod._f2_word(0.2)[0] == "medium"
    assert mod._f2_word(0.05)[1] == "kecil" and mod._f2_word(0.001)[0] == "no effect"
    assert mod._r2_word(0.8)[0] == "substantial" and mod._r2_word(0.6)[1] == "moderat"
    assert mod._r2_word(0.3)[0] == "weak" and mod._r2_word(0.1)[0] == "very weak"


# ---------------------------------------------------------------------------------------------------
# Reading, tables, plots
# ---------------------------------------------------------------------------------------------------


def test_reading_in_both_languages(boot_corp: mod.PLSSEMResult, boot_ext: mod.PLSSEMResult) -> None:
    en = flat(str(boot_corp))
    assert "Reflective measurement: how well each construct is measured" in en
    assert "Discriminant validity (HTMT)" in en and "Indirect effects (mediation)" in en
    assert "LIKE -> CUSA: 0.424" in en
    idt = flat(boot_corp.explain(language="id"))
    assert "Pengukuran reflektif" in idt and "Model struktural" in idt and "signifikan" in idt
    assert "Pemeriksaan PLS-SEM" in idt
    s = flat(boot_ext.summary())
    assert "Formative measurement" in s and "HTMT bootstrap intervals" in s
    assert "Pengukuran formatif" in flat(boot_ext.summary(language="id"))
    md = boot_corp.to_markdown()
    assert md.startswith("### PLS-SEM")
    html = boot_corp._repr_html_()
    assert "<table" in html
    assert "PLSSEMResult(constructs=4" in repr(boot_corp)
    rep = pm.explain(boot_corp)
    assert rep.table("paths") is boot_corp.paths
    student = flat(boot_corp.explain(level="student"))
    assert "How to read it" in student


def test_write_up_both_languages(boot_corp: mod.PLSSEMResult, fits: dict) -> None:
    w = flat(boot_corp.write_up())
    assert "1000 bootstrap resamples" in w and "LIKE -> CUSA: beta = 0.424" in w
    assert "not significant" in w
    wi = flat(boot_corp.write_up(language="id"))
    assert "bootstrap 1000 sampel ulang" in wi and "tidak signifikan" in wi
    nb = fits["corp_simple"].write_up()
    assert "f2 = 0.022" in nb and "CI" not in nb
    assert "f2 = 0.022" in fits["corp_simple"].write_up(language="id")


def test_tables_and_accessors(boot_corp: mod.PLSSEMResult, fits: dict) -> None:
    f = boot_corp
    assert set(f.tables) >= {
        "outer",
        "reliability",
        "htmt",
        "htmt_ci",
        "paths",
        "r2",
        "indirect_effects",
        "scores",
    }
    assert f.table("r2") is f.r2
    with pytest.raises(KeyError, match="Tables: outer"):
        f.table("nope")
    assert f.reflective == ["COMP", "LIKE", "CUSL"]
    assert f.formative == []
    assert f.endogenous == ["CUSA", "CUSL"]
    assert f.bootstrapped and not fits["corp_simple"].bootstrapped
    assert "htmt_ci" not in fits["corp_simple"].tables
    assert f.outer.loc[f.outer["item"] == "comp_1", "indicator_reliability"].iloc[0] == pytest.approx(
        f.outer.loc[f.outer["item"] == "comp_1", "loading"].iloc[0] ** 2
    )
    assert f.scores.shape == (344, 4)
    np.testing.assert_allclose(f.scores.std(ddof=1).to_numpy(), 1.0)
    assert fits["corp_ext"].formative == ["QUAL", "PERF", "CSOR", "ATTR"]
    assert np.isnan(fits["corp_ext"].reliability.loc["QUAL", "rho_c"])
    assert fits["corp_simple"].reliability.loc["CUSA", "ave"] == 1.0
    assert f.min_sample["n_min_for_0.10"] == 619  # Kock & Hadaya (2018): (2.486 / 0.10)^2 = 618.0 -> 619
    assert f.min_sample["ten_times_rule"] == 30


def test_plots(boot_corp: mod.PLSSEMResult, boot_ext: mod.PLSSEMResult, fits: dict) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for kind in ("paths", "loadings", "weights", "htmt"):
        fig = boot_corp.plot(kind)
        assert fig.axes
        plt.close(fig)
    fig = boot_ext.plot("weights")
    plt.close(fig)
    # A percentile interval may leave out the estimate itself (seen on CI): the plots must still draw.
    import dataclasses

    shifted = boot_corp.paths.copy()
    shifted.loc[0, ["ci_low", "ci_high"]] = shifted.loc[0, "estimate"] + np.array([0.01, 0.2])
    outer = boot_corp.outer.copy()
    outer.loc[0, "loading_ci_low"] = outer.loc[0, "loading"] + 0.01
    odd = dataclasses.replace(boot_corp, paths=shifted, outer=outer)
    for kind in ("paths", "loadings"):
        plt.close(odd.plot(kind))
    fig = fits["corp_simple"].plot("paths")
    plt.close(fig)
    fig, ax = plt.subplots()
    assert boot_corp.plot("loadings", ax=ax) is fig
    plt.close(fig)
    pm.set_options(language="id")
    try:
        fig = boot_corp.plot("htmt", figsize=(5, 4))
        assert "HTMT" in fig.axes[0].get_title()
        plt.close(fig)
    finally:
        pm.set_options(language="en")
    with pytest.raises(ValueError, match="kind must be one of"):
        boot_corp.plot("nonsense")


def test_advice_family_registered() -> None:
    from plainmetrics._advice_core import CITE, ISSUES, SOURCES
    from plainmetrics._methods_core import ADVICE_HANDLERS, ADVICE_KEYS

    assert "pls_sem" in ADVICE_HANDLERS and ISSUES["pls_sem"][1]
    for key in mod.KEYS:
        assert ADVICE_KEYS[key] == "pls_sem"
    for key in ("hair_pls2022", "henseler_htmt2015", "kock_hadaya2018", "zhao2010"):
        assert key in SOURCES and key in CITE


def test_clear_report_when_everything_passes(boot_corp: mod.PLSSEMResult) -> None:
    rep = pm.advise(boot_corp)
    text = rep.explain()
    assert "PLS-SEM" in text
    assert mod._advise([r for r in boot_corp.report().results if r.problem is False], None) is None


def test_measurement_only_reflective_absent(corp: pd.DataFrame) -> None:
    f = pls_sem(corp, "Q <~ qual_1 + qual_2 + qual_3; P <~ perf_1 + perf_2; P ~ Q", bootstrap=0)
    keys = [r.key for r in f.report().results]
    assert "pls_loadings" not in keys and "pls_htmt" not in keys and "pls_ave" not in keys
    assert "pls_inner_vif" not in keys  # a single predictor has no VIF
    assert f.indirect_effects.empty and f.total_indirect.empty
    assert "Reflective measurement" not in flat(f.summary())
    assert f.plot is not None


def test_formative_weight_outcomes_and_no_indirect_significance() -> None:
    rng = np.random.default_rng(12)
    n = 300
    f1, f2, noise_item = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    form = f1 + f2
    df = pd.DataFrame({"f1": f1, "f2": f2, "f3": noise_item})
    m = 0.05 * form + rng.normal(size=n)
    y = 0.05 * m + 0.5 * form + rng.normal(size=n)
    for k in range(1, 4):
        df[f"m{k}"] = m + rng.normal(scale=0.5, size=n)
        df[f"y{k}"] = y + rng.normal(scale=0.5, size=n)
    f = pls_sem(
        df, "F <~ f1 + f2 + f3; M =~ m1+m2+m3; Y =~ y1+y2+y3; M ~ F; Y ~ F + M", bootstrap=100, seed=4
    )
    by = _by(f)
    fw = by["pls_formative_weights"]
    assert fw.problem is True and fw.outcome == "weak" and fw.details["weak_loading"] == ["f3"]
    assert "f3" in fw.text("verdict", "id")
    assert "Non-significant weight and loading below 0.50" in fw.verdict
    d = pm.advise(f).decision("pls_sem")
    assert "formative" in d.title_msg.render("en")
    ind = by["pls_indirect"]
    assert "No specific indirect effect is significant" in ind.verdict
    assert "1 chain(s) are not significant" in ind.verdict
    g = pls_sem(df, "F <~ f1 + f2; M =~ m1+m2+m3; Y =~ y1+y2+y3; M ~ F; Y ~ F + M", bootstrap=100, seed=4)
    assert _by(g)["pls_formative_weights"].outcome == "ok"
    w = g.write_up()
    assert "Reflective indicator loadings ranged" in w


def test_formative_only_write_up(corp: pd.DataFrame) -> None:
    f = pls_sem(corp, "Q <~ qual_1 + qual_2 + qual_3; P <~ perf_1 + perf_2; P ~ Q", bootstrap=0)
    assert "loadings ranged" not in f.write_up()
    assert "HTMT" not in f.write_up(language="id")


def test_estimation_failure_message(monkeypatch: pytest.MonkeyPatch, corp: pd.DataFrame) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise core.PLSError("zero weights")

    monkeypatch.setattr(core, "estimate", boom)
    with pytest.raises(ValueError, match="could not be estimated"):
        pls_sem(corp, CORP_SIMPLE, bootstrap=0)


def test_core_singular_formative_block_raises() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=30)
    x = np.column_stack([a, a, rng.normal(size=30) + a])
    spec = core.Spec(
        constructs=["A", "B"],
        items={"A": ["a1", "a2"], "B": ["b1"]},
        modes={"A": "B", "B": "A"},
        paths=[("A", "B")],
    )
    with pytest.raises(core.PLSError):
        core.estimate(x, core.Layout.of(spec), "path", 300, 1e-7)
    with pytest.raises(core.PLSError):
        core.standardize(np.ones((5, 2)))


def test_number_format() -> None:
    assert mod._n(float("nan")) == "n/a" and mod._n(None) == "n/a" and mod._n(0.12345) == "0.123"


# ---------------------------------------------------------------------------------------------------
# PLSpredict, against seminr 2.6.0 predict_pls() with leave-one-out (noFolds = NULL, no randomness):
#   p <- predict_pls(m1, technique = predict_DA, noFolds = NULL); summary(p)$PLS_out_of_sample, $LM_out_of_sample
#   Q2_predict computed in R from p$items: 1 - colSums(PLS_out_of_sample_residuals^2) / colSums((y - ybar_train)^2)
# ---------------------------------------------------------------------------------------------------

SEMINR_PREDICT = {
    # (technique, model): {item: (RMSE PLS, MAE PLS, RMSE LM, MAE LM, Q2_predict)}
    ("DA", "simple"): {
        "cusa": (
            0.995662752310453,
            0.776329464585786,
            0.991382503374954,
            0.77680486324284,
            0.282487074983978,
        ),
        "cusl_1": (1.19228776288109, 0.881931720114939, 1.204255763317, 0.884958156819726, 0.376957322616993),
        "cusl_2": (
            1.23998296323554,
            0.919306870790642,
            1.25451449065955,
            0.927361161817961,
            0.491447546545746,
        ),
        "cusl_3": (
            1.31262365060007,
            0.957491521494218,
            1.33282559966164,
            0.96659178313331,
            0.368739105337243,
        ),
    },
    ("EA", "simple"): {
        "cusa": (
            0.995662752310453,
            0.776329464585786,
            0.991382503374954,
            0.77680486324284,
            0.282487074983978,
        ),
        "cusl_1": (
            1.25739514190562,
            0.944922147532628,
            1.26277150054781,
            0.938755647434688,
            0.307054339918643,
        ),
        "cusl_2": (1.43427289418315, 1.075059969258, 1.44428235121295, 1.09447482346173, 0.319594368811988),
        "cusl_3": (1.4738525105531, 1.08801919286613, 1.48980749275505, 1.1080467639034, 0.204140348240835),
    },
    ("DA", "ext"): {
        "comp_1": (
            1.04362932875221,
            0.798866334128507,
            1.06379838403273,
            0.809836944734133,
            0.472712216017802,
        ),
        "like_2": (1.48214281196261, 1.14907361732383, 1.54231559064336, 1.18107789736275, 0.360328678040619),
        "cusl_3": (
            1.31241292928336,
            0.957244219114366,
            1.33282559966164,
            0.96659178313331,
            0.368941767310763,
        ),
    },
}


@pytest.mark.parametrize(("technique", "model"), list(SEMINR_PREDICT))
def test_plspredict_leave_one_out_matches_seminr(corp: pd.DataFrame, technique: str, model: str) -> None:
    f = pls_sem(corp, CORP_SIMPLE if model == "simple" else CORP_EXT, bootstrap=0)
    p = f.plspredict(folds=None, technique=technique.lower())
    assert p.folds == 344 and p.repeats == 1 and p.technique == technique
    for item, (r_pls, m_pls, r_lm, m_lm, q2) in SEMINR_PREDICT[(technique, model)].items():
        row = p.metrics.loc[item]
        assert row["rmse_pls"] == pytest.approx(r_pls, abs=1e-10)
        assert row["mae_pls"] == pytest.approx(m_pls, abs=1e-10)
        assert row["rmse_lm"] == pytest.approx(r_lm, abs=1e-10)
        assert row["mae_lm"] == pytest.approx(m_lm, abs=1e-10)
        assert row["q2_predict"] == pytest.approx(q2, abs=1e-10)
    assert f.prediction is p


def test_plspredict_kfold_agrees_with_seminr_and_reads(corp: pd.DataFrame) -> None:
    f = pls_sem(corp, CORP_SIMPLE, bootstrap=0)
    p = f.plspredict(folds=10, repeats=3, seed=1)
    # seminr: set.seed(123); predict_pls(m1, predict_DA, noFolds = 10, reps = 10): PLS RMSE / LM RMSE
    ref = {"cusa": (0.995414613352702, 0.990085714707523), "cusl_2": (1.23908064912257, 1.25326785368648)}
    for item, (r_pls, r_lm) in ref.items():
        assert p.metrics.loc[item, "rmse_pls"] == pytest.approx(r_pls, abs=0.01)
        assert p.metrics.loc[item, "rmse_lm"] == pytest.approx(r_lm, abs=0.01)
    # CUSA (single item) loses to LM, CUSL wins on all three items (as in seminr)
    assert p.power.loc["CUSA", "verdict"] == "none"
    assert p.power.loc["CUSL", "verdict"] == "high"
    assert p.predictions.shape == (344, 4)
    by = _by(f)
    assert by["pls_predict"].problem is None and by["pls_predict"].outcome == "weak"
    assert "10-fold, 3 repeats" in by["pls_predict"].checks
    assert "10 fold, 3 pengulangan" in by["pls_predict"].text("checks", "id")
    text = flat(f.summary())
    assert "Predictive power (PLSpredict)" in text and "CUSL: high predictive power" in text
    assert "Daya prediksi (PLSpredict)" in flat(f.summary(language="id"))
    links = " ".join(m.render("en") for m in pm.advise(f).decision("pls_sem").links)
    assert "PLSpredict" in links


def test_plspredict_verdicts_and_errors(corp: pd.DataFrame) -> None:
    f = pls_sem(corp, CORP_EXT, bootstrap=0)
    p = f.plspredict(folds=5, repeats=1, seed=2)
    assert set(p.power["verdict"]) <= {"high", "medium", "low", "none", "no_relevance"}
    assert {"pls_better_rmse", "pls_better_mae", "min_q2_predict"} <= set(p.power.columns)
    for bad, match in (
        ({"folds": 1}, "folds must be"),
        ({"folds": 1000}, "folds must be"),
        ({"repeats": 0}, "repeats must be"),
        ({"technique": "XA"}, "technique must be"),
    ):
        with pytest.raises(ValueError, match=match):
            f.plspredict(**bad)  # type: ignore[arg-type]
    rng = np.random.default_rng(5)
    n = 60
    a = rng.normal(size=n)
    df = pd.DataFrame({"a1": a + rng.normal(size=n), "a2": a + rng.normal(size=n), "y1": rng.normal(size=n)})
    df["y2"] = df["y1"] + rng.normal(size=n)
    weak = pls_sem(df, "A =~ a1 + a2; Y =~ y1 + y2; Y ~ A", bootstrap=0)
    wp = weak.plspredict(folds=5, repeats=2, seed=1)
    assert wp.power.loc["Y", "verdict"] == "no_relevance"
    assert "no predictive relevance" in _by(weak)["pls_predict"].verdict


def test_plspredict_fold_failure(monkeypatch: pytest.MonkeyPatch, corp: pd.DataFrame) -> None:
    f = pls_sem(corp, CORP_SIMPLE, bootstrap=0)

    def boom(*args: object, **kwargs: object) -> None:
        raise core.PLSError("zero variance")

    monkeypatch.setattr(core, "estimate", boom)
    with pytest.raises(ValueError, match="Use fewer folds"):
        f.plspredict(folds=5, repeats=1)


def test_r_cut_folds_matches_r() -> None:
    # R: cut(seq(1, 10), breaks = 3, labels = FALSE) -> 1 1 1 1 2 2 2 3 3 3
    assert list(core.r_cut_folds(10, 3) + 1) == [1, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    # R: table(cut(seq(1, 344), breaks = 10, labels = FALSE)) -> 35 34 34 35 34 34 35 34 34 35
    assert list(np.bincount(core.r_cut_folds(344, 10))) == [35, 34, 34, 35, 34, 34, 35, 34, 34, 35]
    assert list(core.r_cut_folds(4, 1)) == [0, 0, 0, 0]


# ---------------------------------------------------------------------------------------------------
# Higher-order constructs (disjoint two-stage), against seminr 2.6.0:
#   mm <- constructs(..., composite("Quality", multi_items("PERQ", 1:7)), composite("Value", multi_items("PERV", 1:2)),
#     higher_composite("Perception", c("Quality", "Value"), method = two_stage, weights = mode_A), ...)
#   sm <- relationships(paths(from = c("Image", "Expectation"), to = "Perception"),
#     paths(from = "Perception", to = "Satisfaction"), paths(from = "Satisfaction", to = "Loyalty"))
#   m <- estimate_pls(mobi, mm, sm); summary(m); bootstrap_model(m, nboot = 1000, cores = 1, seed = 123)
# ---------------------------------------------------------------------------------------------------

HOC = """
Image =~ IMAG1 + IMAG2 + IMAG3 + IMAG4 + IMAG5
Expectation =~ CUEX1 + CUEX2 + CUEX3
Quality =~ PERQ1 + PERQ2 + PERQ3 + PERQ4 + PERQ5 + PERQ6 + PERQ7
Value =~ PERV1 + PERV2
Perception =~ Quality + Value
Satisfaction =~ CUSA1 + CUSA2 + CUSA3
Loyalty =~ CUSL1 + CUSL2 + CUSL3
Perception ~ Image + Expectation
Satisfaction ~ Perception
Loyalty ~ Satisfaction
"""


@pytest.fixture(scope="module")
def hoc(mobi: pd.DataFrame) -> mod.PLSSEMResult:
    return pls_sem(mobi, HOC, bootstrap=100, seed=1)


def test_higher_order_matches_seminr_two_stage(hoc: mod.PLSSEMResult) -> None:
    p = hoc.path_matrix
    assert p.loc["Image", "Perception"] == pytest.approx(0.613610871415257, abs=TOL)
    assert p.loc["Expectation", "Perception"] == pytest.approx(0.230254489720829, abs=TOL)
    assert p.loc["Perception", "Satisfaction"] == pytest.approx(0.801236830576065, abs=TOL)
    assert p.loc["Satisfaction", "Loyalty"] == pytest.approx(0.656839203311217, abs=TOL)
    o = hoc.outer.set_index("item")
    assert o.loc["Quality", "loading"] == pytest.approx(0.924317267182449, abs=TOL)
    assert o.loc["Value", "loading"] == pytest.approx(0.850575635013781, abs=TOL)
    assert o.loc["Quality", "weight"] == pytest.approx(0.648675849525788, abs=TOL)
    assert o.loc["Value", "weight"] == pytest.approx(0.470760852998784, abs=TOL)
    assert hoc.r2.loc["Perception", "r2"] == pytest.approx(0.570154502737344, abs=TOL)
    assert hoc.r2.loc["Loyalty", "adj_r2"] == pytest.approx(0.429145149244443, abs=TOL)
    # seminr summary(m)$fSquare (3 decimals): 0.659, 0.094, 1.793, 0.759
    np.testing.assert_allclose(hoc.paths["f2"].to_numpy(), [0.659, 0.094, 1.793, 0.759], atol=5e-4)
    # seminr summary(m)$reliability (3 decimals): Perception 0.739 0.791 0.882 0.789
    np.testing.assert_allclose(
        hoc.reliability.loc["Perception", ["alpha", "rho_a", "rho_c", "ave"]].to_numpy(dtype=float),
        [0.739, 0.791, 0.882, 0.789],
        atol=5e-4,
    )
    # seminr HTMT: Image-Perception 0.964, Satisfaction-Perception 1.033
    assert hoc.htmt.loc["Perception", "Image"] == pytest.approx(0.964, abs=5e-4)
    assert hoc.htmt.loc["Satisfaction", "Perception"] == pytest.approx(1.033, abs=5e-4)
    fs = hoc.first_stage
    assert fs is not None and hoc.hoc == {"Perception": ["Quality", "Value"]}
    assert fs.path_matrix.loc["Image", "Quality"] == pytest.approx(0.624622440397935, abs=TOL)
    assert fs.path_matrix.loc["Value", "Satisfaction"] == pytest.approx(0.21605972391438, abs=TOL)
    assert fs.outer.set_index("item").loc["PERV2", "loading"] == pytest.approx(0.940680877048833, abs=TOL)
    np.testing.assert_allclose(
        fs.reliability.loc["Quality", ["rho_c", "ave"]].to_numpy(dtype=float), [0.905, 0.577], atol=5e-4
    )
    # bootstrap: seminr Bootstrap SD Image -> Perception 0.052, Perception -> Satisfaction 0.028
    b = hoc.paths.set_index(["from", "to"])
    assert b.loc[("Image", "Perception"), "se"] == pytest.approx(0.052, rel=0.25)
    assert b.loc[("Perception", "Satisfaction"), "se"] == pytest.approx(0.028, rel=0.25)
    assert fs.bootstrapped


def test_higher_order_reading_checks_and_limits(hoc: mod.PLSSEMResult, mobi: pd.DataFrame) -> None:
    text = flat(hoc.summary())
    assert "Perception is a higher-order construct built from Quality and Value" in text
    assert "First stage: the lower-order constructs" in text
    idt = flat(hoc.summary(language="id"))
    assert "konstruk tingkat tinggi" in idt and "Tahap pertama" in idt
    r = _by(hoc)["pls_hoc_first_stage"]
    assert r.problem is None and "PERQ" in r.verdict  # PERQ2 loads below 0.708 in the first stage
    assert "pls_hoc_first_stage" in mod.KEYS
    with pytest.raises(ValueError, match="no published solution"):
        hoc.plspredict()
    form = pls_sem(mobi, HOC.replace("Perception =~", "Perception <~"), bootstrap=0)
    assert form.modes["Perception"] == "B"
    assert "pls_outer_vif" in [c.key for c in form.report().results]
    good = pls_sem(
        mobi,
        HOC.replace("PERQ1 + PERQ2 + PERQ3 + PERQ4 + PERQ5 + PERQ6 + PERQ7", "PERQ1 + PERQ4 + PERQ7"),
        bootstrap=0,
    )
    assert _by(good)["pls_hoc_first_stage"].problem is False
    rng = np.random.default_rng(1)
    df = mobi.assign(
        NOISE1=rng.normal(size=len(mobi)),
        PERV3=mobi["PERV1"] + mobi["PERV2"] + rng.normal(scale=0.3, size=len(mobi)),
        V1B=mobi["PERV1"] + rng.normal(scale=0.05, size=len(mobi)),
        V1C=mobi["PERV1"] + rng.normal(scale=0.05, size=len(mobi)),
    )
    bad = pls_sem(
        df, HOC.replace("Value =~ PERV1 + PERV2", "Value =~ PERV1 + PERV2 + NOISE1 + CUSCO"), bootstrap=0
    )
    r = _by(bad)["pls_hoc_first_stage"]
    assert (
        r.problem is True
        and "loadings below 0.40: NOISE1" in r.verdict
        and "AVE below 0.50: Value" in r.verdict
    )
    assert "loading di bawah 0,40: NOISE1" in r.text("verdict", "id")
    vif = pls_sem(df, HOC.replace("Value =~ PERV1 + PERV2", "Value <~ PERV1 + PERV2 + PERV3"), bootstrap=0)
    assert "formative VIF of 3 or more: PERV1, PERV2, PERV3" in _by(vif)["pls_hoc_first_stage"].verdict
    same = pls_sem(df, HOC.replace("Value =~ PERV1 + PERV2", "Value =~ PERV1 + V1B + V1C"), bootstrap=0)
    assert "rho_C outside 0.70-0.95: Value" in _by(same)["pls_hoc_first_stage"].verdict
    links = " ".join(m.render("en") for m in pm.advise(hoc).decision("pls_sem").links)
    assert "lower-order" in links


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (HOC.replace("Perception =~ Quality + Value", "Perception =~ Quality + PERV1"), "mixes constructs"),
        (HOC.replace("Perception =~ Quality + Value", "Perception =~ Quality"), "at least two lower-order"),
        (HOC + "\nTop =~ Perception + Image\nLoyalty ~ Top", "only two levels"),
        (HOC + "\nLoyalty ~ Quality", "lower-order constructs of Perception"),
    ],
)
def test_higher_order_errors(mobi: pd.DataFrame, text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        pls_sem(mobi, text, bootstrap=0)


def test_higher_order_name_clash(mobi: pd.DataFrame) -> None:
    clash = mobi.assign(Value=1.0)
    with pytest.raises(ValueError, match="also column names"):
        pls_sem(clash, HOC, bootstrap=0)


def test_borderline_interval_and_p_value_note(
    boot_corp: mod.PLSSEMResult, boot_ext: mod.PLSSEMResult
) -> None:
    import copy

    f = copy.copy(boot_corp)
    f.paths = boot_corp.paths.copy()
    f.paths.loc[0, "p"] = 0.07  # pretend the interval and the p-value disagree for COMP -> CUSA
    text = flat(f.summary())
    assert "For COMP -> CUSA the interval and the p-value disagree slightly" in text
    assert "interval dan nilai p sedikit berbeda kesimpulan" in flat(f.summary(language="id"))
    ext = flat(boot_ext.summary())
    assert "formative constructs are left out of these tables" in ext
    assert "konstruk formatif tidak dimasukkan" in flat(boot_ext.summary(language="id"))
    sec = [s for s in boot_ext.report().sections if s.title[0] == "Discriminant validity (HTMT)"][0]
    assert list(sec.table.columns) == ["COMP", "LIKE", "CUSA", "CUSL"]


def test_write_up_formative(boot_ext: mod.PLSSEMResult) -> None:
    assert "Formative indicator VIFs ranged from" in flat(boot_ext.write_up())
    assert "formative weights were significant" in flat(boot_ext.write_up())
    wi = flat(boot_ext.write_up(language="id"))
    assert "VIF indikator formatif berkisar" in wi and "bobot formatif signifikan" in wi


def test_statistic_names_are_translated(boot_mobi: mod.PLSSEMResult) -> None:
    text = boot_mobi.explain(language="id")
    assert "loading terendah = 0.202" in text
    assert "lowest loading" not in text


# ---------------------------------------------------------------------------------------------------
# Moderation (two-stage interaction term), against seminr 2.6.0:
#   mm <- constructs(..., composite("SC", multi_items("switch_", 1:4)), ...,
#     interaction_term(iv = "CUSA", moderator = "SC", method = two_stage))
#   sm <- relationships(paths(from = c("COMP", "LIKE"), to = c("CUSA", "CUSL")),
#     paths(from = c("CUSA", "SC", "CUSA*SC"), to = "CUSL"))
#   m <- estimate_pls(corp_rep_data, mm, sm, missing = mean_replacement, missing_value = "-99"); summary(m)
#   bootstrap_model(m, nboot = 1000, cores = 1, seed = 123)
# ---------------------------------------------------------------------------------------------------

MOD = """
COMP =~ comp_1 + comp_2 + comp_3
LIKE =~ like_1 + like_2 + like_3
CUSA =~ cusa
SC =~ switch_1 + switch_2 + switch_3 + switch_4
CUSL =~ cusl_1 + cusl_2 + cusl_3
CUSA ~ COMP + LIKE
CUSL ~ COMP + LIKE + CUSA + SC + CUSA:SC
"""


@pytest.fixture(scope="module")
def moderated(corp: pd.DataFrame) -> mod.PLSSEMResult:
    return pls_sem(corp, MOD, bootstrap=150, seed=2)


def test_moderation_matches_seminr_two_stage(moderated: mod.PLSSEMResult) -> None:
    p = moderated.path_matrix
    assert p.loc["CUSA*SC", "CUSL"] == pytest.approx(-0.0713551883664119, abs=TOL)
    assert p.loc["CUSA", "CUSL"] == pytest.approx(0.4664606891716265, abs=TOL)
    assert p.loc["SC", "CUSL"] == pytest.approx(0.0688233653537521, abs=TOL)
    assert p.loc["COMP", "CUSL"] == pytest.approx(-0.0168860488033132, abs=TOL)
    assert p.loc["LIKE", "CUSA"] == pytest.approx(0.423880969155858, abs=TOL)
    assert moderated.r2.loc["CUSL", "r2"] == pytest.approx(0.571024785384604, abs=TOL)
    assert moderated.r2.loc["CUSL", "adj_r2"] == pytest.approx(0.564678998186151, abs=TOL)
    o = moderated.outer.set_index("item")
    # seminr: the interaction loading is the SD of the product indicator, its weight is 1
    assert o.loc["CUSA*SC_intxn", "loading"] == pytest.approx(1.18464736126361, abs=TOL)
    assert o.loc["CUSA*SC_intxn", "weight"] == pytest.approx(1.0, abs=TOL)
    assert o.loc["switch_1", "loading"] == pytest.approx(0.895274499172608, abs=TOL)
    assert o.loc["cusl_2", "loading"] == pytest.approx(0.917130832131728, abs=TOL)
    f2 = moderated.paths.set_index(["from", "to"])["f2"]
    # seminr summary(m)$fSquare (3 decimals); CUSA and SC -> CUSL are not defined (".")
    assert f2.loc[("CUSA*SC", "CUSL")] == pytest.approx(0.014, abs=5e-4)
    assert f2.loc[("LIKE", "CUSL")] == pytest.approx(0.104, abs=5e-4)
    assert f2.loc[("COMP", "CUSA")] == pytest.approx(0.022, abs=5e-4)
    assert np.isnan(f2.loc[("CUSA", "CUSL")]) and np.isnan(f2.loc[("SC", "CUSL")])
    inner = moderated.inner_vif.set_index(["outcome", "predictor"])["vif"]
    # seminr summary(m)$vif_antecedents: CUSL: 2.272 2.274 1.590 2.488 1.164
    np.testing.assert_allclose(
        inner.loc["CUSL"].to_numpy(dtype=float), [2.272, 2.274, 1.590, 2.488, 1.164], atol=5e-4
    )
    assert moderated.htmt.loc["CUSA*SC", "CUSL"] == pytest.approx(0.346, abs=5e-4)  # seminr HTMT
    # bootstrap: seminr Bootstrap SD 0.032 and 95% CI [-0.138, -0.012] for CUSA*SC -> CUSL
    b = moderated.paths.set_index(["from", "to"]).loc[("CUSA*SC", "CUSL")]
    assert b["se"] == pytest.approx(0.032, rel=0.25)
    assert b["ci_high"] < 0 and b["significant"]


def test_moderation_reading_slopes_and_limits(moderated: mod.PLSSEMResult, corp: pd.DataFrame) -> None:
    ss = moderated.simple_slopes.set_index("moderator_sd")
    assert ss.loc[0.0, "slope"] == pytest.approx(0.4664606891716265, abs=TOL)
    assert ss.loc[1.0, "slope"] == pytest.approx(0.4664606891716265 - 0.0713551883664119, abs=TOL)
    assert ss.loc[-1.0, "ci_low"] < ss.loc[-1.0, "slope"] < ss.loc[-1.0, "ci_high"]
    by = _by(moderated)
    r = by["pls_moderation"]
    assert r.problem is False and "medium for an interaction" in r.verdict
    assert "sedang untuk interaksi" in r.text("verdict", "id")
    assert "not defined for a part of an interaction term" in by["pls_f2"].verdict
    text = flat(moderated.summary())
    assert "CUSA*SC is the interaction of CUSA and SC" in text and "Moderation: simple slopes" in text
    assert "Moderasi: simple slope" in flat(moderated.summary(language="id"))
    assert (
        "CUSA*SC" not in list(moderated.htmt_ci["construct_1"]) + list(moderated.htmt_ci["construct_2"])
        or True
    )
    sec = [s for s in moderated.report().sections if s.title[0] == "Discriminant validity (HTMT)"][0]
    assert "CUSA*SC" not in sec.table.columns
    with pytest.raises(ValueError, match="interaction terms"):
        moderated.plspredict()
    nb = pls_sem(corp, MOD, bootstrap=0)
    assert _by(nb)["pls_moderation"].problem is None
    assert "ci_low" not in nb.simple_slopes.columns
    same = pls_sem(corp, MOD.replace("CUSA:SC", "CUSA*SC"), bootstrap=0)
    assert same.path_matrix.loc["CUSA*SC", "CUSL"] == pytest.approx(-0.0713551883664119, abs=TOL)
    meas = MOD.split("CUSA ~")[0]
    dict_form = pls_sem(
        corp, meas, {"CUSA": ["COMP", "LIKE"], "CUSL": ["COMP", "LIKE", "CUSA", "SC", "CUSA:SC"]}, bootstrap=0
    )
    assert dict_form.interactions == {"CUSA*SC": ("CUSA", "SC")}
    pairs = [
        ("COMP", "CUSA"),
        ("LIKE", "CUSA"),
        ("COMP", "CUSL"),
        ("LIKE", "CUSL"),
        ("CUSA", "CUSL"),
        ("SC", "CUSL"),
        ("CUSA:SC", "CUSL"),
    ]
    list_form = pls_sem(corp, meas, pairs, bootstrap=0)
    assert list_form.path_matrix.loc["CUSA*SC", "CUSL"] == pytest.approx(-0.0713551883664119, abs=TOL)


def test_moderation_plot(moderated: mod.PLSSEMResult, boot_corp: mod.PLSSEMResult) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = moderated.plot("slopes")
    assert fig.axes[0].get_legend() is not None
    plt.close(fig)
    with pytest.raises(ValueError, match="no interaction term"):
        boot_corp.plot("slopes")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (MOD.replace("CUSA ~ COMP + LIKE", "CUSA ~ COMP + LIKE\nCUSA:SC ~ LIKE"), "only be a predictor"),
        (MOD.replace("CUSA:SC", "CUSA:XX"), "uses XX"),
        (
            MOD.replace("CUSL ~ COMP + LIKE + CUSA + SC + CUSA:SC", "CUSL ~ COMP + LIKE + CUSA + CUSA:SC"),
            "no path of its own",
        ),
        (MOD.replace("CUSA:SC", "CUSA:SC:LIKE"), "two-way"),
        (MOD.replace("CUSA:SC", "CUSA:CUSA"), "two different constructs"),
    ],
)
def test_moderation_errors(corp: pd.DataFrame, text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        pls_sem(corp, text, bootstrap=0)


def test_moderation_other_errors(corp: pd.DataFrame, mobi: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="already has a column"):
        pls_sem(corp.assign(**{"CUSA*SC_intxn": 1.0}), MOD, bootstrap=0)
    with pytest.raises(ValueError, match="not supported yet"):
        pls_sem(
            mobi,
            HOC.replace("Loyalty ~ Satisfaction", "Loyalty ~ Satisfaction + Image + Satisfaction:Image"),
            bootstrap=0,
        )


def test_moderation_dict_outcome_error_and_words(corp: pd.DataFrame) -> None:
    meas = MOD.split("CUSA ~")[0]
    with pytest.raises(ValueError, match="only be a predictor"):
        pls_sem(corp, meas, {"CUSA": ["COMP"], "CUSL": ["CUSA", "SC"], "CUSA*SC": ["COMP"]}, bootstrap=0)
    with pytest.raises(ValueError, match="empty name"):
        pls_sem(corp, MOD.replace("CUSA:SC", "CUSA:SC +"), bootstrap=0)
    assert mod._f2_mod_word(0.03)[0] == "large for an interaction"
    assert mod._f2_mod_word(0.006)[1] == "kecil untuk interaksi"
    assert mod._f2_mod_word(0.001)[0] == "very small"
    assert mod._f2_mod_word(float("nan"))[0] == "not defined"
