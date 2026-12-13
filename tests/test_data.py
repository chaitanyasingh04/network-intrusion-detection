import pytest

from nids.data import ATTACK_CATEGORY, COLUMNS, NON_FEATURES, load_nsl, split_xy


def test_every_attack_has_a_family():
    families = set(ATTACK_CATEGORY.values())
    assert families == {"normal", "DoS", "Probe", "R2L", "U2R"}


def test_sample_loads_with_labels(sample_df):
    assert len(sample_df) == 40
    assert set(sample_df["is_attack"]) == {0, 1}
    assert (sample_df.loc[sample_df["is_attack"] == 0, "category"] == "normal").all()


def test_features_exclude_labels_and_difficulty(sample_df):
    X, y = split_xy(sample_df)
    for col in NON_FEATURES:
        assert col not in X.columns
    assert X.shape[1] == 41
    assert len(X) == len(y)


def test_unknown_attack_label_is_rejected(tmp_path, sample_df):
    bad = sample_df[COLUMNS].copy()
    bad.loc[bad.index[0], "label"] = "made_up_attack"
    path = tmp_path / "bad.txt"
    bad.to_csv(path, header=False, index=False)
    with pytest.raises(ValueError, match="made_up_attack"):
        load_nsl(path)
