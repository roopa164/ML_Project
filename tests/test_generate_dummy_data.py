from churn_project.generate_dummy_data import generate_dummy_telecom_data


def test_generate_dummy_telecom_data_has_expected_shape_and_target():
    df = generate_dummy_telecom_data(rows=50, random_state=7)

    assert len(df) == 50
    assert "Churn" in df.columns
    assert set(df["Churn"].unique()).issubset({"Yes", "No"})
