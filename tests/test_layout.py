import pandas as pd

from src import data_loader, layout


def test_sample_layout_places_every_sample_sensor():
    lay = layout.load_layout()
    ids = data_loader.load_sample()["sensor_id"].unique()
    assert layout.covers(lay, ids)
    assert layout.layout_sensors(lay) == set(map(str, ids))


def test_sample_layout_matches_the_data_locations():
    """The fictional model must agree with the building / floor / zone in
    the CSV, or clicking a room would show the wrong sensor."""
    pos = layout.sensor_positions(layout.load_layout()).set_index("sensor_id")
    data = (data_loader.load_sample()
            .drop_duplicates("sensor_id").set_index("sensor_id"))
    for sid, row in pos.iterrows():
        if row["building"] in ("site",):
            assert data.loc[sid, "zone"] == row["zone"]
            continue
        assert data.loc[sid, "building"] == row["building"]
        assert data.loc[sid, "zone"] == row["zone"]
        if row["floor"] != "roof":
            assert str(data.loc[sid, "floor"]) == row["floor"]


def test_upper_floors_are_drawn_higher():
    pos = layout.sensor_positions(layout.load_layout()).set_index("sensor_id")
    assert pos.loc["ZAT-A2-01", "sy"] > pos.loc["ZAT-A1-01", "sy"]
    assert pos.loc["SAT-AHU-A", "sy"] > pos.loc["ZAT-A2-01", "sy"]


def test_auto_layout_groups_by_building_floor_zone():
    df = pd.DataFrame({
        "sensor_id": ["s1", "s2", "s3", "s4", "s5"],
        "building": ["B1", "B1", "B1", "B2", None],
        "floor": ["1", "1", "2", "1", None],
        "zone": ["Z1", "Z1", "Z9", "Z1", None],
    })
    lay = layout.auto_layout(df)
    assert lay["schematic"]
    assert layout.covers(lay, df["sensor_id"])
    ids = [b["id"] for b in lay["buildings"]]
    assert ids == ["B1", "B2", "Unassigned"]
    b1 = lay["buildings"][0]
    assert [f["id"] for f in b1["floors"]] == ["1", "2"]
    assert b1["floors"][0]["rooms"][0]["sensors"] == ["s1", "s2"]


def test_auto_layout_without_location_columns():
    lay = layout.auto_layout(pd.DataFrame({"sensor_id": ["a", "b"]}))
    assert layout.covers(lay, ["a", "b"])


def test_figure_marks_clickable_and_greyed_sensors():
    lay = layout.load_layout()
    fig = layout.building_figure(lay, flag_counts={"ZAT-A1-01": 5},
                                 available={"ZAT-A1-01", "ZAT-A1-02"},
                                 selected="ZAT-A1-01")
    clickable = [t for t in fig.data if t.name == "sensors"]
    assert len(clickable) == 1
    ids = [row[0] for row in clickable[0].customdata]
    assert sorted(ids) == ["ZAT-A1-01", "ZAT-A1-02"]
    texts = [list(t.text) for t in fig.data if t.mode == "markers+text" and t.name != "sensors"]
    assert texts and "OAT-SITE-01" in texts[0]


def test_clicked_sensor_reads_streamlit_events():
    ev = {"selection": {"points": [{"customdata": ["ZAT-B1-01", "BLDG-B", "1", "B1-01", "Lab", 3]}]}}
    assert layout.clicked_sensor(ev) == "ZAT-B1-01"
    assert layout.clicked_sensor({"selection": {"points": []}}) is None
    assert layout.clicked_sensor(None) is None


def test_plain_building_figure_is_read_only_and_neutral():
    fig = layout.building_figure(layout.load_layout(), plain=True)
    sensors = [t for t in fig.data if getattr(t, "name", None) == "sensors"][0]
    assert sensors.marker.colorbar.title.text is None   # no flag-count scale
    assert "Click" not in sensors.hovertemplate         # nothing to click
    assert "flagged" not in sensors.hovertemplate
