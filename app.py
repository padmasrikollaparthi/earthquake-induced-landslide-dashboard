
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import folium

from branca.colormap import LinearColormap
from streamlit_folium import st_folium
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(PROJECT_PATH, "data")

MODEL_PATH = os.path.join(
    PROJECT_PATH, "models", "tabnet_landslide_model.zip"
)

FEATURE_PATH = os.path.join(
    PROJECT_PATH, "preprocessed", "feature_names.json"
)

X_TEST_PATH = os.path.join(
    PROJECT_PATH, "preprocessed", "X_test_scaled.csv"
)

Y_TEST_PATH = os.path.join(
    PROJECT_PATH, "preprocessed", "y_test.csv"
)

GEOJSON_PATH = os.path.join(
    DATA_PATH,
    "geojson",
    "india_current_districts_simplified.geojson",
)

ENVIRONMENT_PATH = os.path.join(
    DATA_PATH, "district_environmental_master_with_earthquakes.csv"
)

HISTORICAL_EVIDENCE_PATH = os.path.join(
    DATA_PATH, "GSI_historical_evidence_map_733.csv"
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Landslide Monitoring Prototype",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Earthquake-Induced Landslide Monitoring")

st.caption(
    "TabNet-Based Deep Learning | Interactive District "
    "Environmental Monitoring Prototype"
)

st.info(
    "Prototype notice: Environmental measurements are collected "
    "from external environmental data sources. TabNet results are "
    "experimental demonstrations on the Kaggle test dataset only. "
    "They are not validated live district landslide warnings."
)

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_environment():
    return pd.read_csv(ENVIRONMENT_PATH)


@st.cache_data
def load_historical_evidence():
    return pd.read_csv(HISTORICAL_EVIDENCE_PATH)


@st.cache_data
def load_geojson():
    with open(GEOJSON_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_tabnet():
    model = TabNetClassifier()
    model.load_model(MODEL_PATH)
    return model


@st.cache_data
def load_test_data():
    X = pd.read_csv(X_TEST_PATH)
    y = pd.read_csv(Y_TEST_PATH).iloc[:, 0].values

    with open(FEATURE_PATH, "r", encoding="utf-8") as file:
        features = json.load(file)

    return X, y, features


# --------------------------------------------------
# CHECK REQUIRED FILES
# --------------------------------------------------

required_files = [
    ENVIRONMENT_PATH,
    GEOJSON_PATH,
    MODEL_PATH,
    FEATURE_PATH,
    X_TEST_PATH,
    Y_TEST_PATH,
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error("Required project files are missing:")

    for path in missing_files:
        st.write(path)

    st.stop()


try:
    environment = load_environment()
    geo_data = load_geojson()

except Exception as error:
    st.error(f"Environmental data loading failed: {error}")
    st.stop()


# Validate environmental dataset columns.

required_environment_columns = [
    "District",
    "State",
    "Date",
    "Rainfall_mm_Daily",
    "Slope_Angle_Degrees",
    "Soil_Moisture_m3_m3",
    "NDVI",
    "Elevation_Meters",
    "Nearest_River_Distance_Meters",
    "Water_Data_Source",
    "Earthquakes_within_100km",
    "Nearest_Earthquake_Distance_km",
    "Max_Magnitude_within_100km",
]

missing_columns = [
    column for column in required_environment_columns
    if column not in environment.columns
]

if missing_columns:
    st.error("Environmental dataset is missing columns:")
    st.write(missing_columns)
    st.stop()


if (
    "features" not in geo_data
    or not isinstance(geo_data["features"], list)
):
    st.error("Invalid district GeoJSON file.")
    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

section = st.sidebar.radio(
    "Select Module",
    [
        "Environmental Monitoring Map",
        "TabNet Prediction Demonstration",
        "Historical Landslide Inventory Evidence Map",
        "Experimental Event-Control Demonstration",
    ],
)

st.sidebar.divider()

st.sidebar.write("Project Coverage")

st.sidebar.metric(
    "District Records",
    len(environment),
)

st.sidebar.caption(
    "Environmental monitoring and experimental model "
    "demonstration are presented separately."
)


# ==================================================
# MODULE 1: ENVIRONMENTAL MONITORING MAP
# ==================================================

if section == "Environmental Monitoring Map":

    st.header("India District Environmental Monitoring")

    st.write(
        "Explore environmental measurements for Indian districts. "
        "Select a measurement and hover over a district to inspect "
        "its available information."
    )

    metric_options = {
        "Daily Rainfall (mm)": "Rainfall_mm_Daily",
        "Estimated Slope (degrees)": "Slope_Angle_Degrees",
        "Soil Moisture (m³/m³)": "Soil_Moisture_m3_m3",
        "NDVI": "NDVI",
        "Elevation (meters)": "Elevation_Meters",
        "Nearest River Distance (meters)": "Nearest_River_Distance_Meters",
        "Earthquakes Within 100 km (count)": "Earthquakes_within_100km",
        "Nearest Earthquake Distance (km)": "Nearest_Earthquake_Distance_km",
        "Maximum Earthquake Magnitude Within 100 km": "Max_Magnitude_within_100km",
    }

    selected_label = st.selectbox(
        "Select environmental measurement",
        list(metric_options.keys()),
    )

    selected_metric = metric_options[selected_label]

    # Prepare environmental data.

    env = environment.copy()

    numeric_columns = [
        "Rainfall_mm_Daily",
        "Slope_Angle_Degrees",
        "Soil_Moisture_m3_m3",
        "NDVI",
        "Elevation_Meters",
        "Nearest_River_Distance_Meters",
        "Earthquakes_within_100km",
        "Nearest_Earthquake_Distance_km",
        "Max_Magnitude_within_100km",
    ]

    for column in numeric_columns:
        env[column] = pd.to_numeric(
            env[column],
            errors="coerce",
        )

    # Correct missing-value calculation.
    # Do not drop missing values before counting them.

    all_values = pd.to_numeric(
        env[selected_metric],
        errors="coerce",
    )

    values = all_values.dropna()

    if values.empty:
        st.error("No valid measurements are available.")
        st.stop()

    # Build district and state lookup.

    env_lookup = {}

    for _, row in env.iterrows():

        key = (
            str(row["District"]).strip().lower(),
            str(row["State"]).strip().lower(),
        )

        env_lookup[key] = row.to_dict()

    # Load historical evidence for district hover information.

    historical = load_historical_evidence()

    historical_lookup = {}

    for _, historical_row in historical.iterrows():
        historical_key = (
            str(historical_row["District"]).strip().lower(),
            str(historical_row["State"]).strip().lower(),
        )
        historical_lookup[historical_key] = historical_row.to_dict()

    # Copy GeoJSON.

    screening_path = os.path.join(DATA_PATH, "experimental_district_screening_results.csv")
    screening = pd.read_csv(screening_path)

    screening_lookup = {}
    for _, row in screening.iterrows():
        key = (
            str(row["District"]).strip().lower(),
            str(row["State"]).strip().lower(),
        )
        screening_lookup[key] = row.to_dict()

    map_geojson = json.loads(json.dumps(geo_data))

    # Display only the selected environmental feature and historical evidence.

    tooltip_fields = [
        "district",
        "state_name",
        selected_metric,
        "_hover_screening_category",
    ]

    tooltip_aliases = [
        "District:",
        "State:",
        f"{selected_label}:",
        "Experimental screening category:",
    ]

    for feature in map_geojson["features"]:

        properties = feature.get("properties", {})

        key = (
            str(properties.get("district", "")).strip().lower(),
            str(properties.get("state_name", "")).strip().lower(),
        )

        record = env_lookup.get(key, {})

        for column in numeric_columns:

            value = record.get(column)

            try:
                numeric_value = float(value)

                if not np.isfinite(numeric_value):
                    numeric_value = None

            except (TypeError, ValueError):
                numeric_value = None

            properties[column] = numeric_value

        water_source = record.get("Water_Data_Source", "Unavailable")
        if pd.isna(water_source):
            water_source = "Unavailable"
        properties["Water_Data_Source"] = str(water_source)

        observation_date = record.get(
            "Date",
            "Unavailable",
        )

        if pd.isna(observation_date):
            observation_date = "Unavailable"

        properties["Observation_Date"] = str(
            observation_date
        )

        # Match historical evidence using district and state.

        historical_record = historical_lookup.get(key, {})
        screening_record = screening_lookup.get(key, {})
        properties["_hover_screening_category"] = str(
            screening_record.get("Screening_Category", "Insufficient Data")
        )

        percentile = screening_record.get("Screening_Percentile")
        properties["_hover_screening_percentile"] = (
            f"{float(percentile):.1f}%"
            if pd.notna(percentile) else "Unavailable"
        )




        def format_hover_value(value, decimals=2):
            if value is None or pd.isna(value):
                return "Unavailable"

            if isinstance(value, (int, float, np.number)):
                return f"{float(value):,.{decimals}f}"

            return str(value)

        properties["_hover_date"] = str(observation_date)

        properties["_hover_rainfall"] = format_hover_value(
            record.get("Rainfall_mm_Daily")
        )

        properties["_hover_slope"] = format_hover_value(
            record.get("Slope_Angle_Degrees")
        )

        properties["_hover_elevation"] = format_hover_value(
            record.get("Elevation_Meters")
        )

        properties["_hover_soil_moisture"] = format_hover_value(
            record.get("Soil_Moisture_m3_m3"), 3
        )

        properties["_hover_ndvi"] = format_hover_value(
            record.get("NDVI"), 3
        )

        properties["_hover_river_distance"] = format_hover_value(
            record.get("Nearest_River_Distance_Meters")
        )

        properties["_hover_water_source"] = str(water_source)

        properties["_hover_earthquake_count"] = format_hover_value(
            record.get("Earthquakes_within_100km"), 0
        )

        properties["_hover_earthquake_distance"] = format_hover_value(
            record.get("Nearest_Earthquake_Distance_km")
        )

        properties["_hover_max_magnitude"] = format_hover_value(
            record.get("Max_Magnitude_within_100km")
        )

        properties["_hover_historical_status"] = str(
            historical_record.get(
                "historical_evidence_status",
                "Unavailable",
            )
        )

        properties["_hover_documented_years"] = format_hover_value(
            historical_record.get("documented_years"), 0
        )

        properties["_hover_first_year"] = format_hover_value(
            historical_record.get("first_recorded_year"), 0
        )

        properties["_hover_last_year"] = format_hover_value(
            historical_record.get("last_recorded_year"), 0
        )

        properties["_hover_inventory_records"] = format_hover_value(
            historical_record.get("total_inventory_records"), 0
        )

        map_value = record.get(selected_metric)

        try:
            map_value = float(map_value)

            if not np.isfinite(map_value):
                map_value = None

        except (TypeError, ValueError):
            map_value = None

        properties["_map_value"] = map_value

    # Color districts by experimental screening category.

    screening_colors = {
        "Low": "#2ca25f",
        "Medium": "#fec44f",
        "High": "#de2d26",
        "Insufficient Data": "#bdbdbd",
    }

    def district_style(feature):

        category = feature["properties"].get(
            "_hover_screening_category",
            "Insufficient Data"
        )

        fill = screening_colors.get(category, "#bdbdbd")

        return {
            "fillColor": fill,
            "color": "#555555",
            "weight": 0.45,
            "fillOpacity": 0.72,
        }

    # Create India map.

    india_map = folium.Map(
        location=[22.5, 79.0],
        zoom_start=5,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    folium.GeoJson(
        map_geojson,
        name="Experimental District Screening",
        style_function=district_style,
        highlight_function=lambda feature: {
            "weight": 2.5,
            "color": "#000000",
            "fillOpacity": 0.9,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=tooltip_fields,
            aliases=tooltip_aliases,
            localize=True,
            sticky=False,
        ),
    ).add_to(india_map)

    # Add legend for experimental screening categories.
    legend_html = """
    <div style="
        position: fixed;
        bottom: 35px;
        left: 35px;
        z-index: 9999;
        background-color: white;
        border: 2px solid #777;
        border-radius: 6px;
        padding: 10px 14px;
        font-size: 13px;
        color: #222;
    ">
        <b>Experimental Screening Category</b><br>
        <span style="color:#2ca25f;">&#9632;</span> Low<br>
        <span style="color:#fec44f;">&#9632;</span> Medium<br>
        <span style="color:#de2d26;">&#9632;</span> High<br>
        <span style="color:#bdbdbd;">&#9632;</span> Insufficient Data
    </div>
    """

    from branca.element import Element
    india_map.get_root().html.add_child(Element(legend_html))

    # Summary metrics.

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total District Records",
        len(environment),
    )

    col2.metric(
        "Available Measurements",
        int(all_values.notna().sum()),
    )

    col3.metric(
        "Missing Measurements",
        int(all_values.isna().sum()),
    )

    st_folium(
        india_map,
        width=1100,
        height=650,
        returned_objects=[],
    )

    st.caption(
        "Grey districts indicate unavailable measurements. "
        "Map colors represent the selected environmental variable, "
        "not landslide risk or TabNet predictions."
    )

    st.subheader("Environmental Dataset")

    display_columns = [
        "District",
        "State",
        "Date",
        "Rainfall_mm_Daily",
        "Slope_Angle_Degrees",
        "Soil_Moisture_m3_m3",
        "NDVI",
        "Elevation_Meters",
        "Nearest_River_Distance_Meters",
        "Water_Data_Source",
        "Earthquakes_within_100km",
        "Nearest_Earthquake_Distance_km",
        "Max_Magnitude_within_100km",
    ]

    st.dataframe(
        environment[display_columns],
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        label="Download Environmental Dataset (CSV)",
        data=environment.to_csv(index=False).encode("utf-8"),
        file_name="district_environmental_data.csv",
        mime="text/csv",
    )

    st.caption(
        "Environmental measurements have different definitions, "
        "spatial representations and observation periods. They have "
        "not been validated as equivalent to the Kaggle model inputs."
    )


# ==================================================
# MODULE 2: TABNET DEMONSTRATION
# ==================================================

elif section == "TabNet Prediction Demonstration":

    st.header("TabNet Model Demonstration")

    st.write(
        "This module demonstrates the saved TabNet model using "
        "the original Kaggle held-out test dataset."
    )

    st.warning(
        "Research limitation: The Kaggle dataset documentation "
        "states that the data were generated for research purposes. "
        "The dataset also shows strong feature-target separation. "
        "Results here must not be interpreted as real-world "
        "landslide prediction accuracy or operational warning levels."
    )

    try:

        model = load_tabnet()

        X_test, y_test, feature_names = load_test_data()

        predictions = model.predict(
            X_test.values
        ).reshape(-1)

        probabilities = model.predict_proba(
            X_test.values
        )

    except Exception as error:

        st.error(
            f"TabNet loading or prediction failed: {error}"
        )

        st.stop()

    if len(X_test) != len(y_test):
        st.error(
            "Test feature and target record counts do not match."
        )
        st.stop()

    if probabilities.shape[1] < 2:
        st.error(
            "The model did not return two class probabilities."
        )
        st.stop()

    # Evaluation metrics.

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    st.subheader(
        "Model Evaluation on Kaggle Test Dataset"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%",
    )

    c2.metric(
        "Precision",
        f"{precision * 100:.2f}%",
    )

    c3.metric(
        "Recall",
        f"{recall * 100:.2f}%",
    )

    c4.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%",
    )

    st.warning(
        "These metrics describe performance on the Kaggle test "
        "dataset only. They do not establish generalization to "
        "real locations, different data sources, or future events."
    )

    st.subheader("Confusion Matrix")

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    st.dataframe(
        pd.DataFrame(
            matrix,
            index=[
                "Actual 0 (No landslide)",
                "Actual 1 (Landslide)",
            ],
            columns=[
                "Predicted 0",
                "Predicted 1",
            ],
        ),
        width="stretch",
    )

    st.subheader(
        "Individual Test Record Demonstration"
    )

    selected_record = st.slider(
        "Select test record",
        min_value=0,
        max_value=len(X_test) - 1,
        value=0,
    )

    predicted_class = int(
        predictions[selected_record]
    )

    actual_class = int(
        y_test[selected_record]
    )

    # Display experimental class demonstration only.
    # No landslide probability is displayed.

    label_0 = "No landslide (Class 0)"
    label_1 = "Landslide (Class 1)"

    p1, p2 = st.columns(2)

    p1.metric(
        "Actual Class",
        label_1 if actual_class == 1 else label_0,
    )

    p2.metric(
        "Predicted Class",
        label_1 if predicted_class == 1 else label_0,
    )

    st.subheader("Input Feature Values")

    feature_values = pd.DataFrame(
        {
            "Feature": feature_names,
            "Scaled Value": X_test.iloc[
                selected_record
            ].values,
        }
    )

    st.dataframe(
        feature_values,
        width="stretch",
        hide_index=True,
    )

    st.subheader("First 20 Test Predictions")

    result_table = pd.DataFrame(
        {
            "Actual Class": y_test[:20],
            "Predicted Class": predictions[:20],
        }
    )

    st.dataframe(
        result_table,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "The selected record comes from the original held-out "
        "Kaggle test dataset. It is not an observation from an "
        "Indian district."
    )



# ==================================================
# MODULE 3: HISTORICAL LANDSLIDE INVENTORY EVIDENCE
# ==================================================

elif section == "Historical Landslide Inventory Evidence Map":

    st.header("Historical Landslide Inventory Evidence Map")

    st.write(
        "Explore districts with documented historical landslide "
        "inventory evidence in the prepared GSI dataset."
    )

    st.warning(
        "Important: This map displays historical inventory evidence, "
        "not current landslide risk, susceptibility, or predictions. "
        "Grey districts have no matched inventory evidence in this "
        "dataset. This does not mean that landslides never occurred "
        "there or that those districts are safe."
    )

    try:
        historical = load_historical_evidence()

        required_columns = [
            "State",
            "District",
            "Latitude",
            "Longitude",
            "documented_years",
            "first_recorded_year",
            "last_recorded_year",
            "total_inventory_records",
            "historical_evidence_status",
        ]

        missing = [
            column for column in required_columns
            if column not in historical.columns
        ]

        if missing:
            st.error(
                "Historical evidence file is missing columns: "
                + ", ".join(missing)
            )
            st.stop()

        if len(historical) != 733:
            st.error(
                "Expected 733 district records, but found "
                + str(len(historical))
            )
            st.stop()

    except Exception as error:
        st.error(f"Could not load historical evidence data: {error}")
        st.stop()

    documented = historical[
        historical["historical_evidence_status"]
        == "Documented historical evidence"
    ]

    unknown = historical[
        historical["historical_evidence_status"]
        == "Unknown — no matched inventory evidence"
    ]

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Total Districts", len(historical))
    metric2.metric("Documented Districts", len(documented))
    metric3.metric("Unknown Districts", len(unknown))

    st.subheader("District Historical Evidence Map")

    st.markdown(
        "**Legend:** "
        "<span style='color:#15803d;'>●</span> "
        "Documented historical evidence &nbsp;&nbsp; "
        "<span style='color:#9ca3af;'>●</span> "
        "Unknown — no matched inventory evidence",
        unsafe_allow_html=True,
    )

    historical_map = folium.Map(
        location=[22.5, 79.0],
        zoom_start=5,
        tiles="OpenStreetMap",
    )

    for _, row in historical.iterrows():

        is_documented = (
            row["historical_evidence_status"]
            == "Documented historical evidence"
        )

        marker_color = "#15803d" if is_documented else "#9ca3af"

        if is_documented:
            tooltip_text = (
                f"{row['District']}, {row['State']} | "
                f"Documented years: {int(row['documented_years'])} | "
                f"First year: {int(row['first_recorded_year'])} | "
                f"Last year: {int(row['last_recorded_year'])} | "
                f"Inventory records: {int(row['total_inventory_records'])}"
            )
        else:
            tooltip_text = (
                f"{row['District']}, {row['State']} | "
                "Unknown — no matched inventory evidence"
            )

        folium.CircleMarker(
            location=[
                float(row["Latitude"]),
                float(row["Longitude"]),
            ],
            radius=5,
            color=marker_color,
            fill=True,
            fill_color=marker_color,
            fill_opacity=0.8,
            weight=1,
            tooltip=folium.Tooltip(tooltip_text),
        ).add_to(historical_map)

    st_folium(
        historical_map,
        width=1100,
        height=650,
        returned_objects=[],
    )

    st.caption(
        "Markers represent district-centre coordinates, not district "
        "boundaries. Historical evidence is based on the prepared "
        "GSI inventory dataset covering candidate years 2005–2026."
    )

    st.subheader("Historical Evidence Dataset")

    display_columns = [
        "State",
        "District",
        "documented_years",
        "first_recorded_year",
        "last_recorded_year",
        "total_inventory_records",
        "historical_evidence_status",
    ]

    st.dataframe(
        historical[display_columns],
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        label="Download Historical Evidence Dataset (CSV)",
        data=historical.to_csv(index=False).encode("utf-8"),
        file_name="GSI_historical_evidence_map_733.csv",
        mime="text/csv",
    )




# ==================================================
# MODULE 4: EXPERIMENTAL EVENT-CONTROL DEMONSTRATION
# ==================================================

elif section == "Experimental Event-Control Demonstration":

    import joblib

    st.header("Experimental Historical Event-Control Demonstration")

    st.warning(
        "This is an experimental historical event-control demonstration. "
        "The output is an uncalibrated model score, NOT a landslide "
        "probability, future prediction, or operational warning. "
        "Candidate controls are not confirmed negative observations."
    )

    model_path = os.path.join(
        PROJECT_PATH, "models",
        "experimental_event_control_logistic_regression.joblib"
    )

    metadata_path = os.path.join(
        PROJECT_PATH, "models",
        "experimental_event_control_model_metadata.json"
    )

    if not os.path.isfile(model_path) or not os.path.isfile(metadata_path):
        st.error("Experimental model or metadata file is missing.")
        st.stop()

    try:
        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        model = joblib.load(model_path)

        rainfall = st.number_input(
            "Previous 1-day rainfall (mm)",
            min_value=0.0,
            max_value=500.0,
            value=20.0,
            step=1.0
        )

        input_data = pd.DataFrame({
            "Rainfall_Previous_1d_mm": [rainfall]
        })

        score = float(model.predict_proba(input_data)[0, 1])

        st.metric("Experimental Model Score", f"{score:.4f}")

        st.caption(
            "This score is not a calibrated probability and must not "
            "be interpreted as future district landslide risk."
        )

        st.subheader("Historical Validation Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Mean ROC-AUC",
            f"{metadata['cross_validation_mean_roc_auc']:.4f}"
        )

        col2.metric(
            "Balanced Accuracy",
            f"{metadata['cross_validation_mean_balanced_accuracy']:.4f}"
        )

        col3.metric(
            "Pairwise Ranking",
            f"{metadata['pairwise_ranking_accuracy_percent']:.2f}%"
        )

        ci = metadata["pairwise_bootstrap_95_ci_percent"]

        st.write(
            f"Pairwise ranking bootstrap 95% CI: "
            f"{ci[0]:.2f}% – {ci[1]:.2f}%"
        )

        st.write("Validation:", metadata["validation_method"])
        st.write("Training observations:", metadata["training_observations"])
        st.write("Matched pairs:", metadata["matched_pairs"])

        st.subheader("Research Limitations")

        for limitation in metadata["limitations"]:
            st.write("- " + limitation)

        st.info(
            "This module is separate from the TabNet model and "
            "Indian district monitoring map. It does not generate "
            "district-level predictions."
        )

    except Exception as error:
        st.error(f"Experimental demonstration failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Final-Year Academic Prototype | TabNet-Based Deep Learning "
    "for Earthquake-Induced Landslide Prediction"
)
