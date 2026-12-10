import numpy as np
import requests
import pandas as pd
import time
import os
import joblib

'''NHANES DATASET CREATION'''
BASE_DIR = "../Dataset/Testing_Dataset"
OUTPUT_FILE = os.path.join(BASE_DIR, "NHANES_External_Test_Clean.csv")
if not os.path.exists(OUTPUT_FILE):
    def read_file(filename):
        path = os.path.join(BASE_DIR, filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".csv":
            try:
                return pd.read_csv(path, encoding="utf-8", low_memory=False)
            except UnicodeDecodeError:
                return pd.read_csv(path, encoding="latin1", low_memory=False)
        elif ext in [".xlsx", ".xls"]:
            return pd.read_excel(path)
        else:
            raise ValueError(f"Unsupported file format: {filename}")

    print("=" * 80)
    print("LOADING NHANES FILES")
    print("=" * 80)

    demographic = read_file("demographic.csv")
    examination = read_file("examination.csv")
    labs = read_file("labs.csv")
    questionnaire = read_file("questionnaire.csv")

    print("Demographic:", demographic.shape)
    print("Examination:", examination.shape)
    print("Labs:", labs.shape)
    print("Questionnaire:", questionnaire.shape)

    for df in [demographic, examination, labs, questionnaire]:
        if "SEQN" not in df.columns:
            raise ValueError("SEQN column is missing from one of the NHANES files.")

    demographic = demographic.drop_duplicates("SEQN")
    examination = examination.drop_duplicates("SEQN")
    labs = labs.drop_duplicates("SEQN")
    questionnaire = questionnaire.drop_duplicates("SEQN")

    demo_cols = ["SEQN","RIDAGEYR","RIAGENDR","RIDRETH3","RIDEXMON","INDFMPIR"]
    exam_cols = ["SEQN","BMXWT","BMXHT","BMXBMI","BMXWAIST","BPXPLS","BPXSY1","BPXDI1"]
    lab_cols = ["SEQN","LBXSGL","LBXSCH","LBXTR","LBDHD","LBDLDL","LBXSUA","LBXSAL","LBXSCR","LBXHGB","LBXHCT","LBXWBCSI"]

    demo_cols = [c for c in demo_cols if c in demographic.columns]
    exam_cols = [c for c in exam_cols if c in examination.columns]
    lab_cols = [c for c in lab_cols if c in labs.columns]

    demo = demographic[demo_cols].copy()
    exam = examination[exam_cols].copy()
    lab = labs[lab_cols].copy()

    print("\nSelected demographic columns:", demo.columns.tolist())
    print("Selected examination columns:", exam.columns.tolist())
    print("Selected laboratory columns:", lab.columns.tolist())

    df = demo.merge(exam,on="SEQN",how="left")
    df = df.merge(lab,on="SEQN",how="left")

    questionnaire_features = ["SEQN","DIQ010","BPQ020","SMQ020","PAQ605","PAQ620","PAQ635","PAQ650","PAQ665"]

    questionnaire_features = [c for c in questionnaire_features if c in questionnaire.columns]

    questionnaire_selected = questionnaire[questionnaire_features].copy()

    df = df.merge(questionnaire_selected,on="SEQN",how="left")

    rename_map = {
        "RIDAGEYR":"Age",
        "RIAGENDR":"Gender",
        "RIDRETH3":"Race_Ethnicity",
        "RIDEXMON":"Exam_Season",
        "INDFMPIR":"Income_Poverty_Ratio",
        "BMXWT":"Weight",
        "BMXHT":"Height",
        "BMXBMI":"BMI",
        "BMXWAIST":"Waist_Circumference",
        "BPXPLS":"Pulse",
        "BPXSY1":"Systolic_BP",
        "BPXDI1":"Diastolic_BP",
        "LBXSGL":"Glucose",
        "LBXSCH":"Total_Cholesterol",
        "LBXTR":"Triglycerides",
        "LBDHD":"HDL",
        "LBDLDL":"LDL",
        "LBXSUA":"Uric_Acid",
        "LBXSAL":"Albumin",
        "LBXSCR":"Creatinine",
        "LBXHGB":"Hemoglobin",
        "LBXHCT":"Hematocrit",
        "LBXWBCSI":"White_Blood_Cell",
        "DIQ010":"Diabetes",
        "BPQ020":"Hypertension",
        "SMQ020":"Smoking",
        "PAQ605":"Physical_Activity_1",
        "PAQ620":"Physical_Activity_2",
        "PAQ635":"Physical_Activity_3",
        "PAQ650":"Physical_Activity_4",
        "PAQ665":"Physical_Activity_5"
    }

    df = df.rename(columns=rename_map)

    numeric_columns = df.columns[df.columns != "SEQN"]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col],errors="coerce")

    df = df.replace([777,888,999,7777,8888,9999,77777,88888,99999],np.nan)

    df["Gender"] = df["Gender"].map({1:"Male",2:"Female"})

    df["Exam_Season"] = df["Exam_Season"].map({1:"November-April",2:"May-October"})

    df = df.drop_duplicates("SEQN")

    print("\n" + "=" * 80)
    print("FINAL NHANES EXTERNAL DATASET")
    print("=" * 80)

    print("Shape:",df.shape)
    print("Missing values:")
    print(df.isnull().sum())

    df.to_csv(OUTPUT_FILE,index=False)

    print("\nSaved:")
    print(OUTPUT_FILE)
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nFinal columns:")
    print(df.columns.tolist())

    print("\nProcess completed successfully.")

'''OpenAQ's Dataset'''
OUTPUT_DIR = "../Dataset/Testing_Dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "OpenAQ_External_Test_Clean.csv")
if not os.path.exists(OUTPUT_FILE):
    # =============================================================================
    # CONFIGURATION
    # =============================================================================

    OPENAQ_API_KEY="88b2ad90a339206a8c9760b69c65bbba4a0a30b6bc9b27bd0f744a447bcdc204"

    if not OPENAQ_API_KEY:
        raise SystemExit(
            "OPENAQ_API_KEY is not set. "
            "Set a new OpenAQ API key as an environment variable."
        )

    BASE_URL = "https://api.openaq.org/v3"
    LOCATIONS_URL = f"{BASE_URL}/locations"
    HOURS_URL = f"{BASE_URL}/sensors/{{sensor_id}}/hours"

    HEADERS = {
        "Accept": "application/json",
        "X-API-Key": OPENAQ_API_KEY,
    }

    PARAMETERS = [
        "pm25",
        "pm10",
        "o3",
        "no2",
        "so2",
        "co",
    ]

    PARAMETER_MAPPING = {
        "pm25": "PM2_5",
        "pm2.5": "PM2_5",
        "pm2_5": "PM2_5",
        "pm10": "PM10",
        "o3": "O3",
        "no2": "NO2",
        "so2": "SO2",
        "co": "CO",
    }

    REQUIRED_POLLUTANTS = [
        "PM2_5",
        "PM10",
        "O3",
        "NO2",
        "SO2",
        "CO",
    ]

    START_DATE = "2025-11-01T00:00:00Z"
    END_DATE = "2025-11-30T23:59:59Z"

    LOCATION_PAGE_SIZE = 100
    MEASUREMENT_PAGE_SIZE = 1000

    REQUEST_TIMEOUT = 30
    REQUEST_DELAY = 0.15
    MAX_RETRIES = 5

    # Existing Delhi locations from your output
    TARGET_LOCATION_IDS = {
        17,  # R K Puram
        50,  # Punjabi Bagh
    }

    # Used as a fallback if location IDs change
    TARGET_LOCATION_NAMES = {
        "r k puram",
        "rk puram",
        "punjabi bagh",
    }


    # =============================================================================
    # API FUNCTIONS
    # =============================================================================

    def openaq_request(url, params=None):
        """Send a GET request with retry handling."""
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.get(
                    url,
                    params=params,
                    headers=HEADERS,
                    timeout=REQUEST_TIMEOUT,
                )

                if response.status_code == 200:
                    return response

                if response.status_code in (401, 403):
                    raise RuntimeError(
                        f"OpenAQ authentication failed with HTTP "
                        f"{response.status_code}. "
                        "Check your API key."
                    )

                if response.status_code == 429:
                    wait_time = min(30, 3 * attempt)
                    print(
                        f"Rate limited. Waiting {wait_time} seconds..."
                    )
                    time.sleep(wait_time)
                    continue

                if response.status_code >= 500:
                    wait_time = 2 * attempt
                    print(
                        f"Server error {response.status_code}. "
                        f"Retrying in {wait_time} seconds..."
                    )
                    time.sleep(wait_time)
                    continue

                print(
                    f"HTTP error {response.status_code}: "
                    f"{response.text[:500]}"
                )
                return None

            except requests.exceptions.RequestException as error:
                print(
                    f"Request error: {error} "
                    f"(attempt {attempt}/{MAX_RETRIES})"
                )

                if attempt < MAX_RETRIES:
                    time.sleep(2 * attempt)

        return None


    def get_json(url, params=None):
        response = openaq_request(url, params)

        if response is None:
            return None

        try:
            return response.json()
        except ValueError as error:
            print(f"JSON decoding error: {error}")
            return None


    # =============================================================================
    # HELPER FUNCTIONS
    # =============================================================================

    def normalize_parameter(value):
        """Convert an OpenAQ parameter object/string to standard output name."""
        if isinstance(value, dict):
            value = (
                value.get("name")
                or value.get("displayName")
                or value.get("id")
            )

        if value is None:
            return None

        value = str(value).strip().lower()
        return PARAMETER_MAPPING.get(value)


    def normalize_text(value):
        if value is None:
            return ""

        return (
            str(value)
            .strip()
            .lower()
            .replace("-", " ")
            .replace("_", " ")
        )


    def get_coordinates(location):
        coordinates = location.get("coordinates") or {}

        latitude = coordinates.get("latitude")
        longitude = coordinates.get("longitude")

        if latitude is None or longitude is None:
            geometry = location.get("geometry") or {}

            if geometry.get("type") == "Point":
                values = geometry.get("coordinates") or []

                if len(values) >= 2:
                    longitude = values[0]
                    latitude = values[1]

        return latitude, longitude


    def extract_record_timestamp(record):
        """Extract the timestamp from different OpenAQ response formats."""
        period = record.get("period") or {}
        datetime_from = period.get("datetimeFrom") or {}

        timestamp = (
            datetime_from.get("utc")
            or datetime_from.get("local")
            or record.get("datetime")
            or record.get("date")
        )

        return timestamp


    # =============================================================================
    # STEP 1: TEST API
    # =============================================================================

    print("=" * 80)
    print("OPENAQ EXTERNAL TESTING DATASET CREATION")
    print("=" * 80)

    print("\nSTEP 1: TESTING OPENAQ API")

    test_result = get_json(
        LOCATIONS_URL,
        {
            "limit": 1,
            "page": 1,
        },
    )

    if test_result is None:
        raise SystemExit("OpenAQ API test failed.")

    print("OpenAQ API authentication successful.")


    # =============================================================================
    # STEP 2: FIND INDIAN LOCATIONS
    # =============================================================================

    print("\nSTEP 2: FINDING INDIAN LOCATIONS")

    all_locations = []
    page = 1

    while True:
        print(f"Requesting India locations page {page}...")

        result = get_json(
            LOCATIONS_URL,
            {
                "limit": LOCATION_PAGE_SIZE,
                "page": page,
                "country_id": "IN",
            },
        )

        if result is None:
            raise SystemExit(
                f"Location request failed on page {page}."
            )

        page_locations = result.get("results") or []

        if not page_locations:
            print("No more locations returned.")
            break

        all_locations.extend(page_locations)

        metadata = result.get("meta") or {}
        total_found = metadata.get("found")

        print(
            f"Page {page}: {len(page_locations)} locations | "
            f"Total collected: {len(all_locations)} | "
            f"API total: {total_found}"
        )

        if isinstance(total_found, int):
            if page * LOCATION_PAGE_SIZE >= total_found:
                break

        if len(page_locations) < LOCATION_PAGE_SIZE:
            break

        page += 1
        time.sleep(REQUEST_DELAY)

    print(
        f"\nIndian locations received: "
        f"{len(all_locations)}"
    )

    if not all_locations:
        raise SystemExit(
            "No Indian locations were returned by OpenAQ."
        )


    # =============================================================================
    # STEP 3: FIND TARGET LOCATIONS
    # =============================================================================

    print("\nSTEP 3: FINDING R K PURAM AND PUNJABI BAGH")

    TARGET_LOCATION_IDS = {
        17,  # R K Puram, Delhi - DPCC
        50,  # Punjabi Bagh, Delhi - DPCC
    }

    TARGET_LOCATION_NAMES = [
        "r k puram",
        "rk puram",
        "punjabi bagh",
    ]

    target_locations = {}


    for location in all_locations:
        location_id = location.get("id")

        if location_id is None:
            continue

        location_id = int(location_id)

        location_name = normalize_text(
            location.get("name")
        )

        locality = normalize_text(
            location.get("locality")
        )

        city = normalize_text(
            location.get("city")
        )

        provider = normalize_text(
            location.get("provider")
        )

        owner = normalize_text(
            location.get("owner")
        )

        searchable_text = " ".join(
            [
                location_name,
                locality,
                city,
                provider,
                owner,
            ]
        )

        matches_id = location_id in TARGET_LOCATION_IDS

        matches_name = any(
            target_name in searchable_text
            for target_name in TARGET_LOCATION_NAMES
        )

        if matches_id or matches_name:
            target_locations[location_id] = location


    print(
        f"Target locations found: "
        f"{len(target_locations)}"
    )

    if not target_locations:
        print("\nAvailable location names containing Delhi-related text:")

        for location in all_locations:
            location_name = normalize_text(
                location.get("name")
            )

            locality = normalize_text(
                location.get("locality")
            )

            city = normalize_text(
                location.get("city")
            )

            searchable_text = " ".join(
                [
                    location_name,
                    locality,
                    city,
                ]
            )

            if (
                "delhi" in searchable_text
                or "puram" in searchable_text
                or "bagh" in searchable_text
            ):
                print(
                    f"ID: {location.get('id')} | "
                    f"Name: {location.get('name')} | "
                    f"Locality: {location.get('locality')} | "
                    f"City: {location.get('city')}"
                )

        raise SystemExit(
            "No R K Puram or Punjabi Bagh locations found."
        )


    for location_id, location in target_locations.items():
        print(
            f"Location ID: {location_id} | "
            f"Name: {location.get('name')} | "
            f"Locality: {location.get('locality')}"
        )

    # =============================================================================
    # STEP 4: COLLECT SENSORS
    # =============================================================================

    print("\nSTEP 4: COLLECTING RELEVANT SENSORS")

    sensor_rows = []

    for location_id, location in target_locations.items():
        latitude, longitude = get_coordinates(location)

        country = location.get("country") or {}
        sensors = location.get("sensors") or []

        for sensor in sensors:
            sensor_id = sensor.get("id")

            if sensor_id is None:
                continue

            parameter = normalize_parameter(
                sensor.get("parameter")
            )

            if parameter is None:
                continue

            sensor_rows.append(
                {
                    "Sensor_ID": int(sensor_id),
                    "Location_ID": int(location_id),
                    "Location_Name": location.get("name"),
                    "Locality": location.get("locality"),
                    "Country": country.get("code", "IN"),
                    "Parameter": parameter,
                    "Latitude": latitude,
                    "Longitude": longitude,
                }
            )

    sensors_df = pd.DataFrame(sensor_rows)

    if sensors_df.empty:
        raise SystemExit(
            "No relevant pollutant sensors were found."
        )

    sensors_df = sensors_df.drop_duplicates(
        subset=["Sensor_ID"]
    ).reset_index(drop=True)

    print(f"Relevant sensors found: {len(sensors_df)}")
    print(sensors_df["Parameter"].value_counts())


    # =============================================================================
    # STEP 5: FIND ACTIVE SENSORS
    # =============================================================================

    print("\nSTEP 5: FINDING ACTIVE SENSORS")

    active_sensor_rows = []

    for parameter in PARAMETERS:
        parameter_sensors = sensors_df[
            sensors_df["Parameter"].str.lower() == parameter
        ].copy()

        if parameter_sensors.empty:
            print(f"{parameter}: no sensors")
            continue

        active_count = 0

        for _, sensor in parameter_sensors.iterrows():
            sensor_id = int(sensor["Sensor_ID"])

            print(
                f"Testing sensor: {sensor_id} | "
                f"{parameter}"
            )

            result = get_json(
                HOURS_URL.format(sensor_id=sensor_id),
                {
                    "datetime_from": START_DATE,
                    "datetime_to": END_DATE,
                    "limit": 1,
                    "page": 1,
                },
            )

            if result is None:
                print("  REQUEST FAILED")
                continue

            records = result.get("results") or []

            if records:
                active_sensor_rows.append(sensor.to_dict())
                active_count += 1
                print("  ACTIVE")
            else:
                print("  NO DATA")

            if active_count >= 2:
                break

            time.sleep(REQUEST_DELAY)

        print(
            f"{parameter}: "
            f"{active_count} active sensor(s)"
        )

    active_sensors_df = pd.DataFrame(active_sensor_rows)

    if active_sensors_df.empty:
        raise SystemExit(
            "No active sensors found in the requested period."
        )

    print("\nACTIVE SENSORS SELECTED:")
    print(
        active_sensors_df[
            [
                "Sensor_ID",
                "Location_ID",
                "Location_Name",
                "Parameter",
            ]
        ].to_string(index=False)
    )


    # =============================================================================
    # STEP 6: DOWNLOAD MEASUREMENTS
    # =============================================================================

    print("\nSTEP 6: DOWNLOADING TESTING DATA")

    all_data = []
    download_log = []

    for _, sensor in active_sensors_df.iterrows():
        sensor_id = int(sensor["Sensor_ID"])
        parameter = sensor["Parameter"]

        print("\n" + "-" * 80)
        print(f"Sensor: {sensor_id}")
        print(f"Location: {sensor['Location_Name']}")
        print(f"Parameter: {parameter}")
        print("-" * 80)

        page = 1
        total_records = 0
        status = "NO_DATA"
        error_message = ""

        while True:
            result = get_json(
                HOURS_URL.format(sensor_id=sensor_id),
                {
                    "datetime_from": START_DATE,
                    "datetime_to": END_DATE,
                    "limit": MEASUREMENT_PAGE_SIZE,
                    "page": page,
                },
            )

            if result is None:
                status = "REQUEST_FAILED"
                error_message = "Measurement request failed."
                break

            records = result.get("results") or []

            if not records:
                break

            for record in records:
                value = pd.to_numeric(
                    record.get("value"),
                    errors="coerce",
                )

                timestamp = extract_record_timestamp(record)

                coordinates = record.get("coordinates") or {}

                latitude = coordinates.get(
                    "latitude",
                    sensor["Latitude"],
                )

                longitude = coordinates.get(
                    "longitude",
                    sensor["Longitude"],
                )

                all_data.append(
                    {
                        "Sensor_ID": sensor_id,
                        "Location_ID": sensor["Location_ID"],
                        "Location_Name": sensor["Location_Name"],
                        "Locality": sensor["Locality"],
                        "Country": sensor["Country"],
                        "Parameter": parameter,
                        "Value": value,
                        "Date": timestamp,
                        "Latitude": latitude,
                        "Longitude": longitude,
                    }
                )

            total_records += len(records)
            status = "SUCCESS"

            print(
                f"Page: {page} | "
                f"Records: {len(records)} | "
                f"Total: {total_records}"
            )

            metadata = result.get("meta") or {}
            total_found = metadata.get("found")

            if isinstance(total_found, int):
                if page * MEASUREMENT_PAGE_SIZE >= total_found:
                    break

            if len(records) < MEASUREMENT_PAGE_SIZE:
                break

            page += 1
            time.sleep(REQUEST_DELAY)

        download_log.append(
            {
                "Sensor_ID": sensor_id,
                "Location_ID": sensor["Location_ID"],
                "Location_Name": sensor["Location_Name"],
                "Parameter": parameter,
                "Records_Downloaded": total_records,
                "Status": status,
                "Error": error_message,
            }
        )

        print(f"STATUS: {status}")
        print(f"RECORDS: {total_records}")

    print("\nDOWNLOAD SUMMARY")

    download_log_df = pd.DataFrame(download_log)

    if not download_log_df.empty:
        print(download_log_df.to_string(index=False))

    print(f"\nTotal downloaded records: {len(all_data)}")

    if not all_data:
        raise SystemExit(
            "No OpenAQ measurement records were downloaded."
        )


    # =============================================================================
    # STEP 7: CLEAN AND AGGREGATE DAILY DATA
    # =============================================================================

    print("\nSTEP 7: CREATING DAILY POLLUTION DATA")

    df = pd.DataFrame(all_data)

    print(f"Raw shape: {df.shape}")

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce",
        utc=True,
    )

    df["Value"] = pd.to_numeric(
        df["Value"],
        errors="coerce",
    )

    df["Parameter"] = df["Parameter"].apply(
        normalize_parameter
    )

    df = df.dropna(
        subset=[
            "Date",
            "Value",
            "Parameter",
        ]
    ).copy()

    df = df.drop_duplicates().reset_index(drop=True)

    print(f"Clean raw shape: {df.shape}")

    if df.empty:
        raise SystemExit(
            "No valid records remain after cleaning."
        )

    # Convert UTC timestamps to Indian local date.
    df["Date"] = (
        df["Date"]
        .dt.tz_convert("Asia/Kolkata")
        .dt.normalize()
        .dt.tz_localize(None)
    )

    # Apply the requested calendar-date filter.
    start_date = pd.Timestamp("2025-11-01")
    end_date = pd.Timestamp("2025-11-30")

    df = df[
        df["Date"].between(start_date, end_date)
    ].copy()

    if df.empty:
        raise SystemExit(
            "No records remain after date filtering."
        )

    daily_group_columns = [
        "Location_ID",
        "Location_Name",
        "Locality",
        "Country",
        "Latitude",
        "Longitude",
        "Date",
        "Parameter",
    ]

    daily_df = (
        df.groupby(
            daily_group_columns,
            dropna=False,
            as_index=False,
        )["Value"]
        .mean()
    )

    print(f"Daily shape: {daily_df.shape}")

    print("\nPollutant diagnostic:")

    for parameter in PARAMETERS:
        parameter_df = daily_df[
            daily_df["Parameter"].str.lower() == parameter
        ]

        if parameter_df.empty:
            print(f"{parameter.upper():6s}: NO DATA")
        else:
            print(
                f"{parameter.upper():6s}: "
                f"Rows={len(parameter_df)} | "
                f"Locations={parameter_df['Location_ID'].nunique()} | "
                f"Dates={parameter_df['Date'].nunique()} | "
                f"From={parameter_df['Date'].min().date()} | "
                f"To={parameter_df['Date'].max().date()}"
            )


    # =============================================================================
    # STEP 8: CREATE WIDE DATASET
    # =============================================================================

    print("\nSTEP 8: CREATING WIDE TESTING DATASET")

    index_columns = [
        "Location_ID",
        "Location_Name",
        "Locality",
        "Country",
        "Latitude",
        "Longitude",
        "Date",
    ]

    # Parameter names are already normalized to PM2_5, PM10, O3, NO2, SO2, CO.
    final_df = daily_df.pivot_table(
        index=index_columns,
        columns="Parameter",
        values="Value",
        aggfunc="mean",
        dropna=False,
    ).reset_index()

    final_df.columns.name = None

    # Add missing pollutant columns as NaN if a pollutant has no data.
    for pollutant in REQUIRED_POLLUTANTS:
        if pollutant not in final_df.columns:
            final_df[pollutant] = np.nan

    final_df = final_df[
        index_columns + REQUIRED_POLLUTANTS
    ].copy()

    final_df = final_df.sort_values(
        ["Date", "Location_ID"]
    ).reset_index(drop=True)


    # =============================================================================
    # STEP 9: VALIDATE FINAL DATASET
    # =============================================================================

    print("\nSTEP 9: FINAL OPENAQ TESTING DATASET")

    print(f"Final shape: {final_df.shape}")

    if final_df.empty:
        raise SystemExit(
            "FINAL OPENAQ TESTING DATASET IS EMPTY."
        )

    available_pollutants = [
        pollutant
        for pollutant in REQUIRED_POLLUTANTS
        if final_df[pollutant].notna().any()
    ]

    if not available_pollutants:
        raise SystemExit(
            "Final dataset has rows but no pollutant values."
        )

    print("\nPollutant availability:")

    for pollutant in REQUIRED_POLLUTANTS:
        print(
            f"{pollutant:6s}: "
            f"{final_df[pollutant].notna().sum()}"
        )

    print("\nUnique locations:")
    print(final_df["Location_ID"].nunique())

    print("\nDate from:")
    print(final_df["Date"].min())

    print("\nDate to:")
    print(final_df["Date"].max())

    print("\nMissing values:")
    print(final_df.isna().sum())


    # =============================================================================
    # STEP 10: SAVE FINAL DATASET
    # =============================================================================

    print("\nSTEP 10: SAVING FINAL DATASET")

    os.makedirs(
        os.path.dirname(OUTPUT_FILE) or ".",
        exist_ok=True,
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    if not os.path.exists(OUTPUT_FILE):
        raise SystemExit(
            "Final dataset file was not created."
        )

    saved_df = pd.read_csv(OUTPUT_FILE)

    if saved_df.empty:
        raise SystemExit(
            "Final dataset file was created but is empty."
        )

    print("\n" + "=" * 80)
    print("OPENAQ EXTERNAL TESTING DATASET SUCCESSFULLY CREATED")
    print("=" * 80)

    print(f"Final shape: {saved_df.shape}")
    print(
        "Available pollutants:",
        ", ".join(available_pollutants),
    )
    print(
        "Unique locations:",
        saved_df["Location_ID"].nunique(),
    )
    print("Date from:", saved_df["Date"].min())
    print("Date to:", saved_df["Date"].max())

    print("\nFirst 10 records:")
    print(saved_df.head(10).to_string(index=False))

    print("\nProcess completed successfully.")
'''NOAA DATASET'''
OUTPUT_DIR = "../Dataset/Testing_Dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "NOAA_Climate_External_Test_Clean.csv"
)
if not os.path.exists(OUTPUT_FILE):
    import time

    NOAA_TOKEN = "dhawncPoFPHFYuyRFimzDirbXofxbqho"

    BASE_URL = "https://www.ncei.noaa.gov/cdo-web/api/v2/data"

    START_DATE = "2025-01-01"
    END_DATE = "2025-12-31"

    # Only required climate variables
    DATATYPES = [
        "TMAX",
        "TMIN",
        "TAVG",
        "AWND",
        "PRCP"
    ]

    all_data = []

    print("=" * 80)
    print("STEP 1: DOWNLOADING NOAA DATA FOR INDIA")
    print("=" * 80)

    headers = {
        "token": NOAA_TOKEN
    }

    # India bounding box
    # South, West, North, East
    INDIA_BBOX = "6.0,68.0,37.0,97.5"

    for datatype in DATATYPES:

        print("\n" + "=" * 80)
        print("DOWNLOADING:", datatype)
        print("=" * 80)

        offset = 1

        while True:

            params = {
                "datasetid": "GHCND",
                "datatypeid": datatype,
                "startdate": START_DATE,
                "enddate": END_DATE,
                "units": "metric",
                "limit": 1000,
                "offset": offset,
                "includemetadata": "false",
                "extent": INDIA_BBOX
            }

            try:
                response = requests.get(
                    BASE_URL,
                    params=params,
                    headers=headers,
                    timeout=60
                )

            except requests.exceptions.RequestException as e:
                print("Request error:", e)
                break

            if response.status_code != 200:

                print(
                    "Request failed:",
                    response.status_code
                )

                print(
                    response.text[:1000]
                )

                break

            result = response.json()

            records = result.get(
                "results",
                []
            )

            if not records:
                break

            for r in records:

                all_data.append({
                    "Station_ID": r.get("station"),
                    "Date": r.get("date"),
                    "Data_Type": r.get("datatype"),
                    "Value": r.get("value"),
                    "Latitude": r.get("latitude"),
                    "Longitude": r.get("longitude"),
                    "Elevation": r.get("elevation"),
                    "Station_Name": r.get("name")
                })

            print(
                "Offset:",
                offset,
                "| Records:",
                len(records)
            )

            metadata = result.get(
                "metadata",
                {}
            )

            resultset = metadata.get(
                "resultset",
                {}
            )

            total_count = resultset.get(
                "count",
                0
            )

            if offset + 1000 >= total_count:
                break

            offset += 1000

            time.sleep(0.25)

    print("\n" + "=" * 80)
    print("CLEANING NOAA DATA")
    print("=" * 80)

    df = pd.DataFrame(
        all_data
    )

    print(
        "Raw Shape:",
        df.shape
    )

    if df.empty:

        print(
            "No NOAA records were downloaded."
        )

    else:

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce"
        )

        df["Value"] = pd.to_numeric(
            df["Value"],
            errors="coerce"
        )

        df["Latitude"] = pd.to_numeric(
            df["Latitude"],
            errors="coerce"
        )

        df["Longitude"] = pd.to_numeric(
            df["Longitude"],
            errors="coerce"
        )

        df["Elevation"] = pd.to_numeric(
            df["Elevation"],
            errors="coerce"
        )

        df = df.dropna(
            subset=[
                "Date",
                "Value"
            ]
        )

        df = df.drop_duplicates()

        df = df.sort_values(
            [
                "Date",
                "Station_ID",
                "Data_Type"
            ]
        )

        print(
            "Clean Shape:",
            df.shape
        )

        print("\n" + "=" * 80)
        print("NOAA DATA SUMMARY")
        print("=" * 80)

        print("\nMissing values:")
        print(
            df.isnull().sum()
        )

        print("\nData types:")
        print(
            df["Data_Type"].value_counts()
        )

        print("\nStations:")
        print(
            df["Station_ID"].nunique()
        )

        print("\nDate range:")
        print(
            "From:",
            df["Date"].min()
        )

        print(
            "To:",
            df["Date"].max()
        )

        print("\nLatitude range:")
        print(
            df["Latitude"].min(),
            "to",
            df["Latitude"].max()
        )

        print("\nLongitude range:")
        print(
            df["Longitude"].min(),
            "to",
            df["Longitude"].max()
        )

        df.to_csv(
            OUTPUT_FILE,
            index=False
        )

        print("\nSaved:")
        print(
            OUTPUT_FILE
        )

        print("\nFirst 5 rows:")
        print(
            df.head()
        )

    print("\n" + "=" * 80)
    print("NOAA PROCESS COMPLETED")
    print("=" * 80)
'''Combining Dataset'''
BASE_DIR = "../Dataset/Testing_Dataset"

NHANES_FILE = os.path.join(BASE_DIR, "NHANES_External_Test_Clean.csv")
OPENAQ_FILE = os.path.join(BASE_DIR, "OpenAQ_External_Test_Clean.csv")
NOAA_FILE = os.path.join(BASE_DIR, "NOAA_Climate_External_Test_Clean.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "External_Test_Dataset.csv")
if not os.path.exists(OUTPUT_FILE):
    TRAINING_FEATURES = [
        "Daily Ingested Water (L)",
        "Time of year (month)",
        "Cardiovascular disease history",
        "Dehydration",
        "Heat Index (HI)",
        "Diastolic BP",
        "Environmental temperature (C)",
        "Sickle Cell Trait (SCT)",
        "Systolic BP",
        "Weight (kg)",
        "Patient temperature",
        "Rectal temperature (deg C)",
        "Relative Humidity",
        "Exposure to sun",
        "BMI",
        "Exertional (1) vs classic (0)",
        "Barometric Pressure",
        "Heart / Pulse rate (b/min)",
        "Age",
        "Sweating",
        "Skin color (flushed/normal=1, pale=0.5, cyatonic=0)",
        "Strenuous exercise",
        "Nationality",
        "Sex",
        "Hot/dry skin",
        "Time of day"
    ]

    print("=" * 80)
    print("CREATING FINAL EXTERNAL TESTING DATASET")
    print("=" * 80)

    for file_path in [NHANES_FILE, OPENAQ_FILE, NOAA_FILE]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required file not found: {file_path}")

    # ============================================================================
    # STEP 1: LOAD THREE DATASETS
    # ============================================================================

    print("\nSTEP 1: LOADING THREE EXTERNAL DATASETS")

    nhanes = pd.read_csv(NHANES_FILE, low_memory=False)
    openaq = pd.read_csv(OPENAQ_FILE, low_memory=False)
    noaa = pd.read_csv(NOAA_FILE, low_memory=False)

    print("NHANES:", nhanes.shape)
    print("OpenAQ:", openaq.shape)
    print("NOAA:", noaa.shape)

    # ============================================================================
    # STEP 2: NORMALIZE COLUMN NAMES
    # ============================================================================

    nhanes.columns = nhanes.columns.str.strip()
    openaq.columns = openaq.columns.str.strip()
    noaa.columns = noaa.columns.str.strip()

    # ============================================================================
    # STEP 3: NHANES PATIENT DATA
    # ============================================================================

    print("\nSTEP 2: PREPARING NHANES PATIENT DATA")

    patient = pd.DataFrame()

    if "SEQN" in nhanes.columns:
        patient["SEQN"] = nhanes["SEQN"]
    else:
        patient["SEQN"] = np.arange(1, len(nhanes) + 1)

    # Direct mappings from your NHANES preparation
    nhanes_mapping = {
        "Age": "Age",
        "Gender": "Sex",
        "Weight": "Weight (kg)",
        "BMI": "BMI",
        "Systolic_BP": "Systolic BP",
        "Diastolic_BP": "Diastolic BP",
        "Pulse": "Heart / Pulse rate (b/min)"
    }

    for source, target in nhanes_mapping.items():
        if source in nhanes.columns:
            patient[target] = pd.to_numeric(
                nhanes[source],
                errors="coerce"
            )
        else:
            patient[target] = np.nan

    # --------------------------------------------------------------------------
    # Sex conversion
    # --------------------------------------------------------------------------

    if "Sex" in patient.columns:
        patient["Sex"] = patient["Sex"].replace({
            1: 1,
            2: 0,
            "Male": 1,
            "Female": 0
        })

    # --------------------------------------------------------------------------
    # Cardiovascular disease history
    # --------------------------------------------------------------------------

    patient["Cardiovascular disease history"] = np.nan

    # NHANES hypertension is NOT cardiovascular disease.
    # We therefore do not incorrectly use hypertension as cardiovascular disease.

    # --------------------------------------------------------------------------
    # Physical activity
    # --------------------------------------------------------------------------

    activity_columns = [
        c for c in [
            "Physical_Activity_1",
            "Physical_Activity_2",
            "Physical_Activity_3",
            "Physical_Activity_4",
            "Physical_Activity_5"
        ]
        if c in nhanes.columns
    ]

    if activity_columns:
        activity_values = nhanes[activity_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Treat documented activity responses as evidence of activity.
        patient["Strenuous exercise"] = (
            activity_values.notna().any(axis=1).astype(float)
        )
    else:
        patient["Strenuous exercise"] = np.nan

    # ============================================================================
    # STEP 4: CREATE NOAA DAILY ENVIRONMENTAL DATA
    # ============================================================================

    print("\nSTEP 3: PREPARING NOAA ENVIRONMENTAL DATA")

    if "Date" not in noaa.columns:
        raise ValueError("NOAA dataset does not contain Date column.")

    if "Data_Type" not in noaa.columns:
        raise ValueError("NOAA dataset does not contain Data_Type column.")

    if "Value" not in noaa.columns:
        raise ValueError("NOAA dataset does not contain Value column.")

    noaa["Date"] = pd.to_datetime(
        noaa["Date"],
        errors="coerce"
    )

    noaa["Value"] = pd.to_numeric(
        noaa["Value"],
        errors="coerce"
    )

    noaa = noaa.dropna(
        subset=["Date", "Value"]
    ).copy()

    # Convert NOAA datatype/value to wide form
    noaa_wide = noaa.pivot_table(
        index=["Date"],
        columns="Data_Type",
        values="Value",
        aggfunc="mean"
    ).reset_index()

    noaa_wide.columns.name = None

    print("NOAA daily shape:", noaa_wide.shape)
    print("NOAA variables:", noaa_wide.columns.tolist())

    # ============================================================================
    # STEP 5: TEMPERATURE
    # ============================================================================

    if "TAVG" in noaa_wide.columns:
        noaa_wide["Environmental temperature (C)"] = pd.to_numeric(
            noaa_wide["TAVG"],
            errors="coerce"
        )

    elif "TMAX" in noaa_wide.columns and "TMIN" in noaa_wide.columns:
        noaa_wide["Environmental temperature (C)"] = (
            pd.to_numeric(noaa_wide["TMAX"], errors="coerce")
            +
            pd.to_numeric(noaa_wide["TMIN"], errors="coerce")
        ) / 2

    elif "TMAX" in noaa_wide.columns:
        noaa_wide["Environmental temperature (C)"] = pd.to_numeric(
            noaa_wide["TMAX"],
            errors="coerce"
        )

    else:
        noaa_wide["Environmental temperature (C)"] = np.nan

    # ============================================================================
    # STEP 6: HUMIDITY
    # ============================================================================

    humidity_candidates = [
        "RH",
        "RHAVG",
        "RHMAX",
        "RHMIN",
        "RELHUM",
        "HUMIDITY",
        "HUMID"
    ]

    humidity_column = None

    for column in humidity_candidates:
        if column in noaa_wide.columns:
            humidity_column = column
            break

    if humidity_column is not None:
        noaa_wide["Relative Humidity"] = pd.to_numeric(
            noaa_wide[humidity_column],
            errors="coerce"
        )
    else:
        noaa_wide["Relative Humidity"] = np.nan

    # ============================================================================
    # STEP 7: BAROMETRIC PRESSURE
    # ============================================================================

    pressure_candidates = [
        "SLP",
        "STP",
        "PRES",
        "PRESSURE",
        "BAROMETER"
    ]

    pressure_column = None

    for column in pressure_candidates:
        if column in noaa_wide.columns:
            pressure_column = column
            break

    if pressure_column is not None:
        noaa_wide["Barometric Pressure"] = pd.to_numeric(
            noaa_wide[pressure_column],
            errors="coerce"
        )
    else:
        noaa_wide["Barometric Pressure"] = np.nan

    # ============================================================================
    # STEP 8: HEAT INDEX
    # ============================================================================

    print("\nSTEP 4: CALCULATING HEAT INDEX")

    temperature = pd.to_numeric(
        noaa_wide["Environmental temperature (C)"],
        errors="coerce"
    )

    humidity = pd.to_numeric(
        noaa_wide["Relative Humidity"],
        errors="coerce"
    )

    # NOAA temperature must be >= approximately 27 C and humidity available.
    # Rothfusz heat-index equation is used in Fahrenheit.

    temp_f = temperature * 9 / 5 + 32

    heat_index_f = (
        -42.379
        + 2.04901523 * temp_f
        + 10.14333127 * humidity
        - 0.22475541 * temp_f * humidity
        - 0.00683783 * temp_f ** 2
        - 0.05481717 * humidity ** 2
        + 0.00122874 * temp_f ** 2 * humidity
        + 0.00085282 * temp_f * humidity ** 2
        - 0.00000199 * temp_f ** 2 * humidity ** 2
    )

    heat_index_c = (heat_index_f - 32) * 5 / 9

    noaa_wide["Heat Index (HI)"] = np.where(
        (
            temperature.notna()
            &
            humidity.notna()
            &
            (temperature >= 27)
            &
            (humidity >= 40)
        ),
        heat_index_c,
        np.nan
    )

    # ============================================================================
    # STEP 9: DATE FEATURES
    # ============================================================================

    noaa_wide["Time of year (month)"] = noaa_wide["Date"].dt.month

    # NOAA is daily data, therefore actual time-of-day is unavailable.
    noaa_wide["Time of day"] = np.nan

    # ============================================================================
    # STEP 10: OPENAQ DAILY POLLUTION
    # ============================================================================

    print("\nSTEP 5: PREPARING OPENAQ DATA")

    if "Date" not in openaq.columns:
        raise ValueError("OpenAQ dataset does not contain Date column.")

    openaq["Date"] = pd.to_datetime(
        openaq["Date"],
        errors="coerce"
    )

    openaq = openaq.dropna(
        subset=["Date"]
    ).copy()

    pollutants = [
        "PM2_5",
        "PM10",
        "O3",
        "NO2",
        "SO2",
        "CO"
    ]

    for pollutant in pollutants:
        if pollutant in openaq.columns:
            openaq[pollutant] = pd.to_numeric(
                openaq[pollutant],
                errors="coerce"
            )

    # Average pollution across available Delhi locations for each date.
    pollution_columns = [
        c for c in pollutants
        if c in openaq.columns
    ]

    if pollution_columns:
        openaq_daily = (
            openaq.groupby(
                openaq["Date"].dt.normalize()
            )[pollution_columns]
            .mean()
            .reset_index()
        )
    else:
        openaq_daily = pd.DataFrame(
            columns=["Date"] + pollutants
        )

    print("OpenAQ daily shape:", openaq_daily.shape)

    # ============================================================================
    # STEP 11: COMBINE NOAA + OPENAQ
    # ============================================================================

    print("\nSTEP 6: COMBINING ENVIRONMENTAL DATA")

    environment = noaa_wide.merge(
        openaq_daily,
        left_on="Date",
        right_on="Date",
        how="left"
    )

    # ============================================================================
    # STEP 12: CROSS JOIN PATIENTS WITH ENVIRONMENTAL DAYS
    # ============================================================================

    print("\nSTEP 7: CREATING PATIENT-ENVIRONMENT TEST DATA")

    patient["_key"] = 1
    environment["_key"] = 1

    external_df = patient.merge(
        environment,
        on="_key",
        how="inner"
    ).drop(
        columns=["_key"]
    )

    print(
        "Patient records:",
        len(patient)
    )

    print(
        "Environmental dates:",
        len(environment)
    )

    print(
        "Combined records:",
        len(external_df)
    )

    # ============================================================================
    # STEP 13: FEATURES THAT CANNOT BE OBSERVED FROM THESE THREE DATASETS
    # ============================================================================

    print("\nSTEP 8: ASSIGNING ONLY OBSERVABLE FEATURES")

    # These cannot legitimately be obtained from NHANES + NOAA + OpenAQ.
    unavailable_features = [
        "Daily Ingested Water (L)",
        "Dehydration",
        "Rectal temperature (deg C)",
        "Exposure to sun",
        "Exertional (1) vs classic (0)",
        "Sweating",
        "Skin color (flushed/normal=1, pale=0.5, cyatonic=0)",
        "Hot/dry skin"
    ]

    for feature in unavailable_features:
        external_df[feature] = np.nan

    # SCT is not safely inferable from Race/Ethnicity.
    external_df["Sickle Cell Trait (SCT)"] = np.nan

    # Nationality is not equivalent to race/ethnicity.
    # Since the external dataset is Indian NHANES-independent testing data,
    # we do not use race/ethnicity as nationality.
    external_df["Nationality"] = np.nan

    # ============================================================================
    # STEP 14: PATIENT TEMPERATURE
    # ============================================================================

    # NHANES file prepared by your previous script does not contain
    # a direct patient-temperature variable.
    external_df["Patient temperature"] = np.nan

    # ============================================================================
    # STEP 15: CARDIOVASCULAR DISEASE
    # ============================================================================

    # Do not incorrectly convert hypertension into cardiovascular disease.
    external_df["Cardiovascular disease history"] = np.nan

    # ============================================================================
    # STEP 16: MONTH
    # ============================================================================

    external_df["Time of year (month)"] = (
        external_df["Date"].dt.month
    )

    # ============================================================================
    # STEP 17: TIME OF DAY
    # ============================================================================

    # NOAA is daily and therefore does not provide a valid observation time.
    external_df["Time of day"] = np.nan

    # ============================================================================
    # STEP 18: ENSURE ALL 26 FEATURES EXIST
    # ============================================================================

    for feature in TRAINING_FEATURES:
        if feature not in external_df.columns:
            external_df[feature] = np.nan

    # ============================================================================
    # STEP 19: SELECT EXACT TRAINING FEATURE ORDER
    # ============================================================================

    final_df = external_df[
        TRAINING_FEATURES
    ].copy()

    # ============================================================================
    # STEP 20: NUMERIC CONVERSION
    # ============================================================================

    categorical_features = [
        "Sex",
        "Nationality"
    ]

    for column in final_df.columns:
        if column not in categorical_features:
            final_df[column] = pd.to_numeric(
                final_df[column],
                errors="coerce"
            )

    # ============================================================================
    # STEP 21: REMOVE COMPLETELY EMPTY ROWS
    # ============================================================================

    # Keep rows containing at least the core patient/environment variables.
    core_features = [
        "Age",
        "Weight (kg)",
        "BMI",
        "Systolic BP",
        "Diastolic BP",
        "Heart / Pulse rate (b/min)",
        "Environmental temperature (C)",
        "Time of year (month)"
    ]

    existing_core = [
        c for c in core_features
        if c in final_df.columns
    ]

    final_df = final_df.dropna(
        subset=existing_core,
        how="all"
    ).reset_index(drop=True)

    # ============================================================================
    # STEP 22: VALIDATION
    # ============================================================================

    print("\n" + "=" * 80)
    print("STEP 9: FINAL EXTERNAL TEST DATASET VALIDATION")
    print("=" * 80)

    print("\nExpected features:", len(TRAINING_FEATURES))
    print("Actual features:", len(final_df.columns))

    if list(final_df.columns) != TRAINING_FEATURES:
        raise ValueError(
            "Feature order does not match the training feature order."
        )

    print("\nFEATURE AVAILABILITY")

    availability = []

    for feature in TRAINING_FEATURES:
        count = final_df[feature].notna().sum()
        percentage = (
            count / len(final_df) * 100
            if len(final_df) > 0
            else 0
        )

        availability.append(
            {
                "Feature": feature,
                "Available": count,
                "Percentage": round(percentage, 2)
            }
        )

    availability_df = pd.DataFrame(availability)

    print(
        availability_df.to_string(
            index=False
        )
    )

    # ============================================================================
    # STEP 23: SAVE ONLY FINAL FILE
    # ============================================================================
    MODEL_DIR = "../Models/KNN_Imputation_Models"
    models = joblib.load(os.path.join(MODEL_DIR, "KNN_Imputation_Models.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "KNN_Encoders.pkl"))
    feature_statistics = joblib.load(os.path.join(MODEL_DIR, "KNN_Feature_Statistics.pkl"))
    config = joblib.load(os.path.join(MODEL_DIR, "KNN_Config.pkl"))
    FEATURES = config["FEATURES"]
    CATEGORICAL_FEATURES = config["CATEGORICAL_FEATURES"]
    MISSING_CODES = [777, 888, 999, 7777, 8888, 9999, 77777, 88888, 99999]
    final_df = final_df.copy()
    missing_features = [c for c in FEATURES if c not in final_df.columns]
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")

    final_df = final_df[FEATURES].copy()
    final_df = final_df.replace(MISSING_CODES, np.nan)
    for column in CATEGORICAL_FEATURES:
        encoder = encoders[column]
        final_df[column] = final_df[column].map(
            lambda x: encoder.transform([str(x)])[0] if pd.notna(x) and str(x) in encoder.classes_ else np.nan)

    numeric_features = [c for c in FEATURES if c not in CATEGORICAL_FEATURES]
    for column in numeric_features:
        final_df[column] = pd.to_numeric(final_df[column], errors="coerce")
    for target_feature in FEATURES:
        missing_mask = final_df[target_feature].isna()
        if not missing_mask.any():
            continue
        model_info = models.get(target_feature)
        if model_info is None:
            fallback = feature_statistics[target_feature]["value"]
            final_df.loc[missing_mask, target_feature] = fallback
            print("Fallback value:", fallback)
            continue
        model = model_info["model"]
        predictor_features = model_info["predictor_features"]
        fill_values = model_info["fill_values"]
        X_missing = final_df.loc[missing_mask, predictor_features].copy()
        for column in predictor_features:
            X_missing[column] = X_missing[column].fillna(fill_values[column])
        predictions = model.predict(X_missing)
        if target_feature in CATEGORICAL_FEATURES:
            predictions = np.round(predictions).astype(int)
        final_df.loc[missing_mask, target_feature] = predictions
        print("Imputed:", missing_mask.sum())
        for column in CATEGORICAL_FEATURES:
            final_df[column] = pd.to_numeric(final_df[column], errors="coerce")
            final_df[column] = final_df[column].replace([np.inf, -np.inf], np.nan)
            if final_df[column].isna().any():
                fallback = feature_statistics[column]["value"]
                final_df[column] = final_df[column].fillna(fallback)
            final_df[column] = final_df[column].round().astype(int)
        final_df = final_df.replace([np.inf, -np.inf], np.nan)

        for column in FEATURES:
            if final_df[column].isna().any():
                fallback = feature_statistics[column]["value"]
                final_df[column] = final_df[column].fillna(fallback)

        print("\nFinal missing values:", int(final_df[FEATURES].isna().sum().sum()))

    print("\nSTEP 10: SAVING FINAL EXTERNAL DATASET")

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    if not os.path.exists(OUTPUT_FILE):
        raise SystemExit(
            "Final external dataset was not created."
        )

    # ============================================================================
    # FINAL REPORT
    # ============================================================================

    print("\n" + "=" * 80)
    print("FINAL EXTERNAL TESTING DATASET CREATED")
    print("=" * 80)

    print("\nFile:")
    print(OUTPUT_FILE)

    print("\nShape:")
    print(final_df.shape)

    print("\nColumns:")
    print(final_df.columns.tolist())

    print("\nFirst 10 records:")
    print(
        final_df.head(10).to_string(
            index=False
        )
    )

    print("\nMissing values:")
    print(
        final_df.isnull().sum().to_string()
    )

    print("\nSaved successfully.")

    print("=" * 80)