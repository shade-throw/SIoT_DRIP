# DRIP: Smart Outdoor Laundry Drying System

DESE71003 Sensing and Internet of Things, Imperial College London (2026-27)
Nidhi Bhatt, CID 02286851

- **Report:** [`Project Report - Drip 02286851.pdf`](Project%20Report%20-%20Drip%2002286851.pdf)
- **Demonstration video:** https://youtu.be/p6EUhSuno4s

DRIP is a self-standing drying rack controlled by an ESP32. A servo-driven cover closes when the rain plate gets wet and reopens once it has stayed dry. Two humidity sensors, one beside the cloth and one in the room, track how much moisture is leaving the cloth. Two Random Forest models running on the ESP32 estimate the remaining drying time and the drying stage. A Blynk dashboard shows the Open-Meteo forecast with a drying recommendation, the live readings, the predictions, and the energy and CO2 saved compared with a tumble dryer.

![System architecture](1_Project_Overview/System_Architecture.png)

## Hardware

| Component | ESP32 pin | Supply |
|---|---|---|
| DHT22, near cloth | GPIO16 | 3V3 |
| DHT22, ambient | GPIO32 | 3V3 |
| BH1750 light sensor | GPIO21 (SDA), GPIO22 (SCL) | 3V3 |
| FC-37 rain plate, analogue output | GPIO34 (an ADC1 pin, readable while Wi-Fi is on) | 3V3 |
| SG90 servo, signal | GPIO18 | Separate 5 V module, common ground |

The full component list is in `2_Hardware_Design/Component_List.xlsx` and the circuit in `2_Hardware_Design/Wiring_Diagram_Cirkit_Designer.png`.

## Repository layout

| Folder | Contents |
|---|---|
| `1_Project_Overview/` | System architecture diagram |
| `2_Hardware_Design/` | Component list, wiring diagram, datasheets, prototype and setup photographs |
| `3_Sensing/Sensor_Verification/` | The 12 raw CSV files from the sensor tests, the design of experiments, and the Bland-Altman script for the DHT22 pair |
| `3_Sensing/Local_Laptop_Logger/` | Python script that saves the ESP32's serial output to CSV on a laptop |
| `4_Data_Analysis_and_ML/Datasets/` | The 7 cleaned trial files with cloth weights, the raw ThingSpeak exports they came from, and a table mapping each trial to its source rows |
| `4_Data_Analysis_and_ML/Python_ML_Model/` | Training script, trained models (`.pkl`), feature list |
| `4_Data_Analysis_and_ML/Test_Predictions/` | Leave-one-trial-out predictions for every reading |
| `4_Data_Analysis_and_ML/Model_Performance/` | Metrics, confusion matrix, feature importance, cleaning summary, predicted against actual plots |
| `4_Data_Analysis_and_ML/Live_Validation_9Dec/` | Log and figure of the live cycle run on the device on 9 December 2026 |
| `5_ESP32_Firmware/` | Arduino sketch, the two exported models as C headers, the feature calculation, and the export script |
| `6_Visualisation_Blynk_App/` | Blynk datastream list and dashboard screenshots |
| `7_Sustainability/` | Energy and CO2 savings calculation |

## How the processing works

1. **Pipeline.** The sensors are read every 15 s. The firmware computes 25 features from them: the four raw readings, vapour pressures, the vapour-pressure difference and deficits, the humidity and temperature differences, rates of change, 300 s rolling means, elapsed time in 15-minute steps, and the cloth weights entered by the user.
2. **Models.** The regressor (100 trees, depth 5) estimates remaining time; the classifier (200 trees, depth 5) gives the stage: Wet, Intermediate or Nearly dry. Leave-one-trial-out over 7 trials (5,569 readings) gives MAE 23.4 min, R² 0.59, and a classification accuracy of 0.73.
3. **Completion.** The cycle is declared dry by a sensor rule, not by the models: the humidity gap between cloth and room must first exceed 5 %RH, then stay below 2 %RH for 2 minutes.
4. **Rain.** The cover closes when the plate reading drops 500 counts below its dry baseline for two readings (about 30 s), or 200 counts for eight readings (about 2 min). It reopens after the plate has read above 3500 for 5 minutes.

## Reproducing the results

### Train the models

```bash
pip install -r 4_Data_Analysis_and_ML/Python_ML_Model/requirements.txt
```

The training script expects its data in a `drying_data` folder next to it, and writes to `ML_outputs`:

1. Copy the contents of `4_Data_Analysis_and_ML/Datasets/7_trial_csv_files_and_source_table/` into a new folder `4_Data_Analysis_and_ML/Python_ML_Model/drying_data/`.
2. Run `python hybrid_sensor_dominant_random_forest_revised.py` from `Python_ML_Model/`.

`random_state` is fixed at 42, so the metrics in `Model_Performance/` are reproduced.

### Export the models to the ESP32

`5_ESP32_Firmware/export_model_to_esp32.py` reads the trained models from an `ML_outputs` folder next to it, writes `regression_model.h`, `classification_model.h` and `feature_engine.h`, and checks the C++ output against scikit-learn on all training readings.

### Build the firmware

1. Copy `secrets_example.h` to `secrets.h` in the same folder and fill in your Wi-Fi network and Blynk template ID, name and device token. `secrets.h` is excluded by `.gitignore` and must never be committed.
2. Open `5_ESP32_Firmware/laundry_control_phase3/laundry_control_phase3.ino` in the Arduino IDE.
3. Board: NodeMCU-32S. Partition scheme: Huge APP (3 MB No OTA), because the two models take about 1.3 MB.
4. Libraries: Blynk, DHT sensor library (Adafruit), Adafruit Unified Sensor, BH1750, ESP32Servo, ArduinoJson.
5. Upload, then open the Serial Monitor at 115200 baud. The board asks for the dashboard update interval at start-up.

### Log to a laptop

`python 3_Sensing/Local_Laptop_Logger/laundry_phase3_capture.py` finds the ESP32's COM port and saves each row to CSV. Close the Arduino Serial Monitor first, as only one program can use the port.

## Limitations

- All trials were indoors, with a 35 g cloth and a fan.
- Remaining time is labelled up to the end of each recording, and the stages are thirds of each trial; neither comes from a weighed dry cloth.
- The prototype's servo, paper cover and FC-37 plate would not survive outdoor use.
- The Open-Meteo request does not check the server's certificate.
- `6_Visualisation_Blynk_App/Blynk_Vpins.xlsx` lists the ambient DHT22 on GPIO4; it has been on GPIO32 since 27 November.

## Use of AI

AI tools (Claude and ChatGPT) were used to help structure and debug code, visualise data, and organise this repository and its README. All design decisions, experiments and data are the author's own. See Section 11 of the report.
