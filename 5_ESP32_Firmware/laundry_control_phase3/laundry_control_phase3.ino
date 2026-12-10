/*
  laundry_control_phase3.ino

  Hello, welcome to DRIP's firmware :)
  DESE71003 Sensing & Internet of Things coursework, 2026-27
  ---------------------------------------------------------------------------
  WHAT IT DOES
    1. Start (Blynk V3): fetches today's ET0 and 6-hour rain probability from
       Open-Meteo and shows a drying recommendation. The user confirms (V4).
    2. During a cycle, every 15 s: reads two DHT22s (near cloth / ambient),
       the FC-37 rain plate and the BH1750 light sensor; closes the cover on
       rain; runs two on-device Random Forest models (remaining drying time
       and drying stage); checks the cycle-completion rule; prints one CSV
       row on Serial for the laptop logger.
    3. Every 60 s (adjustable at boot): pushes readings, predictions and the
       running energy / CO2 savings to the Blynk dashboard.

  KEY DESIGN DECISIONS (the reasoning sits beside the code it explains)
    - Control and ML run on the device, not in the cloud, so rain protection
      still works if Wi-Fi drops                       -> loop(), runMlInference()
    - The rain sensor alone decides when to close; the forecast only advises
      the user before a cycle starts                   -> closeCover()
    - Rain is judged against a tracked dry baseline, with a fast rule for
      clear wetting and a slow rule for drizzle        -> updateRainCoverLogic()
    - The servo is stepped 1 degree at a time without delay(), so sensing
      and communication continue during a move         -> servoUpdate()
    - 15 s sampling matches the training data, so model features mean the
      same on the device as in training                -> ENV_SAMPLE_INTERVAL_MS
    - Completion uses the humidity gap between the two sensors, not the ML
      output, so the models stay display-only          -> checkCycleCompletion()
    - Failed DHT22 reads hold the last good value for 45 s and are never
      sent to Blynk as "nan"                           -> readDht(), blynkWriteValid()
    How the firmware reached this form is recorded in docs/DEVELOPMENT_LOG.md.

  WIRING (NodeMCU-32S / ESP32-WROOM-32)
    DHT22 near cloth  DATA      -> GPIO16
    DHT22 ambient     DATA      -> GPIO32
    BH1750 light      SDA / SCL -> GPIO21 / GPIO22
    FC-37 rain plate  AO        -> GPIO34 (ADC1, so it works with Wi-Fi on)
    SG90 servo        signal    -> GPIO18 (separate 5 V supply, common GND)
    Sensors are powered from 3V3.

  BLYNK DATASTREAMS
    V0 ET0 (mm/day)        V1 recommendation       V2 rain probability, 6 h (%)
    V3 Start               V4 Continue? (Yes/No)   V5 Stop
    V6 FC-37 raw           V7 / V8 ambient T / RH  V9 / V10 near-cloth T / RH
    V11 light (lux)        V12 MPC (hPa)           V13 MPC label
    V14 DD (%RH)           V16 cover state         V17 cycle state
    V18 manual open        V19 manual close
    V20 remaining time (min)                       V21 drying stage
    V22 energy saved (kWh) V23 CO2 avoided (kg)    V24 completed cycles
    Events: rain_cover_closed, drying_complete, weather_unavailable.

  BUILD
    Board: ESP32 Dev Module, esp32 core 2.0.17.
    Tools > Partition Scheme: "Huge APP (3MB No OTA/1MB SPIFFS)" - required,
    because the two model headers add about 0.5 MB.
    Copy secrets_example.h to secrets.h and fill in Wi-Fi and Blynk details.
    Library versions are listed in requirements.txt.

  SECURITY
    Blynk runs over TLS (BlynkSimpleEsp32_SSL). The Open-Meteo request uses
    setInsecure(): the data is a public forecast, so the certificate is not
    checked. Credentials live in secrets.h, which is not in the repository.

  KNOWN LIMITATIONS
    - Clock is fixed at GMT+0, so CSV timestamps read one hour behind in BST.
    - Late in the day the 6-hour rain average uses fewer than six values.
    - No on-board storage: CSV rows are lost if no laptop is reading Serial.
    - Rain protection runs only while a cycle is active.
*/

#include <DHT.h>
#include <Wire.h>
#include <BH1750.h>
#include <LittleFS.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <time.h>
#include <ArduinoJson.h>
#include <ESP32Servo.h>
#include <Preferences.h>      // ESP32 core built-in: non-volatile storage for the cycle counter / savings

#include "secrets.h"          // WIFI_SSID/PASSWORD + BLYNK_TEMPLATE_ID/NAME/AUTH_TOKEN

// BLYNK_PRINT is left undefined on purpose: the CSV rows share this Serial
// port, and Blynk's debug messages would corrupt them for the laptop logger.
// Uncomment only while debugging connectivity.
// #define BLYNK_PRINT Serial
#include <BlynkSimpleEsp32_SSL.h>   // official Blynk ESP32 library, TLS (:8883) variant

// ---- On-device ML ------------------------------------------------------------
// feature_engine.h builds the 25 model inputs in training order; the two model
// headers are Random Forests exported by ml_analysis/export_model_to_esp32.py.
// Design choice: inference runs on the ESP32, so a prediction needs no server
// round trip. The trees take about 0.5 MB of flash, hence "Huge APP".
#include "feature_engine.h"
#include "regression_model.h"
#include "classification_model.h"

// =============== SIMULATION MODE ============================================
// 1 = replay canned sensor values from data/simulation_data.json (LittleFS).
//     Used during development to test the control logic without wet hardware.
// 0 = real sensors. Wi-Fi, Blynk and Open-Meteo behave the same in both modes.
#define SIM_MODE 0   // 0 = real sensors, 1 = bench playback

// Enums are declared before any function because the Arduino IDE inserts its
// auto-generated function prototypes near the top of the sketch.
enum CoverState { COVER_OPEN, COVER_CLOSING, COVER_CLOSED, COVER_OPENING };
enum CycleState { CYCLE_STANDBY, CYCLE_FETCHING_WEATHER, CYCLE_AWAITING_CONFIRM, CYCLE_ACQUIRING };
enum MpcLevel    { MPC_GOOD, MPC_IN_PROGRESS, MPC_SLOWED };

// ---- Pins -----------------------------------------------------------------
#define DHT_AMBIENT_PIN   32   // ambient (room) DHT22, kept away from the cloth
#define DHT_NEARCLOTH_PIN 16   // near-cloth DHT22, just above the wet cloth
#define DHTTYPE           DHT22
#define RAIN_AO_PIN       34   // FC-37 analogue output; ADC1 pin, so it still reads with Wi-Fi on
#define SERVO_PIN         18   // SG90 signal (moved from GPIO25 during wiring tests)
// No SD card: readings are logged over USB to the laptop, see writeCsvRow().

DHT dhtAmbient(DHT_AMBIENT_PIN, DHTTYPE);
DHT dhtNearCloth(DHT_NEARCLOTH_PIN, DHTTYPE);
BH1750 lightMeter;
Servo coverServo;

// ---- Time / NTP -------------------------------------------------------------
const long GMT_OFFSET_SEC = 0;
const int  DAYLIGHT_OFFSET_SEC = 0;   // fixed GMT+0; timestamps read 1 h behind during BST

// ---- LittleFS (SIM_MODE playback file only) ---------------------------------
const char* SIM_DATA_FILENAME = "/simulation_data.json";

// ---- Acquisition cadence ----------------------------------------------------
const unsigned long FC37_SAMPLE_INTERVAL_MS = 15UL * 1000;        // 15s
const unsigned long ENV_SAMPLE_INTERVAL_MS  = 15UL * 1000;        // 15s
// 15 s matches the ~16 s interval of the training data, so the rate and
// 300 s rolling-mean features mean the same on the device as in training.
// (A DHT22 needs at least 2 s between reads, so 15 s is safe.)

// ---- ML inference ------------------------------------------------------------
const int   ML_HISTORY_CAPACITY = 32;          // >300s of history at 15s sampling (rolling-window features)
// >>> EDIT THESE TWO FOR EACH LOAD (grams) - model inputs to the drying model <<<
const float ML_DRY_WEIGHT_G         = 35.0f;   // dry weight of the cloth load
const float ML_INITIAL_WET_WEIGHT_G = 77.0f;   // weight when hung out wet
const unsigned long ML_BLYNK_UPLOAD_INTERVAL_MS = 60UL * 1000;   // ML results -> Blynk V20/V21 every 1 min
const float ML_TRAINED_DRY_MIN_G = 30.0f,  ML_TRAINED_DRY_MAX_G = 40.0f;   // warn outside this range -
const float ML_TRAINED_WET_MIN_G = 65.0f,  ML_TRAINED_WET_MAX_G = 85.0f;   // model is extrapolating there
// Dashboard push interval: asked once at boot over Serial, so it can be
// changed between test runs without reflashing (added while debugging Blynk
// connectivity). This default applies if nothing is typed.
const unsigned long BLYNK_PUSH_INTERVAL_DEFAULT_MS = 60UL * 1000;   // 60s default
const unsigned long BLYNK_PUSH_INTERVAL_MIN_S = 5;      // floor - avoid flooding Blynk/quota
const unsigned long BLYNK_PUSH_INTERVAL_MAX_S = 3600;   // ceiling - sanity bound, not enforced elsewhere
const unsigned long PUSH_INTERVAL_PROMPT_TIMEOUT_MS = 10UL * 1000;  // how long setup() waits for input

// ---- Rain-cover activation / retraction ------------------------------------
// The thresholds come from the plate-tilt wetting tests (see verification/).
// A real wetting event drops the reading by 613-3172 counts in ONE sample and
// then often rebounds a little. The first rule tried (two FALLING samples in a
// row) therefore rarely fired, and was replaced by "still below a tracked dry
// baseline for N samples" - see updateRainCoverLogic().
const int RAIN_LIGHT_DROP_THRESHOLD    = 200;   // counts below baseline: lightly wet (normal jitter is about 50)
const int RAIN_ACTIVATE_DROP_THRESHOLD = 500;   // counts below baseline: clearly wet (smallest real first drop was 613)
const int RAIN_LIGHT_CONFIRM_SAMPLES   = 8;   // light wetting must last 8 samples (~2 min): catches drizzle, ignores a splash
const int RAIN_ACTIVATE_CONFIRM_SAMPLES = 2;   // clear wetting needs 2 samples (~30 s): fast response to real rain
const int RAIN_RETRACT_THRESHOLD = 3500;   // a reading above this counts as dry again
const unsigned long RAIN_RETRACT_DELAY_MS = 5UL * 60 * 1000;   // dry for 5 min before reopening, so the cover does not cycle
const int FC37_EVENT_PUSH_DROP = 1000;         // extra Blynk push when FC-37 drops this much from the last push
const float RAIN_LOW_FORECAST_PROB_PCT = 30.0;   // information only: adds a note to the rain event if rain was not forecast

// ---- Servo motion -----------------------------------------------------------
const int SERVO_OPEN_ANGLE   = 45;    // flap folded back - clothes exposed
const int SERVO_CLOSED_ANGLE = 135;   // flap lies flat, covering the opening
const unsigned long SERVO_STEP_INTERVAL_MS = 18;   // one step every 18 ms gives a slow, gentle sweep
const int SERVO_STEP_DEGREES = 1;

// ---- Weather / Open-Meteo ---------------------------------------------------
const char* OPEN_METEO_URL =
  "https://api.open-meteo.com/v1/forecast?"
  "latitude=51.5074&longitude=-0.1278&timezone=auto&forecast_days=1"
  "&daily=et0_fao_evapotranspiration&hourly=precipitation_probability";
const unsigned long WEATHER_RETRY_INTERVAL_MS = 5UL * 60 * 1000;   // 5 min
const int WEATHER_MAX_RETRIES = 5;

// ---- Moisture / drying health -----------------------------------------------
const float MPC_GOOD_THRESHOLD    = 1.0;    // hPa
const float MPC_SLOWED_THRESHOLD  = 0.6;    // hPa
const float DD_COMPLETE_THRESHOLD = 2.0;    // %

// ---- Cycle completion + energy / GHG savings -------------------------------
// A cycle is complete when DD = cloth RH - ambient RH has first risen to 5 %RH
// (the cloth really was wet) and then stays below 2 %RH for 2 minutes.
// 2 %RH is the DHT22's stated accuracy; the hold stops one noisy reading from
// ending a cycle.
const float DD_WET_ARM_THRESHOLD = 5.0;            // %RH - DD must first reach this (cloth genuinely wet)
const unsigned long DD_COMPLETE_HOLD_MS = 2UL * 60 * 1000;   // DD < 2 % held this long = cycle complete
// Per-cycle values from "GHG emission reduction.xlsx" (Sheet1, rows 4-20).
// Change here if the spreadsheet assumptions change.
const float CONDENSER_KWH_PER_YEAR   = 564.0f;     // C5
const float HEATPUMP_KWH_PER_YEAR    = 225.0f;     // D5
const float HEATPUMP_SHARE_PCT       = 69.0f;      // D6 (condenser share = 100 - 69)
const float DRYER_CYCLES_PER_YEAR    = 160.0f;     // C8 / D8
const float GRID_EF_KG_PER_KWH       = 0.13096f;   // C11  DESNZ 2026
const float IOT_KWH_PER_CYCLE        = 3.0f * 12.0f / 1000.0f;   // C13  ~3 W for 12 h
const float DRYER_KWH_PER_CYCLE =                                  // C10 = 2.06306
    ((CONDENSER_KWH_PER_YEAR / DRYER_CYCLES_PER_YEAR) * (100.0f - HEATPUMP_SHARE_PCT) +
     (HEATPUMP_KWH_PER_YEAR / DRYER_CYCLES_PER_YEAR) * HEATPUMP_SHARE_PCT) / 100.0f;
const float ENERGY_SAVED_KWH_PER_CYCLE = DRYER_KWH_PER_CYCLE - IOT_KWH_PER_CYCLE;         // C19 = 2.02706
const float GHG_SAVED_KG_PER_CYCLE     = ENERGY_SAVED_KWH_PER_CYCLE * GRID_EF_KG_PER_KWH; // C20 = 0.26546

// =============== Global state ===============================================
CoverState coverState = COVER_OPEN;
int servoCurrentAngle = SERVO_OPEN_ANGLE;
int servoTargetAngle  = SERVO_OPEN_ANGLE;
bool servoMoving = false;
unsigned long servoLastStepMillis = 0;

int lastRainReading = -1;                    // -1 = no reading taken yet this cycle; most recent raw sample, reported on V6
int dryBaselineRaw = -1;                      // -1 = not established yet; tracks "what dry currently reads" (see updateRainCoverLogic)
int wetSampleStreak = 0;                      // consecutive samples at/above RAIN_LIGHT_DROP_THRESHOLD below baseline
unsigned long retractDelayStartMillis = 0;    // 0 = no retract countdown running
int fc37PushBaseline = -1;                    // last value actually pushed to Blynk

float cachedTa = NAN, cachedRHa = NAN, cachedTc = NAN, cachedRHc = NAN, cachedLux = NAN;

// DHT22 health tracking. A single failed read no longer wipes the value: the
// last good reading is held for up to DHT_HOLD_LAST_GOOD_MS, and every failure
// is reported on Serial. (Added after near-cloth values went missing on Blynk.)
struct DhtHealth { unsigned long lastGoodMs; uint32_t reads; uint32_t fails; uint16_t consecutive; };
DhtHealth ambientDhtHealth = {0, 0, 0, 0};
DhtHealth clothDhtHealth   = {0, 0, 0, 0};
const unsigned long DHT_HOLD_LAST_GOOD_MS = 45UL * 1000;   // 3 samples at 15 s
float lastMpc = NAN;
MpcLevel lastMpcLevel = MPC_IN_PROGRESS;
const char* lastMpcLabel = "NA";
float lastDd = NAN;
bool dryingCompleteAlarmed = false;

CycleState cycleState = CYCLE_STANDBY;
float forecastEt0 = NAN;
float forecastPrecipAvg6h = NAN;
bool forecastValid = false;
int weatherRetryCount = 0;
bool weatherRetryPending = false;
unsigned long weatherLastAttemptMillis = 0;
String lastRecommendationMsg = "NA";

unsigned long fc37LastSampleMillis = 0;
unsigned long envLastSampleMillis = 0;
unsigned long blynkPushLastMillis = 0;
unsigned long cycleStartMillis = 0;
unsigned long blynkPushIntervalMs = BLYNK_PUSH_INTERVAL_DEFAULT_MS;   // set once at boot - see askPushIntervalAtBoot()

// ML state
SensorRecord mlHistory[ML_HISTORY_CAPACITY];
int   mlHistoryCount = 0;
float mlDryWeightG = ML_DRY_WEIGHT_G;
float mlWetWeightG = ML_INITIAL_WET_WEIGHT_G;
unsigned long mlBlynkLastMillis = 0;            // ML upload timer (independent of sensor push interval)

// Cycle completion + cumulative savings (persisted in NVS)
Preferences savingsStore;
uint32_t completedCycles = 0;                   // V24
float    cumEnergySavedKwh = 0.0f;              // V22
float    cumGhgSavedKg = 0.0f;                  // V23
bool     cycleComplete = false;                 // true once DD rule fires in the current cycle
float    ddPeakThisCycle = -1000.0f;
unsigned long ddBelowSinceMillis = 0;           // 0 = DD not currently below threshold
float mlRemainingMin = NAN;                     // latest prediction, pushed on V20
const char* mlStatus = "NA";                    // latest prediction, pushed on V21

// =============== Logging helpers =============================================
// Every servo move, Blynk push and weather request prints one tagged line
// (SERVO_ACTION / BLYNK_ACTION / WEATHER_ACTION), so behaviour can be traced
// from the Serial log.
void logServoAction(const char* event, int angle) {
  Serial.printf("SERVO_ACTION: event=%s angle=%d millis=%lu\n", event, angle, millis());
}
void logBlynkAction(const char* what) {
  Serial.printf("BLYNK_ACTION: %s millis=%lu\n", what, millis());
}
void logWeatherAction(const char* what) {
  Serial.printf("WEATHER_ACTION: %s millis=%lu\n", what, millis());
}

// =============== SIM_MODE: canned sensor playback from LittleFS ============
#if SIM_MODE
// Sized generously for an ESP32: deserializeJson() copies every key into this pool.
const size_t SIM_DOC_CAPACITY = 8192;
DynamicJsonDocument simDoc(SIM_DOC_CAPACITY);
JsonArray simSamples;
int  simSampleCount   = 0;
int  simSampleIndex   = 0;
unsigned long simSampleStartMillis = 0;
bool simLoop      = true;
bool simDataValid = false;

// Parses the file once at boot. Deliberately does NOT start the playback
// clock here - see simResetPlayback() below for why.
void simInit() {
  if (!LittleFS.begin(true)) {
    Serial.println("WARNING: SIM_MODE could not mount LittleFS - check Tools > Partition "
                    "Scheme includes a SPIFFS/LittleFS partition - sim data unavailable, "
                    "falling back to safe dry/NAN defaults every cycle.");
    return;
  }
  File f = LittleFS.open(SIM_DATA_FILENAME, "r");
  if (!f) {
    Serial.println("WARNING: SIM_MODE could not open /simulation_data.json on LittleFS - did "
                    "you run \"ESP32 Sketch Data Upload\"? Falling back to safe dry/NAN "
                    "defaults every cycle.");
    return;
  }
  DeserializationError err = deserializeJson(simDoc, f);
  f.close();
  if (err) {
    Serial.print("WARNING: SIM_MODE JSON parse failed (");
    Serial.print(err.c_str());
    Serial.println(") - falling back to safe dry/NAN defaults every cycle.");
    return;
  }
  if (!simDoc.containsKey("samples") || simDoc["samples"].size() == 0) {
    Serial.println("WARNING: SIM_MODE JSON has no usable \"samples\" array - falling back "
                    "to safe dry/NAN defaults every cycle.");
    return;
  }

  simSamples     = simDoc["samples"].as<JsonArray>();
  simSampleCount = simSamples.size();
  simLoop        = simDoc["loop"] | true;
  simDataValid   = true;

  Serial.print("SIM_MODE: loaded "); Serial.print(simSampleCount);
  Serial.print(" samples from "); Serial.print(SIM_DATA_FILENAME);
  Serial.print(", loop="); Serial.println(simLoop ? "true" : "false");
}

// Resets the playback clock to sample 0, right now. Called when an
// acquisition cycle actually starts (Blynk V4 = "yes"), NOT at boot -
// otherwise however long the device sat in STANDBY waiting for the user to
// press Start would count against the first sample's hold_ms, making every
// test run start at a different, non-deterministic point in the script.
void simResetPlayback() {
  simSampleIndex = 0;
  simSampleStartMillis = millis();
}

void simAdvanceIfNeeded() {
  if (!simDataValid || simSampleCount == 0) return;
  int guard = 0;
  while (true) {
    unsigned long heldMs = simSamples[simSampleIndex]["hold_ms"] | 60000UL;
    if (millis() - simSampleStartMillis < heldMs) break;
    int nextIndex = simSampleIndex + 1;
    if (nextIndex >= simSampleCount) {
      if (!simLoop) break;   // freeze at the last sample forever
      nextIndex = 0;
    }
    simSampleIndex = nextIndex;
    simSampleStartMillis += heldMs;
    const char* label = simSamples[simSampleIndex]["label"] | "unlabeled";
    Serial.print("SIM_MODE: advancing to sample index "); Serial.print(simSampleIndex);
    Serial.print(" (\""); Serial.print(label); Serial.println("\")");
    if (++guard > 1000) {
      Serial.println("WARNING: SIM_MODE advance-loop guard tripped - check hold_ms values.");
      break;
    }
  }
}

int simReadRainRaw() {
  simAdvanceIfNeeded();
  if (!simDataValid || simSampleCount == 0) return -1;
  JsonObject s = simSamples[simSampleIndex];
  return s["rain_raw"].isNull() ? -1 : s["rain_raw"].as<int>();
}

void simReadEnvSensors(float &ta, float &rha, float &tc, float &rhc, float &lux) {
  simAdvanceIfNeeded();
  if (!simDataValid || simSampleCount == 0) {
    ta = rha = tc = rhc = lux = NAN;
    return;
  }
  JsonObject s = simSamples[simSampleIndex];
  ta  = s["ta"].isNull()  ? NAN : s["ta"].as<float>();
  rha = s["rha"].isNull() ? NAN : s["rha"].as<float>();
  tc  = s["tc"].isNull()  ? NAN : s["tc"].as<float>();
  rhc = s["rhc"].isNull() ? NAN : s["rhc"].as<float>();
  lux = s["lux"].isNull() ? NAN : s["lux"].as<float>();
}
#endif  // SIM_MODE

// =============== Servo ramp (non-blocking) ==================================
// The cover moves 1 degree at a time: a direct write() would slam the paper
// cover and strain the SG90's plastic gears. It is a millis()-driven state
// machine, not delay(), so Wi-Fi and Blynk keep running during a move.
void servoBeginMove(int targetAngle, const char* eventLabel) {
  if (targetAngle == servoCurrentAngle) return;
  servoTargetAngle = targetAngle;
  servoMoving = true;
  servoLastStepMillis = millis();
  logServoAction(eventLabel, targetAngle);
}

void pushCoverStateToBlynk();   // forward use below, defined in the Blynk section

void servoUpdate() {
  if (!servoMoving) return;
  unsigned long now = millis();
  if (now - servoLastStepMillis < SERVO_STEP_INTERVAL_MS) return;
  servoLastStepMillis = now;

  if (servoCurrentAngle < servoTargetAngle) servoCurrentAngle += SERVO_STEP_DEGREES;
  else if (servoCurrentAngle > servoTargetAngle) servoCurrentAngle -= SERVO_STEP_DEGREES;
  coverServo.write(servoCurrentAngle);

  if (servoCurrentAngle == servoTargetAngle) {
    servoMoving = false;
    logServoAction("ARRIVED", servoCurrentAngle);
    if (servoCurrentAngle == SERVO_CLOSED_ANGLE) coverState = COVER_CLOSED;
    else if (servoCurrentAngle == SERVO_OPEN_ANGLE) coverState = COVER_OPEN;
    pushCoverStateToBlynk();   // "sent ... along with when status changes"
  }
}

const char* coverStateName() {
  switch (coverState) {
    case COVER_OPEN:     return "OPEN";
    case COVER_CLOSING:  return "CLOSING";
    case COVER_CLOSED:   return "CLOSED";
    case COVER_OPENING:  return "OPENING";
  }
  return "?";
}

void pushFc37ToBlynk(int rainRaw);   // forward use below

// =============== Rain-cover state machine ===================================
// Design choice: once a cycle is running, the rain sensor alone decides whether
// the cover closes. The forecast is shown before a cycle to help the user
// decide; it never blocks or delays a close. If the sensor closes the cover
// when the forecast said rain was unlikely, the event message says so, as a
// prompt to check the sensor.
void closeCover() {
  if (coverState == COVER_OPEN) {
    coverState = COVER_CLOSING;
    servoBeginMove(SERVO_CLOSED_ANGLE, "CLOSING");
    String msg = "Rain detected - cover closing";
    if (forecastValid && !isnan(forecastPrecipAvg6h) &&
        forecastPrecipAvg6h < RAIN_LOW_FORECAST_PROB_PCT) {
      msg += " (NOTE: forecast only gave " + String(forecastPrecipAvg6h, 0) +
             "% rain probability - worth checking this is genuine rain, "
             "not a false reading)";
    }
    Blynk.logEvent("rain_cover_closed", msg);
  }
}

void openCover() {
  if (coverState == COVER_CLOSED) {
    coverState = COVER_OPENING;
    servoBeginMove(SERVO_OPEN_ANGLE, "OPENING");
  }
}

// =============== Manual cover override (Blynk V18 / V19) ====================
// These act on the cover whatever the cycle or cover state, so the mechanism
// can be demonstrated without running a full cycle. They are logged with a
// MANUAL_OVERRIDE tag to tell them apart from rain-triggered moves.
// Known interaction: during a cycle the rain logic stays active, so a manual
// close in dry conditions is reopened after the 5-minute dry delay.
void manualOverrideClose() {
  Serial.println("MANUAL_OVERRIDE: close requested");
  coverState = COVER_CLOSING;
  servoBeginMove(SERVO_CLOSED_ANGLE, "MANUAL_OVERRIDE_CLOSING");
}

void manualOverrideOpen() {
  Serial.println("MANUAL_OVERRIDE: open requested");
  coverState = COVER_OPENING;
  servoBeginMove(SERVO_OPEN_ANGLE, "MANUAL_OVERRIDE_OPENING");
}

// Called once per FC-37 sample (every 15 s during a cycle).
// Closing: a dry baseline follows the plate's slow drift. Samples that sit
// below it are counted; a small rebound does not reset the count, because the
// test is "still wet?", not "did it fall further?". A drop of >=500 counts
// closes after 2 samples; a drop of >=200 needs 8, so drizzle is caught while
// a single splash or noise spike clears by itself.
// Reopening: reading above 3500 for 5 minutes, cancelled by fresh wetting.
void updateRainCoverLogic(int rainRaw) {
  lastRainReading = rainRaw;   // most recent raw sample - always kept current, reported on V6

  if (dryBaselineRaw < 0) {
    dryBaselineRaw = rainRaw;   // first reading this cycle - nothing to compare yet
    return;
  }

  int dropNow = dryBaselineRaw - rainRaw;        // positive = currently below the tracked dry baseline
  bool lightWet  = dropNow >= RAIN_LIGHT_DROP_THRESHOLD;
  bool strongWet = dropNow >= RAIN_ACTIVATE_DROP_THRESHOLD;

  // Activation: only meaningful while the cover isn't already closed/closing.
  if (coverState == COVER_OPEN || coverState == COVER_OPENING) {
    if (lightWet) {
      wetSampleStreak++;
    } else {
      wetSampleStreak = 0;
      dryBaselineRaw = rainRaw;   // still dry (or back to dry) - keep baseline tracking current conditions
    }

    if ((strongWet && wetSampleStreak >= RAIN_ACTIVATE_CONFIRM_SAMPLES) ||
        (wetSampleStreak >= RAIN_LIGHT_CONFIRM_SAMPLES)) {
      wetSampleStreak = 0;
      closeCover();
    }
  }

  // Retraction: only meaningful while the cover is closed/closing.
  if (coverState == COVER_CLOSED || coverState == COVER_CLOSING) {
    if (lightWet && retractDelayStartMillis != 0) {
      retractDelayStartMillis = 0;   // fresh rain cancels the pending reopening
    }
    if (rainRaw > RAIN_RETRACT_THRESHOLD) {
      if (retractDelayStartMillis == 0) {
        retractDelayStartMillis = millis();
      } else if (millis() - retractDelayStartMillis >= RAIN_RETRACT_DELAY_MS) {
        retractDelayStartMillis = 0;
        openCover();
      }
    } else {
      retractDelayStartMillis = 0;   // dropped back at/below the threshold - no countdown pending
    }
  }

  // Event-driven Blynk push: whenever FC-37 drops >1000 from the last pushed value.
  if (fc37PushBaseline >= 0 && (fc37PushBaseline - rainRaw) > FC37_EVENT_PUSH_DROP) {
    pushFc37ToBlynk(rainRaw);
    fc37PushBaseline = rainRaw;
  }
}

// =============== Moisture / drying health (Magnus-Tetens) ===================
float saturationVaporPressure(float tC) {
  return 6.112 * exp((17.67 * tC) / (tC + 243.5));
}

// MPC = e_cloth - e_ambient (hPa): vapour pressure near the cloth minus
// ambient, positive while the cloth is giving off moisture. Check: Ta=20 C,
// RHa=60 %, Tc=18 C, RHc=75 % gives about +1.44 hPa ("good drying").
void computeDryingHealth() {
  if (isnan(cachedTa) || isnan(cachedRHa) || isnan(cachedTc) || isnan(cachedRHc)) {
    lastMpc = NAN; lastMpcLabel = "NA"; lastDd = NAN;
    return;
  }
  float ea = saturationVaporPressure(cachedTa) * cachedRHa / 100.0;
  float ec = saturationVaporPressure(cachedTc) * cachedRHc / 100.0;
  lastMpc = ec - ea;

  if (lastMpc >= MPC_GOOD_THRESHOLD)        { lastMpcLevel = MPC_GOOD;        lastMpcLabel = "good drying rate"; }
  else if (lastMpc <= MPC_SLOWED_THRESHOLD) { lastMpcLevel = MPC_SLOWED;      lastMpcLabel = "drying has slowed"; }
  else                                      { lastMpcLevel = MPC_IN_PROGRESS; lastMpcLabel = "drying in progress"; }

  lastDd = cachedRHc - cachedRHa;
  // The "drying_complete" event is raised by checkCycleCompletion().
}

// =============== Weather / Open-Meteo (HTTPS, ESP32-side) ==================
int currentHourOfDay() {
  struct tm timeinfo;
  if (!getLocalTime(&timeinfo, 10)) return -1;
  return timeinfo.tm_hour;
}

bool fetchWeather() {
  WiFiClientSecure client;
  client.setInsecure();   // public forecast data, so the certificate is not checked (see SECURITY in the header)
  HTTPClient https;
  if (!https.begin(client, OPEN_METEO_URL)) {
    logWeatherAction("https.begin() failed");
    return false;
  }
  int code = https.GET();
  if (code != HTTP_CODE_OK) {
    logWeatherAction("GET failed");
    https.end();
    return false;
  }
  String payload = https.getString();
  https.end();

  DynamicJsonDocument doc(8192);
  DeserializationError err = deserializeJson(doc, payload);
  if (err) {
    logWeatherAction("JSON parse failed");
    return false;
  }

  JsonArray dailyEt0     = doc["daily"]["et0_fao_evapotranspiration"].as<JsonArray>();
  JsonArray hourlyPrecip = doc["hourly"]["precipitation_probability"].as<JsonArray>();
  if (dailyEt0.size() == 0 || hourlyPrecip.size() == 0) {
    logWeatherAction("unexpected response shape");
    return false;
  }

  forecastEt0 = dailyEt0[0].as<float>();

  int hour = currentHourOfDay();
  if (hour < 0) hour = 0;   // NTP time unavailable - fall back to the start of the array
  float sum = 0;
  int count = 0;
  // Average up to the next 6 hourly values, limited to what the API returned
  // (forecast_days=1 can run short late in the day).
  for (int i = hour; i < hour + 6 && i < (int)hourlyPrecip.size(); i++) {
    sum += hourlyPrecip[i].as<float>();
    count++;
  }
  forecastPrecipAvg6h = (count > 0) ? (sum / count) : NAN;

  return true;
}

// First match wins, so a day that meets more than one condition gets a single
// recommendation: low ET0 or likely rain takes priority over "good".
const char* evaluateRecommendation(float et0, float precipAvg) {
  if (et0 <= 1.0 || (!isnan(precipAvg) && precipAvg >= 70.0)) return "wet, humid day, indoor drying";
  if (et0 > 1.0 && et0 < 3.0)                                  return "outdoor drying will take longer";
  return "good day to dry outdoors";
}

void pushForecastToBlynk();   // forward use below

void attemptWeatherFetch() {
  logWeatherAction("attempting Open-Meteo fetch");
  bool ok = fetchWeather();
  if (ok) {
    forecastValid = true;
    weatherRetryCount = 0;
    lastRecommendationMsg = evaluateRecommendation(forecastEt0, forecastPrecipAvg6h);
    pushForecastToBlynk();
    cycleState = CYCLE_AWAITING_CONFIRM;
  } else {
    weatherRetryCount++;
    if (weatherRetryCount >= WEATHER_MAX_RETRIES) {
      Blynk.logEvent("weather_unavailable", "Weather data unavailable after 5 retries");
      forecastValid = false;
      lastRecommendationMsg = "weather unavailable - proceed at your own judgement";
      pushForecastToBlynk();
      cycleState = CYCLE_AWAITING_CONFIRM;   // fails open - still lets the user decide
    } else {
      weatherRetryPending = true;
      weatherLastAttemptMillis = millis();
    }
  }
}

// =============== Blynk: pushes + virtual pin handlers =======================
const char* cycleStateName() {
  switch (cycleState) {
    case CYCLE_STANDBY:          return "STANDBY";
    case CYCLE_FETCHING_WEATHER: return "FETCHING_WEATHER";
    case CYCLE_AWAITING_CONFIRM: return "AWAITING_CONFIRM";
    case CYCLE_ACQUIRING:        return "MONITORING";
  }
  return "?";
}

void pushForecastToBlynk() {
  Blynk.virtualWrite(V0, forecastEt0);
  Blynk.virtualWrite(V1, lastRecommendationMsg);
  Blynk.virtualWrite(V2, forecastPrecipAvg6h);
  logBlynkAction("pushed forecast (V0/V1/V2)");
}

void pushFc37ToBlynk(int rainRaw) {
  Blynk.virtualWrite(V6, rainRaw);
  logBlynkAction("event push: FC-37 drop (V6)");
}

void pushCoverStateToBlynk() {
  Blynk.virtualWrite(V16, coverStateName());
  Blynk.virtualWrite(V17, cycleStateName());
  logBlynkAction("event push: cover/cycle state (V16/V17)");
}

// Blynk rejects the text "nan" on a Double datastream, so the widget simply
// stays blank/stale. Never send NaN - log it instead so it is visible.
void blynkWriteValid(int pin, float v, const char* what) {
  if (isnan(v)) {
    Serial.printf("WARNING: %s is NA - V%d not updated this push\n", what, pin);
    return;
  }
  Blynk.virtualWrite(pin, v);
}

void pushAllSensorsToBlynk() {
  Blynk.virtualWrite(V6, lastRainReading < 0 ? 0 : lastRainReading);
  blynkWriteValid(V7,  cachedTa,  "ambient T");
  blynkWriteValid(V8,  cachedRHa, "ambient RH");
  blynkWriteValid(V9,  cachedTc,  "near-cloth T");
  blynkWriteValid(V10, cachedRHc, "near-cloth RH");
  blynkWriteValid(V11, cachedLux, "light");
  blynkWriteValid(V12, lastMpc,   "MPC");
  Blynk.virtualWrite(V13, lastMpcLabel);
  blynkWriteValid(V14, lastDd,    "DD");
  Serial.printf("BLYNK_ACTION: sent V7=%.2f V8=%.1f V9=%.2f V10=%.1f V14=%.2f\n",
                cachedTa, cachedRHa, cachedTc, cachedRHc, lastDd);
  Blynk.virtualWrite(V16, coverStateName());
  Blynk.virtualWrite(V17, cycleStateName());
  fc37PushBaseline = lastRainReading;
  logBlynkAction("scheduled push (all sensor datastreams)");
}

// ML results -> Blynk, display only. Called from loop() every
// ML_BLYNK_UPLOAD_INTERVAL_MS (60s); ML itself runs every 15s with each
// sensor sample, so this always uploads the most recent prediction.
void pushMlToBlynk() {
  if (!Blynk.connected() || isnan(mlRemainingMin)) return;
  Blynk.virtualWrite(V20, mlRemainingMin < 0 ? 0.0f : mlRemainingMin);   // remaining drying time, minutes
  Blynk.virtualWrite(V21, mlStatus);                                      // drying status label
  logBlynkAction("ML push (V20/V21)");
}

// =============== Cycle counter + energy / GHG savings (V22/V23/V24) ========
void loadSavings() {
  savingsStore.begin("laundry", true);
  completedCycles   = savingsStore.getUInt("cycles", 0);
  cumEnergySavedKwh = savingsStore.getFloat("kwh", 0.0f);
  cumGhgSavedKg     = savingsStore.getFloat("kgco2", 0.0f);
  savingsStore.end();
  Serial.printf("SAVINGS: restored cycles=%u energy=%.3f kWh ghg=%.3f kg CO2 "
                "(per cycle: %.4f kWh, %.5f kg CO2)\n", completedCycles, cumEnergySavedKwh,
                cumGhgSavedKg, ENERGY_SAVED_KWH_PER_CYCLE, GHG_SAVED_KG_PER_CYCLE);
}

void storeSavings() {
  savingsStore.begin("laundry", false);
  savingsStore.putUInt("cycles", completedCycles);
  savingsStore.putFloat("kwh", cumEnergySavedKwh);
  savingsStore.putFloat("kgco2", cumGhgSavedKg);
  savingsStore.end();
}

void pushSavingsToBlynk() {
  if (!Blynk.connected()) return;
  Blynk.virtualWrite(V22, cumEnergySavedKwh);   // cumulative energy saved, kWh
  Blynk.virtualWrite(V23, cumGhgSavedKg);       // cumulative GHG reduced, kg CO2
  Blynk.virtualWrite(V24, (int)completedCycles);
}

void resetCycleCompletion() {
  cycleComplete = false;
  ddPeakThisCycle = -1000.0f;
  ddBelowSinceMillis = 0;
}

// Called on every 15 s environment sample during an active cycle.
// Complete = DD has reached >= 5 %RH this cycle (cloth was wet) and then
// stays < 2 %RH for DD_COMPLETE_HOLD_MS without interruption.
void checkCycleCompletion() {
  if (cycleState != CYCLE_ACQUIRING || cycleComplete) return;
  if (isnan(cachedRHc) || isnan(cachedRHa)) return;
  float dd = cachedRHc - cachedRHa;
  if (dd > ddPeakThisCycle) ddPeakThisCycle = dd;
  if (ddPeakThisCycle < DD_WET_ARM_THRESHOLD || dd >= DD_COMPLETE_THRESHOLD) {
    ddBelowSinceMillis = 0;
    return;
  }
  if (ddBelowSinceMillis == 0) { ddBelowSinceMillis = millis(); return; }
  if (millis() - ddBelowSinceMillis < DD_COMPLETE_HOLD_MS) return;

  cycleComplete = true;
  completedCycles++;
  cumEnergySavedKwh += ENERGY_SAVED_KWH_PER_CYCLE;
  cumGhgSavedKg     += GHG_SAVED_KG_PER_CYCLE;
  storeSavings();
  mlRemainingMin = 0.0f;
  mlStatus = "Dry (cycle complete)";
  unsigned long durMin = (millis() - cycleStartMillis) / 60000UL;
  Serial.printf("CYCLE_ACTION: complete (DD=%.2f%% < 2%% for 2 min) after %lu min | cycles=%u "
                "energy=%.3f kWh ghg=%.3f kg CO2\n", dd, durMin, completedCycles,
                cumEnergySavedKwh, cumGhgSavedKg);
  if (Blynk.connected()) {
    Blynk.logEvent("drying_complete", "Drying complete - DD below 2%");
    pushSavingsToBlynk();
    pushMlToBlynk();
  }
}

BLYNK_CONNECTED() {
  pushSavingsToBlynk();   // show the stored totals as soon as the dashboard connects
}

BLYNK_WRITE(V3) {   // Manual Start
  if (param.asInt() == 1 && cycleState == CYCLE_STANDBY) {
    logBlynkAction("V3 Manual Start pressed");
    cycleState = CYCLE_FETCHING_WEATHER;
    weatherRetryCount = 0;
    attemptWeatherFetch();
  }
}

BLYNK_WRITE(V4) {   // Continue Drying? (Y/N)
  if (cycleState != CYCLE_AWAITING_CONFIRM) return;
  int answer = param.asInt();
  logBlynkAction(answer == 1 ? "V4 continue = YES" : "V4 continue = NO");
  if (answer == 1) {
    cycleState = CYCLE_ACQUIRING;
    cycleStartMillis = millis();
    lastRainReading = -1;
    dryBaselineRaw = -1;
    wetSampleStreak = 0;
    retractDelayStartMillis = 0;
    fc37PushBaseline = -1;
    dryingCompleteAlarmed = false;
    fc37LastSampleMillis = 0;   // force an immediate first sample of each kind
    envLastSampleMillis = 0;
    blynkPushLastMillis = millis();
    mlResetForNewCycle();   // ML elapsed clock + rolling history start with THIS load
    mlBlynkLastMillis = millis();   // first ML upload 1 min after the cycle starts
    resetCycleCompletion();
#if SIM_MODE
    simResetPlayback();
#endif
  } else {
    cycleState = CYCLE_STANDBY;
  }
}

BLYNK_WRITE(V5) {   // Manual Stop
  if (param.asInt() == 1 && cycleState == CYCLE_ACQUIRING) {
    unsigned long durationMin = (millis() - cycleStartMillis) / 60000UL;
    Serial.printf("CYCLE_ACTION: manual stop, duration=%lu min\n", durationMin);
    cycleState = CYCLE_STANDBY;
    if (coverState == COVER_CLOSED || coverState == COVER_CLOSING) {
      openCover();   // "ensures it is open once drying is manually stopped"
    }
    Blynk.virtualWrite(V21, "No active cycle");   // stop showing a stale ML status
  }
}

// Manual cover override buttons. Bind a Blynk Button in PUSH mode to each, so
// it sends 1 on press; see manualOverrideOpen() / manualOverrideClose().
BLYNK_WRITE(V18) {   // Manual Override: Open cover now
  if (param.asInt() == 1) {
    manualOverrideOpen();
  }
}

BLYNK_WRITE(V19) {   // Manual Override: Close cover now
  if (param.asInt() == 1) {
    manualOverrideClose();
  }
}

// BLYNK_APP_CONNECTED() is the documented convenience name for this event,
// but the installed library (blynkkk/blynk-library) ships that alias
// commented out in BlynkHandlers.h - #define BLYNK_APP_CONNECTED()
// BLYNK_WRITE(InternalPinACON) is present in the source but inactive, so
// the preprocessor never expands it and the literal text fails to compile.
// Writing straight to what the alias would have expanded to works directly.
BLYNK_WRITE(InternalPinACON) {
  // When the app connects, redisplay the last recommendation only. This does
  // not trigger a new Open-Meteo request; V3 (Start) is the one trigger.
  if (forecastValid) pushForecastToBlynk();
}

// =============== CSV logging (Serial/USB only) ==============================
String currentTimestamp() {
  struct tm timeinfo;
  if (!getLocalTime(&timeinfo, 10)) return "NA";
  char buf[25];
  strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &timeinfo);
  return String(buf);
}

void appendFloat(String &row, float v) {
  if (isnan(v)) row += "NA"; else row += String(v, 2);
}

// The only destination is Serial (the laptop over USB). Trade-off: nothing is
// recorded while no laptop is listening on the port.
void writeCsvRow(int rainRaw) {
  String ts = currentTimestamp();
  String row = ts + "," + String(millis()) + "," + String(rainRaw) + "," + String(coverStateName()) + ",";
  appendFloat(row, cachedTa);  row += ",";
  appendFloat(row, cachedRHa); row += ",";
  appendFloat(row, cachedTc);  row += ",";
  appendFloat(row, cachedRHc); row += ",";
  appendFloat(row, cachedLux); row += ",";
  appendFloat(row, lastMpc);   row += ",";
  row += String(lastMpcLabel) + ",";
  appendFloat(row, lastDd);    row += ",";
  appendFloat(row, mlRemainingMin); row += ",";   // ML columns (added 2026-12-02)
  row += String(mlStatus);

  Serial.println(row);
}

// =============== Sampling ====================================================
void sampleFc37AndUpdateCover() {
  int rainRaw;
#if SIM_MODE
  rainRaw = simReadRainRaw();
#else
  rainRaw = analogRead(RAIN_AO_PIN);
#endif
  updateRainCoverLogic(rainRaw);
  writeCsvRow(rainRaw);
}

// Reads one DHT22 into t/rh. On failure, keeps the previous good value for
// up to DHT_HOLD_LAST_GOOD_MS, otherwise sets NA. Always reports failures.
void readDht(DHT &sensor, const char* name, float &t, float &rh, DhtHealth &h) {
  float nt  = sensor.readTemperature();
  float nrh = sensor.readHumidity();
  h.reads++;
  if (!isnan(nt) && !isnan(nrh) && nrh >= 0.0f && nrh <= 100.0f && nt > -40.0f && nt < 80.0f) {
    t = nt; rh = nrh; h.lastGoodMs = millis(); h.consecutive = 0;
    return;
  }
  h.fails++; h.consecutive++;
  bool hold = (h.lastGoodMs != 0) && (millis() - h.lastGoodMs <= DHT_HOLD_LAST_GOOD_MS);
  if (!hold) { t = NAN; rh = NAN; }
  Serial.printf("WARNING: %s read failed (%u in a row, %lu of %lu reads) - %s\n", name,
                h.consecutive, (unsigned long)h.fails, (unsigned long)h.reads,
                hold ? "holding last good value" : "value is NA (not sent to Blynk)");
}

void sampleEnvironmentSensors() {
#if SIM_MODE
  simReadEnvSensors(cachedTa, cachedRHa, cachedTc, cachedRHc, cachedLux);
#else
  readDht(dhtAmbient,   "ambient DHT22 (GPIO32)",    cachedTa, cachedRHa, ambientDhtHealth);
  readDht(dhtNearCloth, "near-cloth DHT22 (GPIO16)", cachedTc, cachedRHc, clothDhtHealth);
  cachedLux = lightMeter.readLightLevel();
#endif
  if (!cycleComplete) runMlInference();   // every env sample (15s) - no-op unless a cycle is running
  checkCycleCompletion();                  // DD < 2 % rule -> cycle counter + savings (V22/V23/V24)
}

// =============== ML inference (display-only - never drives the cover) ======
// Clears the rolling history; called when a new drying cycle starts so the
// 300s rolling features and the elapsed-time clock belong to THIS load only.
void mlResetForNewCycle() {
  mlHistoryCount = 0;
  mlRemainingMin = NAN;
  mlStatus = "NA";
  bool outside = mlDryWeightG < ML_TRAINED_DRY_MIN_G || mlDryWeightG > ML_TRAINED_DRY_MAX_G ||
                 mlWetWeightG < ML_TRAINED_WET_MIN_G || mlWetWeightG > ML_TRAINED_WET_MAX_G;
  Serial.printf("ML_ACTION: new cycle, load dry=%.1f g wet=%.1f g%s\n", mlDryWeightG, mlWetWeightG,
                outside ? " (WARNING: outside the 35 g / 68-83 g loads the model was trained on - "
                          "predictions are indicative only)" : "");
}

void runMlInference() {
  if (cycleState != CYCLE_ACQUIRING) return;
  if (isnan(cachedTa) || isnan(cachedRHa) || isnan(cachedTc) || isnan(cachedRHc)) {
    Serial.println("ML_ACTION: skipped - invalid DHT22 reading this sample");
    return;
  }
  SensorRecord r = { (millis() - cycleStartMillis) / 1000.0f, cachedTa, cachedTc, cachedRHa, cachedRHc };
  if (mlHistoryCount < ML_HISTORY_CAPACITY) {
    mlHistory[mlHistoryCount++] = r;
  } else {
    memmove(mlHistory, mlHistory + 1, sizeof(SensorRecord) * (ML_HISTORY_CAPACITY - 1));
    mlHistory[ML_HISTORY_CAPACITY - 1] = r;
  }

  float features[regression_model::MODEL_FEATURE_COUNT];
  calculateEngineeredFeatures(mlHistory, mlHistoryCount, mlDryWeightG, mlWetWeightG, features);
  float remainingSec = regression_model::predictRemainingTimeSec(features);
  int stage = classification_model::predictDryingStageIndex(features, nullptr);
  mlRemainingMin = remainingSec / 60.0f;
  mlStatus = classification_model::DRYING_STAGE_NAMES[stage];
  Serial.printf("ML_ACTION: elapsed=%.0fs remaining=%.1f min status=%s\n",
                r.elapsed_time_sec, mlRemainingMin, mlStatus);
}

// =============== Boot-time push-interval prompt =============================
// Asks once, over Serial, how often to push to Blynk - so this can be
// changed run-to-run while debugging connectivity without reflashing. Blocks
// for up to PUSH_INTERVAL_PROMPT_TIMEOUT_MS waiting for a typed number;
// times out to BLYNK_PUSH_INTERVAL_DEFAULT_MS if nothing is typed, so a
// board running unattended (no one at the Serial Monitor) still boots
// normally instead of hanging forever on this prompt.
void askPushIntervalAtBoot() {
  Serial.println();
  Serial.println("How often should sensor data be pushed to Blynk (seconds)?");
  Serial.print("Type a number ("); Serial.print(BLYNK_PUSH_INTERVAL_MIN_S);
  Serial.print("-"); Serial.print(BLYNK_PUSH_INTERVAL_MAX_S);
  Serial.print(") and press Enter, or wait "); Serial.print(PUSH_INTERVAL_PROMPT_TIMEOUT_MS / 1000);
  Serial.println("s for the default (60s).");
  Serial.print("> ");

  String input = "";
  bool gotInput = false;
  unsigned long waitStart = millis();
  while (millis() - waitStart < PUSH_INTERVAL_PROMPT_TIMEOUT_MS) {
    if (Serial.available()) {
      char c = (char)Serial.read();
      if (c == '\n' || c == '\r') {
        if (input.length() > 0) { gotInput = true; break; }
      } else if (isDigit(c)) {
        input += c;
        waitStart = millis();   // typing resets the timeout so slow typists aren't cut off
      }
    }
  }
  Serial.println(input);

  long seconds = input.toInt();
  if (gotInput && seconds >= (long)BLYNK_PUSH_INTERVAL_MIN_S && seconds <= (long)BLYNK_PUSH_INTERVAL_MAX_S) {
    blynkPushIntervalMs = (unsigned long)seconds * 1000UL;
    Serial.print("Push interval set to "); Serial.print(seconds); Serial.println("s for this run.");
  } else {
    blynkPushIntervalMs = BLYNK_PUSH_INTERVAL_DEFAULT_MS;
    if (gotInput) {
      Serial.print("Out of range ("); Serial.print(BLYNK_PUSH_INTERVAL_MIN_S); Serial.print("-");
      Serial.print(BLYNK_PUSH_INTERVAL_MAX_S); Serial.println("s) - using default 60s instead.");
    } else {
      Serial.println("No input received - using default 60s.");
    }
  }
}

// =============== setup() / loop() ===========================================
void setup() {
  Serial.begin(115200);
  delay(300);

  askPushIntervalAtBoot();   // ask BEFORE Wi-Fi/Blynk connect, so the answer is
                              // locked in before anything else happens this run

  loadSavings();             // cycle counter + cumulative kWh / kg CO2 from flash (V22/V23/V24)

  analogReadResolution(12);
  coverServo.setPeriodHertz(50);
  coverServo.attach(SERVO_PIN, 500, 2400);
  coverServo.write(SERVO_OPEN_ANGLE);   // park open at boot - nothing to ramp yet
  servoCurrentAngle = SERVO_OPEN_ANGLE;
  servoTargetAngle  = SERVO_OPEN_ANGLE;
  logServoAction("BOOT_PARK", SERVO_OPEN_ANGLE);

  Serial.print("Connecting to Wi-Fi");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  unsigned long wifiStart = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - wifiStart < 15000) {
    delay(300);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("Wi-Fi connected.");
    configTime(GMT_OFFSET_SEC, DAYLIGHT_OFFSET_SEC, "pool.ntp.org", "time.nist.gov");
    struct tm timeinfo;
    if (getLocalTime(&timeinfo, 10000)) Serial.println("Time sync OK.");
    else Serial.println("WARNING: NTP sync failed - continuing with elapsed-time only.");
  } else {
    Serial.println("WARNING: Wi-Fi connect failed - continuing offline for now; loop() will "
                    "keep retrying.");
  }

  Blynk.config(BLYNK_AUTH_TOKEN);
  if (WiFi.status() == WL_CONNECTED) {
    Blynk.connect();
    // Blynk.connect() only starts the handshake, so wait up to 8 s and report
    // the result here; a failure points at secrets.h or the Blynk template.
    Serial.print("Waiting for Blynk to confirm connection");
    unsigned long blynkWaitStart = millis();
    while (!Blynk.connected() && millis() - blynkWaitStart < 8000) {
      Blynk.run();
      delay(200);
      Serial.print(".");
    }
    Serial.println();
    if (Blynk.connected()) {
      Serial.println("Blynk connected.");
    } else {
      Serial.println("WARNING: Blynk did NOT confirm connection within 8s. Check: (1) "
                      "secrets.h has real BLYNK_TEMPLATE_ID/NAME/AUTH_TOKEN values, not "
                      "placeholders, (2) a Template with matching V0-V17 datastreams exists "
                      "in the Blynk IoT console (blynk.cloud), (3) this device is added under "
                      "that Template. loop() will keep calling Blynk.run(), which retries on "
                      "its own, but if this warning reappears every boot the cause is almost "
                      "certainly (1) or (2), not a transient network blip.");
    }
  } else {
    Serial.println("Skipping Blynk connect attempt - Wi-Fi isn't connected yet; loop() will "
                    "retry Wi-Fi and Blynk together once it is.");
  }

  // --- Sensor / simulation start --------------------------------------------
  // Runs after the Wi-Fi and Blynk checks so the connectivity messages print
  // first, and runs even if they failed, so the sensors are ready once loop()
  // reconnects.
  Serial.println("Checkpoints done - initializing sensors/sim data now.");
#if SIM_MODE
  simInit();
#else
  dhtAmbient.begin();
  dhtNearCloth.begin();
  Wire.begin(21, 22);
  if (!lightMeter.begin()) {
    Serial.println("WARNING: BH1750 not detected - check wiring on GPIO21/22");
  }
  // One-off sensor self-test: proves each DHT22 answers before any cycle
  // starts. A DHT22 needs about 2 s after power-up.
  delay(2100);
  {
    float ta = dhtAmbient.readTemperature(),   rha = dhtAmbient.readHumidity();
    float tc = dhtNearCloth.readTemperature(), rhc = dhtNearCloth.readHumidity();
    Serial.printf("SENSOR_TEST: ambient DHT22 GPIO%d   T=%.1f C RH=%.1f %% -> %s\n", DHT_AMBIENT_PIN,
                  ta, rha, (isnan(ta) || isnan(rha)) ? "FAIL" : "OK");
    Serial.printf("SENSOR_TEST: near-cloth DHT22 GPIO%d T=%.1f C RH=%.1f %% -> %s\n", DHT_NEARCLOTH_PIN,
                  tc, rhc, (isnan(tc) || isnan(rhc)) ? "FAIL" : "OK");
  }
#endif
#if SIM_MODE
  Serial.println("SENSOR_TEST: SIM_MODE = 1 - real DHT22 sensors are NOT being read; "
                 "values come from data/simulation_data.json");
#else
  Serial.println("SENSOR_TEST: SIM_MODE = 0 - real sensors in use");
#endif

  Serial.println("timestamp,elapsed_ms,rain_raw,cover_state,ta,rha,tc,rhc,lux,mpc,mpc_label,dd,ml_remaining_min,ml_status");
  Serial.println("System ready - STANDBY. Press Manual Start (V3) in the Blynk app to begin.");
  Serial.print("Blynk push interval this run: "); Serial.print(blynkPushIntervalMs / 1000); Serial.println("s.");
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    static unsigned long lastWifiAttempt = 0;
    if (millis() - lastWifiAttempt >= 5000) {
      lastWifiAttempt = millis();
      Serial.println("WiFi not connected - attempting reconnect...");
      WiFi.reconnect();
    }
  } else {
    Blynk.run();
  }

  servoUpdate();   // every pass, regardless of sampling cadence - non-blocking ramp

  unsigned long now = millis();

  if (cycleState == CYCLE_ACQUIRING) {
    if (now - fc37LastSampleMillis >= FC37_SAMPLE_INTERVAL_MS) {
      fc37LastSampleMillis = now;
      sampleFc37AndUpdateCover();
    }
    if (now - envLastSampleMillis >= ENV_SAMPLE_INTERVAL_MS) {
      envLastSampleMillis = now;
      sampleEnvironmentSensors();
    }
    if (now - blynkPushLastMillis >= blynkPushIntervalMs) {
      blynkPushLastMillis = now;
      computeDryingHealth();
      pushAllSensorsToBlynk();
    }
    // ML runs every 15s inside sampleEnvironmentSensors(); its latest result
    // is uploaded to Blynk V20/V21 on this fixed 1-minute timer.
    if (now - mlBlynkLastMillis >= ML_BLYNK_UPLOAD_INTERVAL_MS) {
      mlBlynkLastMillis = now;
      pushMlToBlynk();
      pushSavingsToBlynk();
    }
  }

  if (weatherRetryPending && (now - weatherLastAttemptMillis >= WEATHER_RETRY_INTERVAL_MS)) {
    weatherRetryPending = false;
    attemptWeatherFetch();
  }
}
