// Loopwerks desktop rig v0 board: pump, valves, sensors and the hard safety layer. UNTESTED ON HARDWARE.
//
// Board: ESP32 DevKit (any ESP32 with Arduino core 3.x). Library: ArduinoJson 7, Adafruit ADS1X15, OneWire,
// DallasTemperature. Speaks the newline delimited JSON protocol in hw/rig_link.py ("loopwerks-rig/0").
//
// The board owns the hard limits. Nothing the host sends can override them:
//   - over pressure (P_TRIP_BAR) -> pump off, supply valve closed, vent open, trip latched
//   - leak sensor wet           -> same
//   - a routine runs past its own timeout -> same
//   - the loop() task stalls    -> the ESP32 task watchdog resets the chip, outputs come up off
// A trip clears only after "safe" AND the cause is gone AND the physical reset button is pressed.
// Independent of this code: a 1.5 bar mechanical relief valve and an e-stop that cuts the pump supply.
//
// Plumbing (one service line, the arm moves the coupling between ports):
//   tank -> pump -> V_SUPPLY -> pressure + temp sensors -> coupling -> port loop -> return -> flow sensor -> V_RETURN -> tank
//   V_VENT (high point, to tank), V_DRAIN (low point, to tank), small air pump + V_AIR for the dry check.

#include <Arduino.h>
#include <ArduinoJson.h>
#include <Adafruit_ADS1X15.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <esp_task_wdt.h>

// ---- pins [ASSUMPTION: match to the wiring on the day] -------------------------------------------------
const int PIN_PUMP_PWM = 25;     // logic level MOSFET to the 12 V pump
const int PIN_V_SUPPLY = 26, PIN_V_RETURN = 27, PIN_V_VENT = 14, PIN_V_DRAIN = 12, PIN_V_AIR = 13;
const int PIN_AIR_PUMP = 33;
const int PIN_FLOW = 34;         // hall flow sensor, pulses (input only pin, external pull up)
const int PIN_LEAK = 35;         // leak sensor comparator output, LOW = wet
const int PIN_FULL = 32;         // optional level/float at the high point vent, LOW = liquid at vent
const int PIN_RESET_BTN = 4;     // physical trip reset, to GND
const int PIN_ONEWIRE = 15;      // DS18B20 on the loop line

// ---- limits and calibration [ASSUMPTION] --------------------------------------------------------------
const float P_TRIP_BAR = 1.5;              // gauge
const float P_SENSOR_FS_BAR = 4.0;         // 0.5-4.5 V ratiometric transducer, 0-4 bar gauge
const float FLOW_PULSES_PER_L = 5880.0;    // YF-S401 class sensor; calibrate by weighing
const char *PROTOCOL = "loopwerks-rig/0";

Adafruit_ADS1115 ads;
OneWire ow(PIN_ONEWIRE);
DallasTemperature temps(&ow);
volatile uint32_t flowPulses = 0;
String tripReason = "";
String rx;

void IRAM_ATTR onFlow() { flowPulses++; }

// ---- outputs -------------------------------------------------------------------------------------------
void pump(float duty) { analogWrite(PIN_PUMP_PWM, (int)(constrain(duty, 0.0f, 1.0f) * 255)); }
// The vent valve is normally open: de-energised = open, so a power loss or reset vents the loop.
void valve(int pin, bool open) {
  bool energise = (pin == PIN_V_VENT) ? !open : open;
  digitalWrite(pin, energise ? HIGH : LOW);
}
void allSafe() {
  pump(0); digitalWrite(PIN_AIR_PUMP, LOW);
  valve(PIN_V_SUPPLY, false); valve(PIN_V_RETURN, false); valve(PIN_V_AIR, false); valve(PIN_V_DRAIN, false);
  valve(PIN_V_VENT, true);                           // vent open: depressurise to the tank
}

// ---- sensors -------------------------------------------------------------------------------------------
float pressureBar() {
  int16_t raw = ads.readADC_SingleEnded(0);
  float v = ads.computeVolts(raw);                    // transducer through a divider sized for the ADS range
  return (v / 5.0f - 0.1f) / 0.8f * P_SENSOR_FS_BAR;  // 10 %..90 % of supply = 0..FS
}
float tempC() { temps.requestTemperatures(); return temps.getTempCByIndex(0); }
bool leakWet() { return digitalRead(PIN_LEAK) == LOW; }

// ---- safety --------------------------------------------------------------------------------------------
void trip(const String &why) {
  allSafe();
  if (tripReason == "") {
    tripReason = why;
    JsonDocument e; e["evt"] = "trip"; e["reason"] = why;
    serializeJson(e, Serial); Serial.println();
  }
}
// Called inside every routine loop. Returns false if the routine must abort.
bool guard(uint32_t t0, float timeout_s) {
  esp_task_wdt_reset();
  if (pressureBar() > P_TRIP_BAR) trip("over_pressure");
  if (leakWet()) trip("leak_sensor");
  if ((millis() - t0) / 1000.0f > timeout_s) trip("routine_timeout");
  return tripReason == "";
}

// ---- routines (each returns its raw data into `out`) ---------------------------------------------------
bool dryCheck(JsonDocument &in, JsonDocument &out) {
  float bar = in["bar"] | 0.3f, window = in["window_s"] | 15.0f;
  uint32_t t0 = millis();
  valve(PIN_V_VENT, false); valve(PIN_V_AIR, true); digitalWrite(PIN_AIR_PUMP, HIGH);
  while (pressureBar() < bar) { if (!guard(t0, 30)) return false; delay(20); }
  digitalWrite(PIN_AIR_PUMP, LOW); valve(PIN_V_AIR, false);
  delay(5000);                                        // stabilise
  JsonArray tr = out["trace_bar"].to<JsonArray>();
  uint32_t ts = millis();
  while ((millis() - ts) / 1000.0f < window) {
    if (!guard(t0, window + 40)) return false;
    tr.add(pressureBar()); delay(1000);
  }
  tr.add(pressureBar());
  out["window_s"] = window;
  valve(PIN_V_VENT, true);
  return true;
}

bool fill(JsonDocument &in, JsonDocument &out) {
  float maxMl = in["max_ml"] | 300.0f, tmo = in["timeout_s_board"] | 60.0f;
  uint32_t t0 = millis(); flowPulses = 0;
  valve(PIN_V_VENT, true); valve(PIN_V_SUPPLY, true); pump(0.6);
  const char *by = "timeout";
  while (true) {
    if (!guard(t0, tmo + 5)) return false;
    float ml = flowPulses / FLOW_PULSES_PER_L * 1000.0f;
    if (digitalRead(PIN_FULL) == LOW) { by = "full_sensor"; break; }
    if (ml >= maxMl) { by = "max_ml"; break; }
    if ((millis() - t0) / 1000.0f > tmo) break;
    delay(10);
  }
  pump(0); valve(PIN_V_SUPPLY, false);
  out["pumped_ml"] = flowPulses / FLOW_PULSES_PER_L * 1000.0f;
  out["duration_s"] = (millis() - t0) / 1000.0f;
  out["stopped_by"] = by;
  return true;
}

// Circulate; sample flow every 0.25 s. Used by flush (fixed volume) and purge (until ripple settles).
float flowLpm(uint32_t pulses, float dt_s) { return pulses / FLOW_PULSES_PER_L / dt_s * 60.0f; }

bool flush(JsonDocument &in, JsonDocument &out) {
  float turnovers = in["turnovers"] | 10.0f, volMl = in["volume_ml"] | 250.0f;
  uint32_t t0 = millis(); flowPulses = 0;
  valve(PIN_V_VENT, false); valve(PIN_V_SUPPLY, true); valve(PIN_V_RETURN, true); pump(0.8);
  JsonArray tr = out["flow_trace_lpm"].to<JsonArray>();
  uint32_t last = 0, lastT = millis();
  while (flowPulses / FLOW_PULSES_PER_L * 1000.0f < turnovers * volMl) {
    if (!guard(t0, 300)) return false;
    delay(1000);
    uint32_t p = flowPulses; tr.add(flowLpm(p - last, (millis() - lastT) / 1000.0f)); last = p; lastT = millis();
  }
  pump(0);
  out["duration_s"] = (millis() - t0) / 1000.0f;
  return true;
}

bool purge(JsonDocument &in, JsonDocument &out) {
  float maxS = in["max_s"] | 175.0f, lim = in["limit_pct"] | 0.1f, settle = in["settle_s"] | 10.0f;
  float minS = in["min_s"] | 0.0f;
  uint32_t t0 = millis();
  valve(PIN_V_SUPPLY, true); valve(PIN_V_RETURN, true); pump(0.8);
  JsonArray tr = out["ripple_trace_pct"].to<JsonArray>();
  float win[8]; int wi = 0; float below = 0, s = 0;
  uint32_t last = flowPulses, lastT = millis();
  bool cycleVent = minS > 0;                          // extended purge: cycle the high point vent
  while (s < maxS) {
    if (!guard(t0, maxS + 10)) return false;
    if (cycleVent) valve(PIN_V_VENT, ((int)s / 5) % 2 == 0);
    delay(125);
    uint32_t p = flowPulses; win[wi++ % 8] = flowLpm(p - last, (millis() - lastT) / 1000.0f); last = p; lastT = millis();
    if (wi % 8 == 0) {                                // one ripple sample per second
      float m = 0, v = 0; for (float x : win) m += x; m /= 8;
      for (float x : win) v += (x - m) * (x - m);
      float rip = m > 0 ? 100.0f * sqrtf(v / 8) / m : 100.0f;
      tr.add(rip); s += 1.0f;
      below = rip < lim ? below + 1.0f : 0.0f;
      if (below >= settle && s >= minS) break;
    }
  }
  pump(0); valve(PIN_V_VENT, false);
  out["purge_s"] = s; out["converged"] = below >= settle;
  return true;
}

bool hold(JsonDocument &in, JsonDocument &out) {
  float bar = in["bar"] | 1.0f, stab = in["stabilise_s"] | 30.0f, hs = in["hold_s"] | 120.0f;
  if (bar > P_TRIP_BAR) { trip("over_pressure"); return false; }
  uint32_t t0 = millis(); flowPulses = 0;
  valve(PIN_V_VENT, false); valve(PIN_V_RETURN, false); valve(PIN_V_SUPPLY, true); pump(0.35);
  while (pressureBar() < bar) { if (!guard(t0, 30)) return false; delay(5); }
  pump(0); valve(PIN_V_SUPPLY, false);                // isolate
  out["pumped_ml"] = flowPulses / FLOW_PULSES_PER_L * 1000.0f;   // flow sensor on supply side [ASSUMPTION]
  uint32_t ts = millis();
  while ((millis() - ts) / 1000.0f < stab) { if (!guard(t0, stab + hs + 60)) return false; delay(200); }
  JsonArray pr = out["pres_bar"].to<JsonArray>(), tc = out["temp_c"].to<JsonArray>();
  ts = millis();
  while ((millis() - ts) / 1000.0f <= hs) {
    if (!guard(t0, stab + hs + 60)) return false;
    pr.add(pressureBar()); tc.add(tempC());
    delay(4000);                                      // DS18B20 at 12 bit takes 750 ms; 4 s spacing, ~31 samples
  }
  valve(PIN_V_VENT, true);                            // release
  return true;
}

bool drain(JsonDocument &in, JsonDocument &out) {
  uint32_t t0 = millis();
  valve(PIN_V_VENT, true); valve(PIN_V_DRAIN, true);
  while ((millis() - t0) < 10000) { if (!guard(t0, 30)) return false; delay(100); }
  valve(PIN_V_DRAIN, false);
  out["duration_s"] = (millis() - t0) / 1000.0f;
  return true;
}

// ---- protocol ------------------------------------------------------------------------------------------
void reply(JsonDocument &in, JsonDocument &out, bool ok, const String &err = "") {
  out["id"] = in["id"]; out["ok"] = ok;
  if (!ok) out["error"] = err;
  serializeJson(out, Serial); Serial.println();
}

void handle(const String &line) {
  JsonDocument in, out;
  if (deserializeJson(in, line)) return;              // ignore noise
  String cmd = in["cmd"] | "";
  if (cmd == "hello") {
    out["protocol"] = PROTOCOL; out["fw"] = "rig_v0 0.1"; out["p_trip_bar"] = P_TRIP_BAR;
    return reply(in, out, true);
  }
  if (cmd == "safe") { allSafe(); out["pump"] = false; out["vent"] = true; return reply(in, out, true); }
  if (cmd == "status") {
    out["tripped"] = tripReason; out["p_bar"] = pressureBar(); out["t_c"] = tempC(); out["wet"] = leakWet();
    return reply(in, out, true);
  }
  if (tripReason != "") return reply(in, out, false, "tripped: " + tripReason);
  bool ok;
  if (cmd == "dry_check") ok = dryCheck(in, out);
  else if (cmd == "fill") ok = fill(in, out);
  else if (cmd == "flush") ok = flush(in, out);
  else if (cmd == "purge") ok = purge(in, out);
  else if (cmd == "hold") ok = hold(in, out);
  else if (cmd == "leak") { out["wet"] = leakWet(); ok = true; }
  else if (cmd == "drain") ok = drain(in, out);
  else return reply(in, out, false, "unknown command " + cmd);
  if (!ok) return reply(in, out, false, "tripped: " + tripReason);
  reply(in, out, true);
}

void setup() {
  for (int p : {PIN_V_SUPPLY, PIN_V_RETURN, PIN_V_VENT, PIN_V_DRAIN, PIN_V_AIR, PIN_AIR_PUMP}) pinMode(p, OUTPUT);
  pinMode(PIN_PUMP_PWM, OUTPUT);
  allSafe();                                          // outputs safe before anything else
  pinMode(PIN_FLOW, INPUT); pinMode(PIN_LEAK, INPUT); pinMode(PIN_FULL, INPUT_PULLUP);
  pinMode(PIN_RESET_BTN, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_FLOW), onFlow, RISING);
  Serial.begin(115200);
  Wire.begin();
  if (!ads.begin()) trip("adc_missing");
  ads.setGain(GAIN_TWOTHIRDS);
  temps.begin(); temps.setResolution(12);
  esp_task_wdt_config_t wdt = {.timeout_ms = 3000, .idle_core_mask = 0, .trigger_panic = true};
  esp_task_wdt_reconfigure(&wdt);
  esp_task_wdt_add(NULL);
}

void loop() {
  esp_task_wdt_reset();
  if (pressureBar() > P_TRIP_BAR) trip("over_pressure");
  if (leakWet()) trip("leak_sensor");
  if (tripReason != "" && digitalRead(PIN_RESET_BTN) == LOW && !leakWet() && pressureBar() < 0.1f) {
    tripReason = "";                                  // physical reset, and only once the cause is gone
    JsonDocument e; e["evt"] = "reset"; serializeJson(e, Serial); Serial.println();
  }
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') { handle(rx); rx = ""; } else if (rx.length() < 1024) rx += c;
  }
  delay(5);
}
