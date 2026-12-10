"""
laundry_phase3_capture.py   (revised 2026-12-06)
-------------------------------------------------------------------------
Laptop-side CSV logger for laundry_control_phase3.ino over USB.

Runs alongside Blynk: the ESP32 sends the same readings to Blynk over
Wi-Fi and prints them as CSV rows on the USB serial port; this script
saves those rows to a CSV file on the laptop.

WHAT CHANGED vs the previous version (why nothing was being saved)
  * The old script only started saving AFTER it had seen the boot lines
    "Wi-Fi connected." and "Blynk connected.". If the script was started
    after the board had already booted (the usual case), it never saw
    them and never saved a row. Now every valid data row is saved, no
    matter when the script is started. Connection lines are still shown.
  * The COM port is found automatically if COM_PORT is left as "AUTO".
  * The full path of the CSV file is printed, so you know where to look.
  * The port is opened without toggling DTR/RTS, so opening it does not
    hold the ESP32 in reset.
  * A heartbeat line is printed every 60 s showing rows saved so far.

IMPORTANT: data rows are printed by the ESP32 only while a drying cycle
is running (Blynk: Start (V3), then "Continue drying = YES" (V4)). In
STANDBY the board prints status lines only - that is normal.

Before running
  1. Close the Arduino IDE Serial Monitor / Serial Plotter (only one
     program can use the COM port at a time).
  2. pip install pyserial
  3. python laundry_phase3_capture.py            (auto-detect port)
     python laundry_phase3_capture.py COM7       (or give the port)

Optional: answer the board's boot question "How often should sensor data be
pushed to Blynk (seconds)?" automatically, e.g. every 20 s:
     python laundry_phase3_capture.py --push 20
     python laundry_phase3_capture.py COM5 --push 20
(Typing a number into this window does NOT reach the board - use --push.)

FIX 2026-12-06 (b): a reset of the ESP32 prints boot-ROM text at a different
baud rate, which arrives as garbage characters glued to the next data row.
The old script tried to write those characters to the CSV using the Windows
default code page (cp1252) and crashed with UnicodeEncodeError. Now:
  * the CSV is written as UTF-8,
  * non-printable / garbage characters are stripped from every line,
  * each field of a data row is validated; a row with a damaged timestamp is
    still saved (timestamp = NA, laptop_time is always correct),
  * any unexpected error on one line is reported and skipped - logging
    never stops because of a single bad line.

Stop with Ctrl+C. The file is flushed after every row, so nothing is lost.
"""

import argparse
import csv
import re
import os
import sys
import time
from datetime import datetime

import serial
from serial.tools import list_ports

# ---- Settings ---------------------------------------------------------------
COM_PORT = "AUTO"          # "AUTO" or e.g. "COM5" (Windows) / "/dev/ttyUSB0" (Linux)
BAUD_RATE = 115200
OUTPUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "laundry_phase3_log.csv")

# Exactly as laundry_control_phase3.ino prints it at boot (14 columns).
DEVICE_HEADER = ("timestamp,elapsed_ms,rain_raw,cover_state,ta,rha,tc,rhc,lux,"
                 "mpc,mpc_label,dd,ml_remaining_min,ml_status")
DEVICE_FIELDS = DEVICE_HEADER.split(",")
FILE_HEADER = ["laptop_time"] + DEVICE_FIELDS

# Status lines - never treated as data even if they contain commas.
NON_DATA_PREFIXES = (
    "SERVO_ACTION:", "BLYNK_ACTION:", "ML_ACTION:", "MANUAL_OVERRIDE:", "WEATHER_ACTION:",
    "CYCLE_ACTION:", "SAVINGS:", "SENSOR_TEST:", "WARNING:", "SIM_MODE:", "Connecting to",
    "Waiting for Blynk", "Checkpoints done", "System ready", "Blynk push interval",
    "Skipping Blynk", "Time sync", "How often should", "Type a number", "Push interval",
    "No input received", "Out of range", "WiFi not connected", ">",
)
TIMESTAMP_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}|NA)$")
COVER_STATES = {"OPEN", "CLOSING", "CLOSED", "OPENING"}
BOOT_PROMPT = "How often should sensor data be pushed to Blynk"

# Make console printing safe on any Windows code page.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass


def clean_line(raw):
    """Decode bytes and keep printable ASCII only (drops boot-ROM garbage)."""
    text = raw.decode("utf-8", errors="replace")
    return "".join(ch for ch in text if 32 <= ord(ch) < 127).strip()


USB_SERIAL_CHIPS = ("CP210", "CH340", "CH910", "FTDI", "USB-SERIAL", "USB SERIAL", "UART", "SILICON LABS")


def find_port():
    ports = list(list_ports.comports())
    if not ports:
        sys.exit("No serial ports found. Is the ESP32 plugged in with a DATA USB cable "
                 "(some cables are charge-only)? Is the CP210x/CH340 driver installed?")
    likely = [p for p in ports if any(k in f"{p.description} {p.manufacturer}".upper() for k in USB_SERIAL_CHIPS)]
    print("Serial ports found:")
    for p in ports:
        print(f"   {p.device:<14} {p.description}")
    if len(likely) == 1:
        return likely[0].device
    if len(ports) == 1:
        return ports[0].device
    sys.exit("More than one possible port - run again with the port name, e.g. "
             "python laundry_phase3_capture.py COM5")


def parse_data_row(line):
    """Return (fields, repaired) for a valid data row, else (None, False)."""
    if not line or line == DEVICE_HEADER:
        return None, False
    if any(line.startswith(p) for p in NON_DATA_PREFIXES):
        return None, False
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != len(DEVICE_FIELDS):
        return None, False
    try:
        int(parts[1])                       # elapsed_ms
        int(parts[2])                       # rain_raw
    except ValueError:
        return None, False
    if parts[3] not in COVER_STATES:
        return None, False
    for v in parts[4:10] + [parts[11], parts[12]]:     # numeric columns (or NA)
        if v != "NA":
            try:
                float(v)
            except ValueError:
                return None, False
    repaired = False
    if not TIMESTAMP_RE.match(parts[0]):
        # timestamp was damaged by garbage glued to the start of the line
        m = re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$", parts[0])
        parts[0] = m.group(0) if m else "NA"
        repaired = True
    return parts, repaired


def open_port(port):
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, BAUD_RATE, 1
    ser.dtr = False              # don't hold the ESP32 in reset / bootloader
    ser.rts = False
    ser.open()
    return ser


def main():
    ap = argparse.ArgumentParser(description="Save ESP32 laundry data rows to CSV over USB")
    ap.add_argument("port", nargs="?", help="e.g. COM5 (default: auto-detect)")
    ap.add_argument("--push", type=int, metavar="SECONDS",
                    help="answer the board's boot question (Blynk push interval, 5-3600 s)")
    args = ap.parse_args()
    port = args.port or (find_port() if COM_PORT.upper() == "AUTO" else COM_PORT)
    try:
        ser = open_port(port)
    except serial.SerialException as e:
        sys.exit(f"Could not open {port}: {e}\n"
                 "-> Close the Arduino IDE Serial Monitor/Plotter and any other terminal, "
                 "check the port name in Device Manager, then try again.")

    new_file = not os.path.exists(OUTPUT_CSV) or os.path.getsize(OUTPUT_CSV) == 0
    fh = open(OUTPUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.writer(fh)
    if new_file:
        writer.writerow(FILE_HEADER)
        fh.flush()

    print(f"\nListening on {port} @ {BAUD_RATE} baud")
    print(f"Saving data rows to: {OUTPUT_CSV}")
    print("Rows appear only while a drying cycle is running (Blynk V3 Start -> V4 Yes).\n")

    saved, repaired_rows, skipped, lines_seen, last_beat = 0, 0, 0, 0, time.time()
    try:
        while True:
            try:
                raw = ser.readline()
            except serial.SerialException as e:
                print(f"Serial connection lost ({e}). Reconnecting in 2 s ...")
                time.sleep(2)
                try:
                    ser.close()
                    ser = open_port(port)
                except serial.SerialException:
                    pass
                continue

            if time.time() - last_beat >= 60:
                last_beat = time.time()
                print(f"[{datetime.now():%H:%M:%S}] heartbeat: {lines_seen} lines received, "
                      f"{saved} data rows saved ({repaired_rows} with repaired timestamp), "
                      f"{skipped} unreadable lines skipped")
                if lines_seen == 0:
                    print("   Nothing received at all: wrong port, wrong baud rate, board not "
                          "running, or another program is holding the port.")

            if not raw:
                continue
            lines_seen += 1
            try:
                line = clean_line(raw)
                if not line:
                    continue
                fields, repaired = parse_data_row(line)
                if fields:
                    writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S")] + fields)
                    fh.flush()
                    saved += 1
                    repaired_rows += repaired
                    print(f"SAVED #{saved}{' (timestamp repaired)' if repaired else ''}: {','.join(fields)}")
                    continue
                print(line)
                if BOOT_PROMPT in line and args.push:
                    ser.write(f"{args.push}\n".encode("ascii"))
                    print(f">>> Sent push interval {args.push} s to the board")
                elif line == "Wi-Fi connected.":
                    print(">>> Checkpoint 1 OK (Wi-Fi)")
                elif line == "Blynk connected.":
                    print(">>> Checkpoint 2 OK (Blynk)")
                elif line.startswith("SENSOR_TEST:") and "FAIL" in line:
                    print(">>> A DHT22 failed its boot test - see TROUBLESHOOTING.txt")
            except Exception as e:          # one bad line must never stop logging
                skipped += 1
                print(f"(skipped one unreadable line: {type(e).__name__}: {e})")
    except KeyboardInterrupt:
        print(f"\nStopped. {saved} rows saved to {OUTPUT_CSV} "
              f"({repaired_rows} with repaired timestamp, {skipped} lines skipped)")
    finally:
        fh.close()
        ser.close()


if __name__ == "__main__":
    main()
