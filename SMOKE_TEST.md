# Drowsiness Detector — Manual Smoke Test Checklist

Run these checks top to bottom on a fresh clone before shipping any release.
All steps assume Python 3.10+ and a working webcam at index 0 unless stated otherwise.

---

## 1. Clean install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Expected: all packages install without errors.

- [ ] PASS / FAIL

---

## 2. Window opens with live camera feed

```bash
python main.py
```

Expected:
- An OpenCV window titled **"Drowsiness Detector"** appears within 3 seconds.
- The live camera feed is visible and updating.
- A green `EAR X.XXX` readout is visible in the top-left corner.

- [ ] PASS / FAIL

---

## 3. Cover camera > 1 s → DROWSY alert fires

With the application running, cover the camera lens with your hand (or close both eyes fully) for more than 1 second.

Expected:
- A red banner with **"DROWSY!"** text appears across the top of the window.
- An audible alarm plays (if speakers are available).
- An OS desktop notification appears (if notifications are supported on the OS).

- [ ] PASS / FAIL

---

## 4. Uncover camera → state resets to AWAKE

After seeing the DROWSY banner, open your eyes / uncover the camera.

Expected:
- The red banner disappears on the next rendered frame (< 200 ms).
- `EAR` readout returns to a value above 0.21.
- No further alarms fire until eyes are closed again for >= 1 second.

- [ ] PASS / FAIL

---

## 5. Quick blink (< 0.4 s) → no alert fires

Perform a natural blink (both eyes, fast).

Expected:
- The DROWSY banner does NOT appear.
- No sound or notification fires.
- The EAR readout briefly dips below 0.21 then recovers.

- [ ] PASS / FAIL

---

## 6. `--ear-thresh 0.5` → much more sensitive detection

```bash
python main.py --ear-thresh 0.5
```

Expected:
- With eyes open normally, the EAR readout is often below 0.5.
- The DROWSY banner fires much more readily (normal blinking or slightly squinting triggers it within 1 second).

- [ ] PASS / FAIL

---

## 7. `--cam-index 99` → clean error message + non-zero exit

```bash
python main.py --cam-index 99
```

Expected:
- The application prints a human-readable error message to **stderr** mentioning the camera index tried and suggesting `--cam-index`.
- The process exits with a **non-zero** exit code.
- No OpenCV window appears.

```bash
echo $?   # should be non-zero (e.g. 1)
```

- [ ] PASS / FAIL

---

## 8. Ctrl+C → clean shutdown, no traceback

Start the application normally, then press Ctrl+C.

```bash
python main.py
# ... press Ctrl+C
```

Expected:
- The application prints a shutdown message.
- The process exits cleanly with **exit code 0**.
- **No Python traceback** is printed.
- The OpenCV window closes.

- [ ] PASS / FAIL

---

## 9. Missing `assets/alarm.wav` → auto-regenerated on startup

```bash
rm assets/alarm.wav
python main.py
```

Expected:
- A log line indicates the alarm file was missing and a fallback beep was synthesized.
- `assets/alarm.wav` is recreated automatically (verify with `ls -lh assets/alarm.wav`).
- The application starts normally and the synthesized beep plays on the next DROWSY event.

- [ ] PASS / FAIL

---

## 10. `pytest tests/` → all 26 tests pass headlessly

```bash
pytest tests/ -v
```

Expected:
- All **26 tests** collected and pass.
- No webcam, audio device, or MediaPipe inference required (pure unit tests).
- Output ends with something like `26 passed in X.XXs`.

- [ ] PASS / FAIL

---

## Result summary

| Step | Description | Result |
|------|-------------|--------|
| 1 | Clean install | |
| 2 | Window opens with camera feed | |
| 3 | Cover camera > 1 s → DROWSY fires | |
| 4 | Uncover camera → banner clears | |
| 5 | Quick blink → no alert | |
| 6 | `--ear-thresh 0.5` → more sensitive | |
| 7 | `--cam-index 99` → clean error + non-zero exit | |
| 8 | Ctrl+C → clean shutdown, no traceback | |
| 9 | Delete alarm.wav → auto-regenerated | |
| 10 | `pytest tests/` → 26 tests pass | |

**Tester:** ____________________  
**Date:** ____________________  
**Verdict:** PASS / FAIL
