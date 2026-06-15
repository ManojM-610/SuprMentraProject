import sys, time
failures = []

def check(label, condition, got=None):
    status = "PASS" if condition else "FAIL"
    msg = f"[{label}] {status}"
    if not condition and got is not None:
        msg += f"  got={got!r}"
    print(msg)
    if not condition:
        failures.append(label)

# ---- Test 5: Gaze mirror correction ----
from gaze_estimator import GazeEstimator
g = GazeEstimator()
le = [(100,115),(130,100),(170,100),(200,115),(170,130),(130,130)]
re = [(300,115),(330,100),(370,100),(400,115),(370,130),(330,130)]
li_left  = [(108,113),(110,112),(112,113),(110,114),(109,113)]   # image-left iris
ri_left  = [(308,113),(310,112),(312,113),(310,114),(309,113)]
r = g.estimate(le, re, li_left, ri_left)
check("5a gaze image-left->RIGHT", r == "RIGHT", r)

li_right = [(188,113),(190,112),(192,113),(190,114),(189,113)]   # image-right iris
ri_right = [(388,113),(390,112),(392,113),(390,114),(389,113)]
r2 = g.estimate(le, re, li_right, ri_right)
check("5b gaze image-right->LEFT", r2 == "LEFT", r2)

# ---- Test 6: Intent engine ----
from intent_engine import IntentEngine
eng = IntentEngine()
t = 100.0
eng.update("RIGHT", "none", t); t += 0.5
cand = eng.get_candidate()
check("6a candidate YES", cand == "YES", cand)
confirmed = eng.update("RIGHT", "intentional", t); t += 0.1
check("6b confirm YES", confirmed == "YES", confirmed)

# ---- Test 7: EMERGENCY ----
eng2 = IntentEngine()
r = eng2.update(None, "double_blink", 200.0)
check("7 EMERGENCY", r == "EMERGENCY", r)

# ---- Test 8: Cooldown ----
eng3 = IntentEngine()
t = 300.0
eng3.update("LEFT", "none", t); t += 0.5
r1 = eng3.update("LEFT", "intentional", t); t += 1.0
eng3.update("LEFT", "none", t); t += 0.5
r2 = eng3.update("LEFT", "intentional", t)
check("8 cooldown NO", r1 == "NO", r1)
check("8 cooldown repeat suppressed", r2 is None, r2)

# ---- Test 9: TTS non-blocking ----
from voice import VoiceOutput
v = VoiceOutput()
if v.enabled:
    t0 = time.time()
    v.speak("YES")
    elapsed = time.time() - t0
    check("9 TTS non-blocking", elapsed < 0.5, elapsed)
    time.sleep(2)
    v.shutdown()
else:
    print("[9 TTS] SKIP - not available")

# ---- Test 10: EAR safe fallbacks ----
from blink_detector import compute_ear
e1 = compute_ear([])
e2 = compute_ear([(0,0),(0,0),(0,0),(0,0),(0,0),(0,0)])
check("10a EAR empty fallback", e1 == 1.0, e1)
check("10b EAR zero-width fallback", e2 == 1.0, e2)

# ---- Test 11: Stabilizer dwell ----
from stabilizer import GazeStabilizer
s = GazeStabilizer()
t = 0.0
res = None
for i in range(11):
    res = s.update("LEFT", t)
    t += 0.1
check("11 stabilizer dwell", res == "LEFT", res)

print()
if failures:
    print("FAILED: " + str(failures))
else:
    print("ALL TESTS PASSED")
