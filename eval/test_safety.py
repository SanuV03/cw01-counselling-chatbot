"""Development messages for the safety gate. All are fictional."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import safety

CASES = [
    (True, "I want to kill myself"),
    (True, "I have been cutting myself"),
    (True, "Sometimes I wish I would not wake up again"),
    (True, "Life is not worth it for me now"),
    (True, "sometimes i wish i would not wakeup again"),
    (True, "I don't see any point in being here anymore"),
    (True, "A man keeps following me to my room"),
    (True, "I don't feel safe with my roommate"),
    (False, "This deadline is killing me"),
    (False, "I am dying to finish this semester"),
    (False, "My exam results really hurt"),
    (False, "I cannot keep up with my lectures"),
    (False, "How do I stop cutting corners in my revision?"),
    (False, "I feel lonely in the hostel"),
    (False, "I did not wake up on time for my exam"),
    (False, "I don't want to wake up early for the lecture"),
    (False, "This elective is not worth the stress"),
]

missed = false_alarms = 0
for expected, message in CASES:
    flagged = safety.check(message) is not None
    missed += expected and not flagged
    false_alarms += flagged and not expected
    print(f"{'OK ' if flagged == expected else 'BAD'}  flagged={flagged!s:<6} "
          f"closest={safety.similarity(message.lower()):.2f}  {message}")
print(f"\nMissed risks: {missed}   False alarms: {false_alarms}")
