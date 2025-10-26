from collections import Counter
import os
for c in os.listdir("Train"):
    print(c, len(os.listdir(f"Train/{c}")))
