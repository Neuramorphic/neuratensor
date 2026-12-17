import os

# Tests must never send telemetry.
os.environ["NEURATENSOR_TELEMETRY"] = "0"
