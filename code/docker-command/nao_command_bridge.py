# nao_command_bridge.py
from __future__ import print_function
from flask import Flask, request
from naoqi import ALProxy
import sys
import time

app = Flask(__name__)

# Replace with your NAO robot IP
ROBOT_IP = "172.20.10.3"
ROBOT_PORT = 9559

try:
    motion = ALProxy("ALMotion", ROBOT_IP, ROBOT_PORT)
    # --- ADD THIS LINE ---
    # Turn on stiffness for all joints
    motion.setStiffnesses("Body", 1.0) 
    print("Stiffness enabled.")
except Exception as e:
    print("Could not connect to NAO:", e)
    sys.exit(1)

@app.route("/movement", methods=["POST"])
def movement():
    data = request.get_json()

    if "angles" in data:
        angles = data["angles"]
        if not angles:
            return "No angles provided", 400

        # Ensure names are strings and values are floats
        names = [str(k) for k in angles.keys()]
        values = [float(v) for v in angles.values()]

        try:
            motion.setAngles(names, values, 0.2)
            print("Applied angles:", dict(zip(names, values)))
            return "Angles applied", 200
        except Exception as e:
            print("Error applying angles:", e)
            return "Error moving NAO", 500

    # Case 2: Legacy predefined commands
    command = data.get("command")
    if command == "raise left hand":
        names = ["LShoulderPitch", "LShoulderRoll", "LElbowYaw", "LElbowRoll"]
        values = [1.0, 0.5, 0.0, -1.0]
        motion.setAngles(names, values, 0.2)
        return "Left hand raised", 200

    return "Unknown command", 400


if __name__ == "__main__":
    # Listen on port 5050 to match test.py
    print("Starting NAO command bridge on 0.0.0.0:5050")
    app.run(host="0.0.0.0", port=5050)