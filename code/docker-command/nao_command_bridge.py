from __future__ import print_function
from flask import Flask, request
from naoqi import ALProxy
import sys
import time
import signal

app = Flask(__name__)

# --- CONFIGURATION ---
ROBOT_IP = "172.20.10.3"
ROBOT_PORT = 9559

# Global variables
motion = None
life = None
tts = None

# --- LIFECYCLE FUNCTIONS ---

def initialize_robot():
    """Connects to the robot, handles Autonomous Life, and Wakes up."""
    global motion, life, tts
    try:
        print("Connecting to NAO at {}:{}...".format(ROBOT_IP, ROBOT_PORT))
        motion = ALProxy("ALMotion", ROBOT_IP, ROBOT_PORT)
        life = ALProxy("ALAutonomousLife", ROBOT_IP, ROBOT_PORT)
        tts = ALProxy("ALTextToSpeech", ROBOT_IP, ROBOT_PORT)

        # Disable Autonomous Life so it doesn't fight your poses
        if life.getState() != "disabled":
            print("Disabling Autonomous Life...")
            life.setState("disabled")

        # Wake Up (Stiffness 1.0 + Stand Init)
        print("Waking up robot...")
        motion.wakeUp()
        motion.setStiffnesses("RArm", 1.0)
        print("Robot is Awake and Ready.")
        
    except Exception as e:
        print("CRITICAL ERROR: Could not connect to NAO.", e)
        sys.exit(1)

def shutdown_robot(signum=None, frame=None):
    """Safely relaxes the robot on server exit."""
    global motion
    print("\nShutting down... Resting robot.")
    if motion:
        try:
            motion.rest()
        except Exception as e:
            print("Error during rest:", e)
    sys.exit(0)

signal.signal(signal.SIGINT, shutdown_robot)
signal.signal(signal.SIGTERM, shutdown_robot)


# --- MOVEMENT LOGIC ---

def perform_wave():
    global motion, tts

    tts.post.say("Oh! Hellow there, buddy!")

    target_names = ["RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw", "RHand"]
    target_angles = [0.35, -0.69, 1.57, 2.0, 0.0, 1.0]
    default_angles = [1.44, -0.22, 1.19, 0.40, 0.1, 0.30]

    motion.setAngles(target_names, target_angles, 0.2)
    time.sleep(1.0)

    angle_open = 0.8
    angle_closed = 2.0

    for i in range(2):
        motion.setAngles("RElbowRoll", angle_open, 0.5)
        time.sleep(0.4)
        motion.setAngles("RElbowRoll", angle_closed, 0.5)
        time.sleep(0.4)


    motion.setAngles(target_names, default_angles, 0.15)
    

def perform_peace():
    global motion, tts

    tts.post.say("Peace to you to, my friend!")

    target_names = ["RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw", "RHand"]
    
    target_angles = [0.9, 0.2, 0.70, 1.54, 0.0, 0.70]
    default_angles = [1.44, -0.22, 1.19, 0.40, 0.1, 0.30]

  
    motion.setAngles(target_names, target_angles, 0.2)
    
  
    time.sleep(2.5)

    motion.setAngles(target_names, default_angles, 0.15)


def perform_power():
    global motion, tts

    tts.post.say("OH YEAH! POWERRRR!")

    target_names = ["RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw", "RHand"]
    
    target_angles = [0.35, -1.3, 1.57, 2.0, 0.0, 0.0]
    default_angles = [1.44, -0.22, 1.19, 0.40, 0.1, 0.30]

    motion.setAngles(target_names, target_angles, 0.2)
    time.sleep(2.5)

    motion.setAngles(target_names, default_angles, 0.15)




# --- FLASK ENDPOINT ---

@app.route("/movement", methods=["POST"])
def movement():
    data = request.get_json()
    
    if not data or "pose" not in data:
        return "Invalid JSON. Expected {'pose': 'NAME'}", 400

    pose_name = data["pose"]

    if pose_name == "WAVE":
        print("Executing Wave...")
        perform_wave()
        return "Wave completed", 200
        
    elif pose_name == "PEACE":
        print("Executing Peace...")
        perform_peace()
        return "Peace completed", 200
    
    elif pose_name == "POWER":
        print("Executing Power...")
        perform_power()
        return "Power completed", 200

    else:
        return "Unknown pose: " + pose_name, 400

if __name__ == "__main__":
    initialize_robot()
    print("Starting Server on 0.0.0.0:5050")
    try:
        app.run(host="0.0.0.0", port=5050)
    except Exception as e:
        print("Server crashed:", e)
    finally:
        shutdown_robot()