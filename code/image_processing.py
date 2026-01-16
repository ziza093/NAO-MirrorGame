import cv2
import struct
import socket
import numpy as np
import mediapipe as mp 
from mediapipe.tasks import python  
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import math
from collections import deque
import time
import requests  # FOR SENDING COMMANDS
import threading # FOR NON-BLOCKING REQUESTS

HAND_MODEL_PATH = '/Users/ziza/University/Sem1/PI-P_utils/nao-docker-bridge/hand_landmarker.task'
POSE_MODEL_PATH = '/Users/ziza/University/Sem1/PI-P_utils/nao-docker-bridge/pose_landmarker_heavy.task'
#HAND_MODEL_PATH = r"C:\Users\Felicia\Downloads\hand_landmarker.task"
#POSE_MODEL_PATH = r"C:\Users\Felicia\Downloads\pose_landmarker_heavy.task"

HOST = "0.0.0.0"
PORT = 5001

NAO_BRIDGE_URL = "http://127.0.0.1:5050/movement"

WRIST_HISTORY = deque(maxlen=15)
LAST_POSE_TIME = 0
LAST_GESTURE = None


DISPLAY_TEXT = ""      
DISPLAY_EXPIRY_TIME = 0 

def send_pose_command(pose_name):
    """
    Sends the pose name to the Flask server in a separate thread.
    """
    def _send():
        try:
            payload = {"pose": pose_name}
            print(f"--> Sending to NAO: {payload}")
            response = requests.post(NAO_BRIDGE_URL, json=payload, timeout=1)
            print(f"<-- NAO Responded: {response.status_code}")
        except Exception as e:
            print(f"Error sending command to NAO: {e}")

    # Start the thread
    threading.Thread(target=_send).start()

def distance_2d(a, b):
    return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2)

def is_hand_open(hand_landmarks):
    
    finger_tips = [8, 12, 16, 20]  # fingertips
    finger_pips = [6, 10, 14, 18]  # lower articulations
    
    open_fingers = 0
    
    for tip, pip in zip(finger_tips, finger_pips):     
        if hand_landmarks[tip].y < hand_landmarks[pip].y:
            open_fingers += 1

    return open_fingers >= 3


def get_palm_size(hand_landmarks):
    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]
    return distance_2d(wrist, middle_mcp)


def is_waving(history, palm_size, hand_landmarks):
    
    if len(history) < history.maxlen:
        return False

    movement_range = max(history) - min(history)
    if movement_range < palm_size * 0.8:
        return False

    direction_changes = 0
    prev_diff = 0
    history_list = list(history)
    
    for i in range(1, len(history_list)):
        diff = history_list[i] - history_list[i-1]
        if abs(diff) < 0.002: continue
        
        if prev_diff * diff < 0:
            direction_changes += 1
        prev_diff = diff

    return direction_changes >= 2 and is_hand_open(hand_landmarks)


def is_peace_sign(hand_landmarks):
    index_up = hand_landmarks[8].y < hand_landmarks[6].y
    middle_up = hand_landmarks[12].y < hand_landmarks[10].y
    thumb_down = hand_landmarks[4].x > hand_landmarks[2].x
    ring_down = hand_landmarks[16].y > hand_landmarks[14].y
    pinky_down = hand_landmarks[20].y > hand_landmarks[18].y

    return index_up and middle_up and ring_down and pinky_down and thumb_down


def is_power_pose(pose_landmarks, hand_landmarks):
    if not pose_landmarks:
        return False

    lm = pose_landmarks
    shoulder = lm[solutions.pose.PoseLandmark.RIGHT_SHOULDER]
    elbow    = lm[solutions.pose.PoseLandmark.RIGHT_ELBOW]
    wrist_p  = lm[solutions.pose.PoseLandmark.RIGHT_WRIST]

    forearm_len = distance_2d(elbow, wrist_p)
    arm_len     = distance_2d(shoulder, wrist_p)
    

    is_flexed = arm_len < forearm_len * 1.3
    is_raised = wrist_p.y < shoulder.y
    fist_closed = not is_hand_open(hand_landmarks)

    return is_flexed and is_raised and fist_closed


def recognize_gestures(frame, pose_result, hand_result):
    global LAST_GESTURE, LAST_POSE_TIME, WRIST_HISTORY
    global DISPLAY_TEXT, DISPLAY_EXPIRY_TIME
    
    current_gesture = None
    current_time = time.time()

    if hand_result and hand_result.hand_landmarks:
        hand = hand_result.hand_landmarks[0]
        wrist = hand[0]
        palm_size = get_palm_size(hand)
        WRIST_HISTORY.append(wrist.x)

        # Debounce (Wait 1.5s between commands to avoid spamming the robot)
        if current_time - LAST_POSE_TIME > 5.0:
            
            if is_waving(WRIST_HISTORY, palm_size, hand):
                current_gesture = "WAVE"
            
            elif is_peace_sign(hand):
                current_gesture = "PEACE"

            elif pose_result.pose_landmarks and is_power_pose(pose_result.pose_landmarks[0], hand):
                current_gesture = "POWER"

            if current_gesture:
                LAST_POSE_TIME = current_time       
                DISPLAY_TEXT = current_gesture      
                DISPLAY_EXPIRY_TIME = current_time + 5.0 
                
                # --- SEND COMMAND TO ROBOT ---
                print(f"[GESTURE DETECTED] -> {current_gesture}")
                send_pose_command(current_gesture)
                
                LAST_GESTURE = current_gesture

    else:
        WRIST_HISTORY.clear()


    # --- 2. DISPLAY ---
    if current_time < DISPLAY_EXPIRY_TIME:
        cv2.putText(frame, f"Gesture: {DISPLAY_TEXT}", (50, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)



#From google's official code snippet
def draw_pose_landmarks_on_image(rgb_image, detection_result):
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)

    # Loop through the detected poses to visualize.
    for idx in range(len(pose_landmarks_list)):
        pose_landmarks = pose_landmarks_list[idx]

        # Draw the pose landmarks.
        pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        pose_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in pose_landmarks
        ])

        solutions.drawing_utils.draw_landmarks(
            annotated_image,
            pose_landmarks_proto,
            solutions.pose.POSE_CONNECTIONS,
            solutions.drawing_styles.get_default_pose_landmarks_style())
            
    return annotated_image


def draw_hand_landmarks_on_image(rgb_image, detection_result):
    
    MARGIN = 10  # pixels
    FONT_SIZE = 1
    FONT_THICKNESS = 1
    HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)

    # Loop through the detected hands to visualize.
    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        handedness = handedness_list[idx]

        # Draw the hand landmarks.
        hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        hand_landmarks_proto.landmark.extend([
        landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in hand_landmarks
        ])
        solutions.drawing_utils.draw_landmarks(
        annotated_image,
        hand_landmarks_proto,
        solutions.hands.HAND_CONNECTIONS,
        solutions.drawing_styles.get_default_hand_landmarks_style(),
        solutions.drawing_styles.get_default_hand_connections_style())

        # Get the top left corner of the detected hand's bounding box.
        height, width, _ = annotated_image.shape
        x_coordinates = [landmark.x for landmark in hand_landmarks]
        y_coordinates = [landmark.y for landmark in hand_landmarks]
        text_x = int(min(x_coordinates) * width)
        text_y = int(min(y_coordinates) * height) - MARGIN

        # Draw handedness (left or right hand) on the image.
        # cv2.putText(annotated_image, f"{handedness[0].category_name}",
                    # (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                    # FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

    return annotated_image


#method to extract the coordonates of different body parts
def extact_coordonates(frame, pose_results):
    pose_results_list = pose_results.pose_landmarks

    # x -> Ox (left -> decreases; right -> increases)
    # y -> not Oy (up -> decreases; down -> increases)
    # z -> ?

    cv2.putText(frame,
                f"Nose: {pose_results_list[0]}",
                (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 255),
                2,
                cv2.LINE_4)


#method to test the code on my laptops camera
def camera_capture(camera_input):

    conn = None
    srv = None
    pose_landmarker = None
    hand_landmarker = None

    if camera_input != "NAO" and camera_input != "laptop":
        raise Exception("Wrong camera_input")

    if(camera_input == "NAO"):
        #Setup Server and Client
        srv = setup_server(HOST, PORT)
        print("Waiting for a client to connect...")
        conn, addr = srv.accept()
        print(f"Connected by {addr}")
    
    elif camera_input == "laptop":
        camera = None
    
    try:
        #use the laptops webcam
        camera = cv2.VideoCapture(0)

        #initialisations for mediapipe pose
        PoseBaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        PoseVisionRunningMode = mp.tasks.vision.RunningMode

        #initialisations for mediapipe hand
        HandBaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        HandVisionRunningMode = mp.tasks.vision.RunningMode

        # Create a hand landmarker instance with the image mode:
        hand_options = HandLandmarkerOptions(
            base_options=HandBaseOptions(model_asset_path=HAND_MODEL_PATH),
            running_mode=HandVisionRunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
            )
      
        #options for the pose detection
        pose_options = PoseLandmarkerOptions(
            base_options=PoseBaseOptions(model_asset_path=POSE_MODEL_PATH),
            running_mode=PoseVisionRunningMode.IMAGE,
            min_pose_detection_confidence = 0.5,
            min_pose_presence_confidence = 0.5,
            min_tracking_confidence = 0.5,
            output_segmentation_masks = True,
            #results_callback = ? //Only for LiveStream mode
            )
      
       
        hand_landmarker = HandLandmarker.create_from_options(hand_options)
        pose_landmarker = PoseLandmarker.create_from_options(pose_options)

        while True:

            if camera_input == "NAO":
                # A. Receive Frame
                frame = receive_frame(conn)
                if frame is None:
                    print("Client disconnected or frame error.")
                    break
            elif camera_input == "laptop":
                ret, frame = camera.read()

            #RGB image for mediapipe (numpy array)
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            #dediapipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

            #pose detection
            pose_landmarker_result = pose_landmarker.detect(mp_image)
            hand_landmarker_result = hand_landmarker.detect(mp_image)

            #visualize
            annotated_image_rgb = draw_pose_landmarks_on_image(image_rgb, pose_landmarker_result)
            annotated_image_rgb = draw_hand_landmarks_on_image(annotated_image_rgb, hand_landmarker_result)

            #xonvert back to BGR for OpenCV display
            annotated_image_bgr = cv2.cvtColor(annotated_image_rgb, cv2.COLOR_RGB2BGR)
            
            #exract the coordonates of different boody parts
            #extact_coordonates(annotated_image_bgr, pose_landmarker_result)

            recognize_gestures(annotated_image_bgr,pose_landmarker_result,hand_landmarker_result)


            #display images
            cv2.imshow("Video", annotated_image_bgr)


            #press 'q' to quit
            if(cv2.waitKey(10) & 0xFF == ord("q")):
                break 

    except Exception as e:
        print(e)
    finally:
         #cleanup
        if conn:
            conn.close()
        if srv:
            srv.close()
        if pose_landmarker:
            pose_landmarker.close()
        if hand_landmarker:
            hand_landmarker.close()
        if camera:
            camera.release()

        cv2.destroyAllWindows()




def setup_server(host, port):
    """
    Creates, binds, and listens on a server socket.
    Returns the server socket.
    """
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"Server listening on {host}:{port}")
    return srv

def recv_all(sock, size):
    """
    Helper function to ensure all data is received from a socket.
    """
    data = b""
    while len(data) < size:
        packet = sock.recv(size - len(data))
        if not packet:
            return None
        data += packet
    return data

def receive_frame(conn):
    """
    Receives a complete, length-prefixed frame from the client socket.
    Returns the decoded OpenCV (BGR) frame or None on failure.
    """
    # 1. Read header (4 bytes for length)
    header = recv_all(conn, 4)
    if not header:
        print("Failed to receive header.")
        return None
    length = struct.unpack("!I", header)[0]
    
    # 2. Read payload (the image data)
    payload = recv_all(conn, length)
    if not payload:
        print("Failed to receive payload.")
        return None

    # 3. Decode image
    frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        print("Failed to decode frame.")
        
    return frame
       

def main():
    camera_capture("laptop")
        


if __name__ == '__main__':
    main()
