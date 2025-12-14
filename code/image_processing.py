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

# HAND_MODEL_PATH = '/Users/ziza/University/Sem1/PI-P_utils/nao-docker-bridge/hand_landmarker.task'
# POSE_MODEL_PATH = '/Users/ziza/University/Sem1/PI-P_utils/nao-docker-bridge/pose_landmarker_heavy.task'
HAND_MODEL_PATH = r"C:\Users\Felicia\Downloads\hand_landmarker.task"
POSE_MODEL_PATH = r"C:\Users\Felicia\Downloads\pose_landmarker_heavy.task"

WRIST_HISTORY = deque(maxlen=10)
LAST_GESTURE = None


HOST = "0.0.0.0"
PORT = 5001


def distance_2d(a, b):
    return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2)


def is_fist_closed(hand_landmarks):

    wrist = hand_landmarks[0]

    fingertip_ids = [4, 8, 12, 16, 20]  # varful degetelor

    distances = []
    for tip_id in fingertip_ids:
        distances.append(distance_2d(hand_landmarks[tip_id], wrist))

    avg_distance = sum(distances) / len(distances)

    # prag empiric
    return avg_distance < 0.12


def recognize_gestures(frame, pose_result, hand_result):
    global LAST_GESTURE
    gesture = None


    # hello

    if hand_result.hand_landmarks:
        hand = hand_result.hand_landmarks[0]
        wrist = hand[0]

        WRIST_HISTORY.append(wrist.x)

        print(f"Wrist closed: {is_fist_closed(hand)}")

        if len(WRIST_HISTORY) == WRIST_HISTORY.maxlen:
            movement = max(WRIST_HISTORY) - min(WRIST_HISTORY)
            if movement > 0.15 and is_fist_closed(hand):
                gesture = "hello"

    # power - flexare de brat 

    if pose_result.pose_landmarks and hand_result.hand_landmarks:
        lm = pose_result.pose_landmarks[0]

        shoulder = lm[solutions.pose.PoseLandmark.RIGHT_SHOULDER]
        elbow    = lm[solutions.pose.PoseLandmark.RIGHT_ELBOW]
        wrist_p  = lm[solutions.pose.PoseLandmark.RIGHT_WRIST]

        # flexare brat
        forearm_len = distance_2d(elbow, wrist_p)
        arm_len     = distance_2d(shoulder, wrist_p)
        is_flexed = arm_len < forearm_len * 1.3

        # mana ridicata
        is_raised = wrist_p.y < shoulder.y

        # pumn strans
        hand = hand_result.hand_landmarks[0]
        fist_closed = is_fist_closed(hand)

        if is_flexed and is_raised and fist_closed:
            gesture = "power"

    

    # afisare
    if gesture:
        # afisare pe ecran
        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3
        )

        # afisare în terminal 
        if gesture != LAST_GESTURE:
            print(f"[GESTURE DETECTED] -> {gesture}")
            LAST_GESTURE = gesture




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
