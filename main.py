#setting up the imports
import cv2, time, os
import numpy as np
from openvino import Core
from PIL import Image
import ov_utils as f
from ultralytics import YOLO
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-f", default='input_data/img4.jpg', help="specify file -image or video in .mp4 format -to be processed; default is input_data/img4.jpg")
parser.add_argument("-v", action="store_false", help="use in case of a headless device; the output will be saved in disk in any case")
args = parser.parse_args()

BASE_DIR = Path(__file__).resolve().parent
pwd = str(BASE_DIR)

#set the input source
if os.path.isfile(args.f):
    data_source = args.f
else:
    print(f"File {args.f} does not exist.")
    exit(1)

def is_valid_image(file_name):
    try:
        with Image.open(file_name) as img:
            img.verify()
            return True
    except (IOError, SyntaxError):
        return False

isValidVideo = True   
if not data_source.lower().endswith('.mp4'):
    isValidVideo = False

if not isValidVideo:
    isValidImage = is_valid_image(data_source)

if not isValidVideo and not isValidImage:
    print(f"File {data_source} is not a valid image or video file.")
    exit(1)

#if the filename ends with .mp4, check if it is a valid video file
if data_source.lower().endswith('.mp4'):
    isVid, _ = cv2.VideoCapture(data_source).read()
    if not isVid:
        print(f"File {data_source} is not a valid video file.")
        exit(1)



def process_frame(frame_orig, compiled_model, model, input_layer, output_layer, colormap, frame_count=None, start_time=None, isVideo=False):
    #segmentation time
    frame = f.preprocess(frame_orig, input_layer)
    mask = f.inference(compiled_model, frame, output_layer)

    output_frame, output_frame_masked = f.output(mask, frame_orig, colormap, alpha)

    #yolo time
    # Run YOLOv8 tracking on the frame, persisting tracks between frames
    yolo_results = model.track(frame_orig, conf=0.3, iou=0.2, show=False, verbose=False)

    # print(yolo_results[0][1])

    # print(results[0].boxes.data)
    for i in range(len(yolo_results[0])):

        # get the coordinates of the bounding box
        x1 = int(yolo_results[0][i].boxes.data[0][0].item())-1
        y1 = int(yolo_results[0][i].boxes.data[0][1].item())-1
        x4 = int(yolo_results[0][i].boxes.data[0][2].item())-1
        y4 = int(yolo_results[0][i].boxes.data[0][3].item())-1

        # print(f'x1, y1 = {x1, y1}') #top left
        # print(f'x2, y2 = {x4, y1}') #top right
        # print(f'x3, y3 = {x1, y4}') #bottom left
        # print(f'x4, y4 = {x4, y4}') #bottom right

        # # Visualize the results on the frame
        # annotated_frame = yolo_results[0][i].plot()

        # Display the annotated frame
        # cv2.imshow("YOLOv8_Tracking.jpg", annotated_frame)
        # print('colormap : ',colormap[1])

        # print(output_frame[y1][x1]) #H, W
        # print(output_frame[y1][x4]) #H, W
        # print(output_frame[y4][x1]) #H, W
        # print(output_frame[y4][x4]) #H, W
        # print(frame_orig.shape)
        count = 0
        if np.array_equal(output_frame[y1][x1], colormap[1]):
            count+=1

        if np.array_equal(output_frame[y1][x4], colormap[1]):
            count+=1

        if np.array_equal(output_frame[y4][x1], colormap[1]):
            count+=1

        if np.array_equal(output_frame[y4][x4], colormap[1]):
            count+=1

        # print('count : ', count)
        if count>=2:
            # cv2.drawMarker(output_frame_masked, (x1, y1),(0,0,255), markerType=cv2.MARKER_STAR, markerSize=5, thickness=1, line_type=cv2.LINE_AA)
            # cv2.drawMarker(output_frame_masked, (x4, y1),(0,0,255), markerType=cv2.MARKER_STAR, markerSize=5, thickness=1, line_type=cv2.LINE_AA)
            # cv2.drawMarker(output_frame_masked, (x1, y4),(0,0,255), markerType=cv2.MARKER_STAR, markerSize=5, thickness=1, line_type=cv2.LINE_AA)
            # cv2.drawMarker(output_frame_masked, (x4, y4),(0,0,255), markerType=cv2.MARKER_STAR, markerSize=5, thickness=1, line_type=cv2.LINE_AA)
            output_frame_masked = cv2.rectangle(output_frame_masked, (x1,y1), (x4, y4), (0,0,255),2)


    if isVideo:
        #counting the fps
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time    

        #update the output image
        cv2.putText(output_frame_masked, f'FPS: {fps:.2f}', (frame_width - 125, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (38, 0, 255), 1, cv2.LINE_AA)
        try:
            cv2.imshow('output', output_frame_masked)
        except cv2.error as e:
            print(f"Error displaying frame: {e}")          
        out.write(output_frame_masked)
    else:
        if args.v:
            cv2.imshow('output', output_frame_masked)
            cv2.waitKey()
        cv2.imwrite("output_image.jpg", output_frame_masked)
        
    
#initiate openVino runtime
core = Core()

#set the model we are gonna use    
model_path = '/intel/road-segmentation-adas-0001/FP32/road-segmentation-adas-0001'

#set up the colormap, we only need to show the road 
colormap = np.array([[0, 0, 0], [48, 103, 141], [0, 0, 0], [0, 0, 0]])
alpha = 0.5

#get the device
selected_device = f.get_devices(core)

#instantiate the segmentation model
ir_model = core.read_model(model=pwd+model_path+'.xml', weights=pwd+model_path+'.bin')
compiled_model = core.compile_model(model=ir_model, device_name=selected_device)

#get some basic info about the model
input_layer = compiled_model.input(0)
output_layer = compiled_model.output(0)

print(f"Input layer shape: {input_layer.shape}")
print(f"Output layer shape: {output_layer.shape}")

# Load the YOLO model in OpenVino format
ov_detection_model = YOLO(pwd + '/yolov8n_openvino_model/', task='detect')

if data_source.lower().endswith('.mp4'):
    #get the input video
    cap = cv2.VideoCapture(data_source)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_fps = int(cap.get(cv2.CAP_PROP_FPS))
    cap.set(cv2.CAP_PROP_FPS, frame_fps)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use 'mp4v' codec for MP4 format
    out = cv2.VideoWriter('output_video.mp4', fourcc, frame_fps, (frame_width, frame_height))  # Output file will be in MP4 format

    #to count the fps
    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame_orig = cap.read()
        if ret:
            process_frame(frame_orig, compiled_model, ov_detection_model, input_layer, output_layer, colormap, frame_count, start_time, True)
            frame_count += 1
            if (cv2.waitKey(1) & 0xFF == ord('q')) or args.v:
                cv2.destroyAllWindows()
                break
        else:
            break

    #clean up the mess
    cap.release()
    out.release()
    if args.v:
        cv2.destroyAllWindows()
else:
    #get the input image
    frame_orig = cv2.imread(data_source)

    process_frame(frame_orig, compiled_model, ov_detection_model, input_layer, output_layer, colormap)

    # release resources
    if args.v:
        cv2.destroyAllWindows()