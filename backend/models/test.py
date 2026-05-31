import cv2, os
base = r"C:\Users\nares\OneDrive\Desktop\SeeProj\Adaptive-Learning\backend\models"
prototxt = os.path.join(base, "face_detector.prototxt")
caffemodel = os.path.join(base, "face_detector.caffemodel")
net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
print("DNN model loaded:", net is not None)
