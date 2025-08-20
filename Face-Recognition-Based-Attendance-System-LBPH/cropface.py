import cv2,os
import numpy as np
import pandas as pd
import datetime
import time
import urllib.request



recognizer = cv2.face.LBPHFaceRecognizer_create()#cv2.createLBPHFaceRecognizer()
recognizer.read("Trainner.yml")
harcascadePath = "haarcascade_frontalface_default.xml"
faceCascade = cv2.CascadeClassifier(harcascadePath);    
df=pd.read_csv("StudentDetails\StudentDetails.csv")
cam = cv2.VideoCapture(0)
 
while True:
    im =cv2.imread('5.jpeg')
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    faces=faceCascade.detectMultiScale(gray, 1.2,5)    
    for(x,y,w,h) in faces:
        print('s')
        cv2.rectangle(im,(x,y),(x+w,y+h),(225,0,0),2)
        Id, conf = recognizer.predict(gray[y:y+h,x:x+w])
        cv2.imwrite('face5.jpg',gray[y:y+h,x:x+w])
        print(Id);
        print(conf);
        if(conf < 60):
                aa=df.loc[df['Id'] == Id]['Name'].values
                print(Id)
            
  
