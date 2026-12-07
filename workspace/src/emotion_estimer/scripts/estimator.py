#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import Image

from scipy.signal import spectrogram

from sensor_msgs.msg import Imu

from kapibara_interfaces.msg import Emotions
from kapibara_interfaces.msg import Microphone
from kapibara_interfaces.msg import PiezoSense

from timeit import default_timer as timer
import numpy as np

from emotion_estimer.forward_forward import HebForwardForward
from workspace.src.emotion_estimer.emotion_estimer.hebbian_ffn import torch

class EmotionEstimator(Node):

    def __init__(self):
        super().__init__('emotion_estimator')
        
        self.current_ranges=[]
        
        self.id_to_emotion_name = ["angry","fear","happiness","uncertainty","boredom"]
                
        self.declare_parameter('range_threshold', 0.1)
        self.declare_parameter('accel_threshold', 10.0)
        self.declare_parameter('angular_threshold', 1.0)
                
        # angry
        # fear
        # happiness
        # uncertainty
        # boredom 
        # anguler values for each emotions state
        self.emotions_angle=[0.0,180.0,25.0,145.0,90.0]            
        
        self.ears_publisher = self.create_publisher(Float64MultiArray, 'ears_controller/commands', 10)
       
        self.emotion_publisher = self.create_publisher(Emotions,"emotions",10)
        
        self.get_logger().info('Model initialized!')
                
        self.spectogram_publisher = self.create_publisher(Image, 'spectogram', 10)
        
        self.accel_threshold = self.get_parameter('accel_threshold').get_parameter_value().double_value
        self.last_accel = 0.0
        self.thrust = 0.0
        self.last_uncertanity = 0.0
        
        self.thrust_fear = 0.0
        
        self.angular_threshold = self.get_parameter('angular_threshold').get_parameter_value().double_value
        self.last_angular = 0.0
        self.angular_jerk = 0.0
        self.last_angular_fear = 0.0
        
        self.current_embeddings = np.zeros(256,dtype=np.float32)
        self.current_spectogram = np.zeros((128,126),dtype=np.float32)
        
        self.jerk_fear = 0.0
        
        # parameter that describe fear distance threshold for laser sensor
        
        self.range_threshold = self.get_parameter('range_threshold').get_parameter_value().double_value
        
        # Orienataion callback        
        self.get_logger().info("Creating subscription for IMU")
        self.imu_subscripe = self.create_subscription(Imu,'imu',self.imu_callback,10)
        
        # Sense callback        
        self.get_logger().info("Creating subscription for Pizeo Sense")
        self.sense_subscripe = self.create_subscription(PiezoSense,'sense',self.sense_callabck,10)
        
        # Embedding from image model
        self.get_logger().info("Creating subscription for Embedding from image model")
        self.embedding_subscribe = self.create_subscription(Float64MultiArray,'embedding',self.embedding_callback,10)
    
        # Microphone callback use audio model         
        self.mic_buffor = np.zeros(2*16000,dtype=np.float32)
        
        self.get_logger().info("Creating subscription for Microphone")
        self.mic_subscripe = self.create_subscription(Microphone,'mic',self.mic_callback,1)
        
        # Subcription for odometry                
        self.pain_value = 0
        
        self.good_sense = 0
        
        self.uncertain_sense = 1.0
        
        self.uncertain_speech = 0.0
        
        self.points_covarage = 0
        
        self._last_sense = 0
        self._thrust = 0
        self._patting_counter = 0
        self.last_delta = 0.0
                                
        self.ears_timer = self.create_timer(0.05, self.ears_subscriber_timer)
                        
        self.audio_output = 0
        self.audio_fear = 0
        
        self.procratination_counter = 0
    
    # subscribe ears position based on current emotion 
    def ears_subscriber_timer(self):
        emotions = self.calculate_emotion_status()
        
        _emotions = Emotions()
        
        _emotions.angry = emotions[0]
        _emotions.fear = emotions[1]
        _emotions.happiness = emotions[2]
        _emotions.uncertainty = emotions[3]
        _emotions.boredom = emotions[4]
        
        self.emotion_publisher.publish(_emotions)
        
        max_id = 4
        
        if np.sum(emotions) >= 0.01:
            max_id:int = np.argmax(emotions[:4])
            
        self.get_logger().debug("Current emotion: "+str(self.id_to_emotion_name[max_id]))
            
        self.get_logger().debug("Sending angle to ears: "+str(self.emotions_angle[max_id]))
        
        angle:float = (self.emotions_angle[max_id]/180.0)*np.pi
        
        array=Float64MultiArray()
        
        array.data=[np.pi - angle, angle]
        
        self.ears_publisher.publish(array)
    
    
    def calculate_emotion_status(self) -> np.ndarray:
        emotions=np.zeros(5)
                
        if self.pain_value > 0.5:
            self.good_sense = 0.0
                    
        # anger
        # fear
        # happiness
        # uncertainty
        # bordorm
        
        # I need to adjust sound model so anger will be zero for now
        emotions[0] = (self.audio_output == 4)*0.1
        emotions[1] = (self.audio_output == 3)*0.1 + self.audio_fear*0.25 + self.thrust_fear*0.25 + 4.0*self.pain_value
        emotions[2] = (self.audio_output == 2)*0.1 + self.good_sense
        emotions[3] = (self.audio_output == 1)*0.1 + self.jerk_fear*0.25 + self.uncertain_sense*0.5 + self.uncertain_speech*0.1
        emotions[4] = np.floor(self.procratination_counter/10.0)
        
        self.pain_value = self.pain_value / 1.25
        self.good_sense = self.good_sense / 1.5
        self.uncertain_sense = self.uncertain_sense / 1.35
        self.thrust_fear = self.thrust_fear / 2
        self.jerk_fear = self.jerk_fear / 2
        self.audio_fear = self.audio_fear / 1.5
        
        self.uncertain_sense = 0.0
        
        if self.audio_fear <= 0.01:
            self.audio_fear = 0.0
        
        if self.pain_value <= 0.01:
            self.pain_value = 0.0
            
        if self.good_sense <= 0.01:
            self.good_sense = 0.0
            
        if self.uncertain_sense <= 0.01:
            self.uncertain_sense = 0.0
            
        if self.thrust_fear <= 0.01:
            self.thrust_fear = 0.0
            
        if self.jerk_fear <= 0.01:
            self.jerk_fear = 0.0
                
        return emotions
    
    def embedding_callback(self,embedding:Float64MultiArray):
        embedding_array = np.array(embedding.data,dtype=np.float32)
        
        self.current_embeddings = embedding_array
            
    def sense_callabck(self,sense:PiezoSense):
        
        # should be rewritten 
        
        pin_states = sense.pin_state
        
        front_bumper = pin_states[2]
        back_bumper = pin_states[3]
        
        patting_sense = pin_states[4]
        
        if not front_bumper or not back_bumper:
            self.get_logger().info("Pain occured by bumper!")
                        
            self.pain_value = 10.0
                            
        if patting_sense:
            
            self.get_logger().debug('Patting detected')
                            
            self.good_sense = 10.0
                    
    def imu_callback(self,imu:Imu):
        accel=imu.linear_acceleration
        
        accel_value = abs(np.sqrt(accel.x*accel.x + accel.y*accel.y + accel.z*accel.z) - 9.81)
                
        if accel_value > 10.0:
            self.get_logger().info("Pain occured! (imu)")
                        
            self.pain_value = 1.0            
        
        self.thrust = abs(accel_value-self.last_accel)
        
        self.last_accel = accel_value
        
        if self.thrust > 3.0:
            self.get_logger().info("Too harsh force")
                        
            self.thrust_fear = 1.0
            
            self.procratination_counter = 0
                    
        angular = imu.angular_velocity
        
        angular_value = np.sqrt(angular.x*angular.x + angular.y*angular.y + angular.z*angular.z)/3
        
        self.angular_jerk = abs(angular_value-self.last_angular)
        
        self.last_angular = angular_value
        
        if self.move_lock:
            self.angular_jerk = 0
        
        if self.angular_jerk > 40.0:        
            self.get_logger().info("I feel dizzy")
                        
            self.jerk_fear = 1.0
            
            self.procratination_counter = 0
    
    def mic_callback(self,mic:Microphone):
        # I have to think about it
        
        self.mic_buffor = np.roll(self.mic_buffor,mic.buffor_size)
        
        left = np.array(mic.channel1,dtype=np.float32)/np.iinfo(np.int32).max
        right = np.array(mic.channel2,dtype=np.float32)/np.iinfo(np.int32).max
        
        combine = ( left + right ) / 2.0
        
        self.mic_buffor[:mic.buffor_size] = combine[:]
        
        start = timer()
        
        nperseg = 255
        noverlap = nperseg - 128 # 255 - 128 = 127

        # Calculate the spectrogram
        # f: array of sample frequencies
        # t_spec: array of segment times
        # Sxx: Spectrogram of x. By default, the last axis of Sxx corresponds to the segment times.
        f, t_spec, _spectogram = spectrogram(self.mic_buffor, fs=16000, nperseg=nperseg, noverlap=noverlap)
        
        self.current_spectogram = _spectogram
        
        _spectogram = cv2.normalize(_spectogram,None,alpha=0,beta=255,norm_type=cv2.NORM_MINMAX).astype(np.uint8)
        # publish last spectogram
        self.spectogram_publisher.publish(self.bridge.cv2_to_imgmsg(_spectogram))
                
        self.get_logger().debug("Hearing time: "+str(timer() - start)+" s")
                            
        mean = np.mean(np.abs(combine))
        
        if mean >= 0.7:
            self.audio_fear = 1.0
        
def main(args=None):
    rclpy.init(args=args)

    emotion_estimator = EmotionEstimator()
        
    rclpy.spin(emotion_estimator)
    
    rclpy.shutdown()


if __name__ == '__main__':
    main()