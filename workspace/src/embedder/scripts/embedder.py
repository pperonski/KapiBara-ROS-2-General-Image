#!/usr/bin/env python3

'''
A node that takes camera data and generates embedding using a YOLO model.
'''

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage,Image
from std_msgs.msg import Float64MultiArray

from ultralytics import YOLO
import cv2
from cv_bridge import CvBridge

class Embedder(Node):
    def __init__(self):
        super().__init__('embedder')
        self.get_logger().info('Embedder node has been started.')
        
        self.model_path_arg = self.declare_parameter('model_path', 'yolo26n.pt')
        # I guess we will just synchronize it with image input
        # self.update_rate_arg = self.declare_parameter('update_rate', )  # Default to 1 second
                
        self.camera_subscriber = self.create_subscription(
            Image,
            'camera/image_raw',
            self.camera_callback,
            10
        )
        
        self.embedding_publisher = self.create_publisher(
            Float64MultiArray,
            'embedding',
            10
        )
        
        self.bridge = CvBridge()
        
        # load model
        model_path = self.model_path_arg.get_parameter_value().string_value
        self.model = YOLO(model_path)
    
    def camera_callback(self, msg: Image):
        
        img = self.bridge.imgmsg_to_cv2(msg)
        
        results = self.model.embed(img)
        
        embed = results[0].numpy()
        
        array_msg = Float64MultiArray()
        array_msg.data = embed.flatten().tolist()
        
        self.embedding_publisher.publish(array_msg)

if __name__ == '__main__':
    rclpy.init()
    node = Embedder()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()