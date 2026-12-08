#!/usr/bin/env python3

'''
A node that takes camera data and generates embedding using a YOLO model.
'''

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import CompressedImage,Image
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from kapibara_interfaces.msg import Embedding

from ultralytics import YOLO
import cv2
from cv_bridge import CvBridge

import open3d as o3d
import numpy as np

from timeit import default_timer as timer

class Embedder(Node):
    def __init__(self):
        super().__init__('embedder')
        self.get_logger().info('Embedder node has been started.')
        
        self.model_path_arg = self.declare_parameter('model_path', 'yolo26n.pt')
        self.throttle_rate_arg = self.declare_parameter('throttle_rate', 10)  # Process every 5th message
        # I guess we will just synchronize it with image input
        # self.update_rate_arg = self.declare_parameter('update_rate', )  # Default to 1 second
                
        self.camera_subscriber = self.create_subscription(
            Image,
            'camera/image_raw',
            self.camera_callback,
            10
        )
        
        self.embedding_publisher = self.create_publisher(
            Embedding,
            'embedding',
            10
        )
        
        self.point_subscriber = self.create_subscription(
            PointCloud2,
            'points',
            self.point_callback,
            qos_profile_sensor_data
        )
        
        self.bridge = CvBridge()
        
        self.last_image_msg = None
        self.throttle_iterator = 0
        self.throttle_rate = self.throttle_rate_arg.get_parameter_value().integer_value
        
        # load model
        model_path = self.model_path_arg.get_parameter_value().string_value
        self.model = YOLO(model_path)
        
    def point_cloud_to_open3d(self, point_cloud_msg):
        points = point_cloud2.read_points(point_cloud_msg, field_names=['x', 'y', 'z'])
        
        xyz = np.stack([points['x'], points['y'], points['z']], axis=-1).reshape(-1, 3).astype(np.float64)
        
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(xyz)
        
        return pc
    
    def get_timestamp(self, msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        
    def point_callback(self, msg: PointCloud2):
        # Placeholder for point cloud processing if needed
        if self.last_image_msg is None:
            self.get_logger().warn('Waiting for image data.')
            return
        
        # check if messages are synchronized
        if abs(self.get_timestamp(msg) - self.get_timestamp(self.last_image_msg)) > 0.1:
            self.get_logger().warn('Point cloud and image timestamps do not match.')
            return
        
        self.throttle_iterator += 1
        if self.throttle_iterator % self.throttle_rate != 0:
            return  # Process every 5th message to reduce load
        
        start = timer()
        
        img = self.bridge.imgmsg_to_cv2(self.last_image_msg)
        
        pcd = self.point_cloud_to_open3d(msg)
        
        # cut points that are too far away (e.g., beyond 5 meters)
        distances = np.asarray(pcd.points)[:, 2]  # Assuming Z is the depth axis
        pcd = pcd.select_by_index(np.where(distances < 3)[0])
        
        # downsample the point cloud for faster processing
        pcd = pcd.voxel_down_sample(0.02)
        
        max_x = np.max(np.asarray(pcd.points)[:, 0])
        max_y = np.max(np.asarray(pcd.points)[:, 1])
        
        min_x = np.min(np.asarray(pcd.points)[:, 0])
        min_y = np.min(np.asarray(pcd.points)[:, 1])
        
        width, height = img.shape[1], img.shape[0]
        
        # extract walls and floor using RANSAC
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=0.02, ransac_n=3, num_iterations=1000
        )
        
        # cluster the remaining points to find objects
        objects_cloud = pcd.select_by_index(inliers, invert=True)
        labels = np.array(objects_cloud.cluster_dbscan(eps=0.05, min_points=20))
        
        self.get_logger().info(f'Point cloud has {labels}, {len(labels)} clusters.')
        
        self.get_logger().info(f'Found {np.unique(labels).size} clusters.')
        
        # collect bounding boxes for each cluster
        bounding_boxes = []
        for label in np.unique(labels):
            if label == -1:
                continue  # noise
            
            indicies = np.where(labels == label)[0]            
            cluster_points = objects_cloud.select_by_index(indicies)
            
            aabb = cluster_points.get_axis_aligned_bounding_box()
            bounding_boxes.append(aabb)
            
        def to_range(value, min_val, max_val):
            return (value - min_val) / (max_val - min_val)
            
        # extract the corresponding image regions for each bounding box
        for bbox in bounding_boxes:
            # crop the image using the projected bounding box
            x_min, y_min, x_max, y_max = ( bbox.get_min_bound()[0], 
                                        bbox.get_min_bound()[1], 
                                        bbox.get_max_bound()[0], 
                                        bbox.get_max_bound()[1] )
            
            x = x_min + x_max / 2.0
            y = y_min + y_max / 2.0
            z = bbox.get_max_bound()[2] + bbox.get_min_bound()[2] / 2.0
            
            x_min = int(to_range(x_min, min_x, max_x) * width)
            x_max = int(to_range(x_max, min_x, max_x) * width)
            y_min = int(to_range(y_min, min_y, max_y) * height)
            y_max = int(to_range(y_max, min_y, max_y) * height) 
            
            cropped_img = img[y_min:y_max, x_min:x_max]
            
            # generate embedding for the cropped image
            results = self.model.embed(cropped_img)
            embed = results[0].numpy()
            
            embedding_msg = Embedding()
            embedding_msg.header.stamp = self.get_clock().now().to_msg()
            embedding_msg.embedding = embed.flatten().tolist()
            
            embedding_msg.x = x
            embedding_msg.y = y
            embedding_msg.z = z
            
            self.embedding_publisher.publish(embedding_msg)
    
        end = timer()
        self.get_logger().info(f'Processing time: {end - start:.4f} seconds')
        
    
    def camera_callback(self, msg: Image):    
        self.last_image_msg = msg
    
if __name__ == '__main__':
    rclpy.init()
    node = Embedder()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()