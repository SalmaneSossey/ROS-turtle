#!/usr/bin/env python3
"""
Task 3 - Gesture Control ROS 2 Node
Reads webcam frames, predicts gestures using the trained CNN model,
applies a sliding-window voting mechanism for stability, and publishes
corresponding Twist commands to /turtle1/cmd_vel.
"""

import os
import sys
import collections

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

# ──────────────────────────────────────────────────────────────
# Must match the architecture used in train_model.py
# ──────────────────────────────────────────────────────────────
class GestureCNN(nn.Module):
    """Simple 2-layer CNN for 4-class gesture classification."""

    def __init__(self, num_classes: int = 4):
        super(GestureCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),           # 64x64 → 32x32

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),           # 32x32 → 16x16

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),           # 16x16 → 8x8
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ──────────────────────────────────────────────────────────────
# Gesture → Twist mapping
# ──────────────────────────────────────────────────────────────
GESTURE_COMMANDS = {
    'up':    {'linear_x':  1.5, 'angular_z':  0.0},
    'down':  {'linear_x': -1.5, 'angular_z':  0.0},
    'left':  {'linear_x':  0.0, 'angular_z':  1.5},
    'right': {'linear_x':  0.0, 'angular_z': -1.5},
}
CLASS_NAMES = ['down', 'left', 'right', 'up']  # alphabetically sorted (matches dataset loader)


class GestureControlNode(Node):
    """ROS 2 node: webcam → CNN → sliding-window vote → Twist on /turtle1/cmd_vel."""

    WINDOW_SIZE = 10          # frames to accumulate before voting
    MODEL_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..', '..', '..', '..', '..', 'gesture_pipeline', 'gesture_model.pth'
    )

    def __init__(self):
        super().__init__('gesture_control_node')

        # Publisher
        self.publisher_ = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)

        # Load model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = GestureCNN(num_classes=len(CLASS_NAMES)).to(self.device)

        model_path = self.MODEL_PATH
        if not os.path.exists(model_path):
            self.get_logger().error(
                f'Modèle introuvable: {model_path}\n'
                'Veuillez exécuter gesture_pipeline/train_model.py en premier.'
            )
            rclpy.shutdown()
            sys.exit(1)

        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.get_logger().info(f'Modèle chargé depuis {model_path} sur {self.device}')

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # Sliding window buffer
        self.vote_buffer = collections.deque(maxlen=self.WINDOW_SIZE)

        # OpenCV webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.get_logger().error('Impossible d\'ouvrir la webcam.')
            rclpy.shutdown()
            sys.exit(1)

        # Timer: 10 Hz publication
        self.timer = self.create_timer(0.1, self.timer_callback)
        self.get_logger().info('GestureControlNode démarré. Appuyez sur Q dans la fenêtre OpenCV pour quitter.')

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn('Impossible de lire un frame depuis la webcam.')
            return

        # Flip horizontally (mirror effect for intuitive control)
        frame = cv2.flip(frame, 1)

        # Predict
        gesture = self._predict(frame)
        self.vote_buffer.append(gesture)

        # Sliding-window majority vote
        voted_gesture = collections.Counter(self.vote_buffer).most_common(1)[0][0]

        # Publish Twist
        cmd = GESTURE_COMMANDS[voted_gesture]
        msg = Twist()
        msg.linear.x = float(cmd['linear_x'])
        msg.angular.z = float(cmd['angular_z'])
        self.publisher_.publish(msg)

        # Display
        cv2.putText(frame, f'Geste: {voted_gesture}', (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        cv2.putText(frame, f'Buffer ({len(self.vote_buffer)}/{self.WINDOW_SIZE})',
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
        cv2.imshow('Gesture Control', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            self.get_logger().info('Fermeture demandée par l\'utilisateur.')
            self.cap.release()
            cv2.destroyAllWindows()
            rclpy.shutdown()

    def _predict(self, frame: np.ndarray) -> str:
        """Run inference on a single BGR frame and return the gesture label."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            _, predicted = torch.max(outputs, 1)

        return CLASS_NAMES[predicted.item()]

    def destroy_node(self):
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = GestureControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
