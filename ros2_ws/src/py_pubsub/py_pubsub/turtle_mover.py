#!/usr/bin/env python3
"""
Task 2 - Turtlesim Control Node
Publishes Twist messages to /turtle1/cmd_vel every 0.5 seconds
to make the turtle move in a circle (linear.x=2.0, angular.z=1.0).
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class TurtleMover(Node):
    """Node that sends velocity commands to turtlesim."""

    def __init__(self):
        super().__init__('turtle_mover')
        self.publisher_ = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)
        timer_period = 0.5  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)
        self.get_logger().info('TurtleMover démarré — envoi de commandes Twist à /turtle1/cmd_vel')

    def timer_callback(self):
        msg = Twist()
        msg.linear.x = 2.0
        msg.angular.z = 1.0
        self.publisher_.publish(msg)
        self.get_logger().info(
            f'Commande Twist publiée: linear.x={msg.linear.x}, angular.z={msg.angular.z}'
        )


def main(args=None):
    rclpy.init(args=args)
    turtle_mover = TurtleMover()
    rclpy.spin(turtle_mover)
    turtle_mover.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
