from setuptools import find_packages, setup

package_name = 'py_pubsub'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Student',
    maintainer_email='student@example.com',
    description='TP1 Robotics: Pub/Sub, Turtlesim Control, Gesture Pipeline',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # Task 1 – Basic publisher / subscriber
            'talker   = py_pubsub.publisher_node:main',
            'listener = py_pubsub.subscriber_node:main',
            # Task 2 – Turtlesim control
            'turtle_mover = py_pubsub.turtle_mover:main',
            # Task 3 – Gesture control
            'gesture_control = py_pubsub.gesture_control_node:main',
        ],
    },
)
